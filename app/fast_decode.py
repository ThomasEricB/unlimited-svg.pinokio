"""Fast single-token decoding for the ComfyUI backend: Triton kernels in CUDA graphs.

The node's model decodes one token with a few hundred small PyTorch kernel
launches and a host round trip, which leaves a fast GPU mostly idle. This
runs the same layers with fused Triton kernels, writes into the node's own
KV cache and weights in place (no copies), and replays whole decode steps as
CUDA graphs: one step to feed a chosen token, or MULTI greedy steps with the
argmax (or a sample) on the GPU, so the host reads MULTI tokens at once.

The kernels are ported from modules/kernels.py and modules/decoder.py in
filliptm/ComfyUI-FL-UnlimitedSVG (MIT, Fillip / Machine Delusions). The
changes: the GEMV takes separate gate and up matrices and the expert kernel
takes an expert stride, so they read the node's separate q/k/v and gate/up
weights and its fused [gate; up] expert bank where they lie. They keep the
model's bf16 rounding points, so only the summation order differs.

Every failure falls back to the node's PyTorch path: no Triton, a GPU before
sm_80, weights ComfyUI left off the GPU, or a kernel that fails to compile.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # ImportError, or a broken Triton install
    triton = tl = None

# Decode steps per graph replay. More steps save host round trips; a
# step the drawing loop does not use costs one wasted token of GPU time.
MULTI = 8
# Split-K parts per head in the flash-decoding attention.
FLASH_PARTS = 64
FLASH_BLOCK_N = 64
RMS_EPS = 1e-6

_DISABLED = []


def available(device):
    """True when the fast path can run on this CUDA device."""
    if _DISABLED or triton is None or os.environ.get("USVG_DISABLE_TRITON") == "1":
        return False
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0)


def disable(reason):
    """Use the PyTorch path for the rest of the process."""
    if not _DISABLED:
        _DISABLED.append(reason)
        print(f"Fast decoding is off: {reason}. Decoding continues on the PyTorch path.", flush=True)


if triton is not None:

    def _cfgs(names, values):
        return [triton.Config(dict(zip(names, v[:-1])), num_warps=v[-1]) for v in values]

    @triton.autotune(
        cache_results=True,
        configs=_cfgs(("BLOCK_I", "BLOCK_H"), [(8, 256, 2), (16, 256, 4), (16, 128, 4), (32, 128, 4), (32, 256, 8),
                                                (8, 512, 4), (4, 256, 2), (4, 512, 4), (2, 512, 2), (8, 128, 2),
                                                (16, 512, 8), (4, 1024, 4)]),
        key=["H", "I"],
    )
    @triton.jit
    def _moe_gate_up_kernel(x_ptr, idx_ptr, wg_ptr, wu_ptr, act_ptr, ES, H: tl.constexpr, I: tl.constexpr,
                            BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr):
        # One program per (chosen expert, block of rows); ES is the stride
        # between experts, so gate and up can be halves of one fused bank.
        p = tl.program_id(0)
        ib = tl.program_id(1)
        e = tl.load(idx_ptr + p).to(tl.int64)
        rows = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        rmask = rows < I
        acc_g = tl.zeros([BLOCK_I], dtype=tl.float32)
        acc_u = tl.zeros([BLOCK_I], dtype=tl.float32)
        base = e * ES
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            cmask = cols < H
            x = tl.load(x_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
            offs = base + rows[:, None] * H + cols[None, :]
            m2 = rmask[:, None] & cmask[None, :]
            wg = tl.load(wg_ptr + offs, mask=m2, other=0.0).to(tl.float32)
            acc_g += tl.sum(wg * x[None, :], axis=1)
            wu = tl.load(wu_ptr + offs, mask=m2, other=0.0).to(tl.float32)
            acc_u += tl.sum(wu * x[None, :], axis=1)
        g = acc_g.to(tl.bfloat16).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        u = acc_u.to(tl.bfloat16).to(tl.float32)
        tl.store(act_ptr + p * I + rows, (s * u).to(tl.bfloat16), mask=rmask)

    @triton.autotune(
        cache_results=True,
        configs=_cfgs(("BLOCK_O", "BLOCK_K"), [(8, 128, 2), (16, 128, 4), (16, 64, 2), (32, 128, 4), (8, 256, 4),
                                                (32, 64, 4), (4, 256, 2), (4, 128, 2), (2, 256, 2), (8, 512, 4),
                                                (16, 256, 8)]),
        key=["H", "I"],
    )
    @triton.jit
    def _moe_down_kernel(act_ptr, idx_ptr, wd_ptr, out_ptr, H: tl.constexpr, I: tl.constexpr,
                         BLOCK_O: tl.constexpr, BLOCK_K: tl.constexpr):
        p = tl.program_id(0)
        ob = tl.program_id(1)
        e = tl.load(idx_ptr + p).to(tl.int64)
        rows = ob * BLOCK_O + tl.arange(0, BLOCK_O)
        rmask = rows < H
        acc = tl.zeros([BLOCK_O], dtype=tl.float32)
        base = e * H * I
        for k0 in range(0, I, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < I
            a = tl.load(act_ptr + p * I + cols, mask=cmask, other=0.0).to(tl.float32)
            w = tl.load(wd_ptr + base + rows[:, None] * I + cols[None, :], mask=rmask[:, None] & cmask[None, :],
                        other=0.0).to(tl.float32)
            acc += tl.sum(w * a[None, :], axis=1)
        tl.store(out_ptr + p * H + rows, acc.to(tl.bfloat16), mask=rmask)

    @triton.jit
    def _add_rmsnorm_kernel(x_ptr, d_ptr, w_ptr, xo_ptr, ho_ptr, eps, N: tl.constexpr, BLOCK: tl.constexpr,
                            HAS_D: tl.constexpr):
        cols = tl.arange(0, BLOCK)
        m = cols < N
        x = tl.load(x_ptr + cols, mask=m, other=0.0)
        if HAS_D:
            d = tl.load(d_ptr + cols, mask=m, other=0.0)
            x = (x.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)  # residual add in bf16
            tl.store(xo_ptr + cols, x, mask=m)
        h = x.to(tl.float32)
        var = tl.sum(h * h, axis=0) / N
        hn = (h * (1.0 / tl.sqrt(var + eps))).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(ho_ptr + cols, (w * hn).to(tl.bfloat16), mask=m)

    @triton.jit
    def _rope_cache_kernel(qkv_ptr, cos_ptr, sin_ptr, pos_ptr, kc_ptr, vc_ptr, q_ptr, MAXLEN, HEADS: tl.constexpr,
                           D: tl.constexpr):
        # Split-half RoPE on q and k of one head; k and v go into the cache at pos.
        hd = tl.program_id(0)
        half: tl.constexpr = D // 2
        pos = tl.load(pos_ptr).to(tl.int64)
        i = tl.arange(0, D)
        rot = tl.where(i < half, i + half, i - half)
        sign = tl.where(i < half, -1.0, 1.0)
        c = tl.load(cos_ptr + pos * D + i).to(tl.float32)
        s = tl.load(sin_ptr + pos * D + i).to(tl.float32)
        q = tl.load(qkv_ptr + hd * D + i).to(tl.float32)
        qr = tl.load(qkv_ptr + hd * D + rot).to(tl.float32) * sign
        qo = ((q * c).to(tl.bfloat16).to(tl.float32) + (qr * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(q_ptr + hd * D + i, qo)
        kb = HEADS * D
        k = tl.load(qkv_ptr + kb + hd * D + i).to(tl.float32)
        kr = tl.load(qkv_ptr + kb + hd * D + rot).to(tl.float32) * sign
        ko = ((k * c).to(tl.bfloat16).to(tl.float32) + (kr * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        dst = (hd * MAXLEN + pos) * D + i
        tl.store(kc_ptr + dst, ko)
        tl.store(vc_ptr + dst, tl.load(qkv_ptr + 2 * kb + hd * D + i))

    @triton.jit
    def _topk_softmax_kernel(logit_ptr, idx_ptr, wt_ptr, E: tl.constexpr, K: tl.constexpr):
        e = tl.arange(0, E)
        logits = tl.load(logit_ptr + e).to(tl.float32)
        ex = tl.exp(logits - tl.max(logits, axis=0))
        p = ex / tl.sum(ex, axis=0)
        for k in tl.static_range(K):
            best = tl.max(p, axis=0)
            j = tl.min(tl.where(p == best, e, E), axis=0)
            tl.store(idx_ptr + k, j.to(tl.int64))
            tl.store(wt_ptr + k, best)
            p = tl.where(e == j, -1.0, p)

    @triton.jit
    def _moe_combine_kernel(y_ptr, wt_ptr, sh_ptr, out_ptr, H: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        cols = b * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k in tl.static_range(K):
            acc += tl.load(y_ptr + k * H + cols, mask=m, other=0.0).to(tl.float32) * tl.load(wt_ptr + k)
        routed = acc.to(tl.bfloat16).to(tl.float32)
        sh = tl.load(sh_ptr + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + cols, (routed + sh).to(tl.bfloat16), mask=m)

    @triton.jit
    def _flash_split_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, m_ptr, l_ptr, acc_ptr, MAXLEN, scale,
                            D: tl.constexpr, PARTS: tl.constexpr, BLOCK_N: tl.constexpr):
        # The live length is read from the device, so one graph serves every length.
        hd = tl.program_id(0)
        sp = tl.program_id(1)
        L = tl.load(pos_ptr).to(tl.int32) + 1
        chunk = tl.cdiv(tl.cdiv(L, PARTS), BLOCK_N) * BLOCK_N
        start = sp * chunk
        end = tl.minimum(start + chunk, L)
        d = tl.arange(0, D)
        q = tl.load(q_ptr + hd * D + d).to(tl.float32)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        base = hd.to(tl.int64) * MAXLEN * D
        for n0 in range(start, end, BLOCK_N):
            n = n0 + tl.arange(0, BLOCK_N)
            valid = n < end
            kv_off = base + n[:, None].to(tl.int64) * D + d[None, :]
            k = tl.load(k_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
            # fp32 scores, as the node's SDPA keeps them (the original
            # rounds them to bf16, as eager attention does).
            s = tl.sum(k * q[None, :], axis=1) / scale
            s = tl.where(valid, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(v_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        o = hd * PARTS + sp
        tl.store(m_ptr + o, m_i)
        tl.store(l_ptr + o, l_i)
        tl.store(acc_ptr + o * D + d, acc)

    @triton.jit
    def _flash_reduce_kernel(m_ptr, l_ptr, acc_ptr, out_ptr, D: tl.constexpr, PARTS: tl.constexpr):
        hd = tl.program_id(0)
        sidx = tl.arange(0, PARTS)
        d = tl.arange(0, D)
        mm = tl.load(m_ptr + hd * PARTS + sidx)
        M = tl.max(mm, axis=0)
        w = tl.where(mm > -float("inf"), tl.exp(mm - M), 0.0)
        den = tl.sum(w * tl.load(l_ptr + hd * PARTS + sidx), axis=0)
        a = tl.load(acc_ptr + (hd * PARTS + sidx)[:, None] * D + d[None, :])
        tl.store(out_ptr + hd * D + d, (tl.sum(w[:, None] * a, axis=0) / den).to(tl.bfloat16))

    @triton.autotune(
        cache_results=True,
        configs=_cfgs(("BLOCK_R", "BLOCK_C"), [(4, 256, 2), (8, 256, 4), (8, 128, 2), (16, 128, 4), (4, 512, 4),
                                                (16, 256, 8), (2, 512, 2), (32, 64, 4)]),
        key=["R", "C", "GLU", "F32"],
    )
    @triton.jit
    def _gemv_kernel(x_ptr, w_ptr, wu_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, GLU: tl.constexpr,
                     F32: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        # y = W x for one token; with GLU, y = silu(Wg x) * (Wu x) from two matrices.
        rb = tl.program_id(0)
        rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < R
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        if GLU:
            acc_u = tl.zeros([BLOCK_R], dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            cmask = cols < C
            x = tl.load(x_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
            m2 = rmask[:, None] & cmask[None, :]
            offs = rows[:, None].to(tl.int64) * C + cols[None, :]
            acc += tl.sum(tl.load(w_ptr + offs, mask=m2, other=0.0).to(tl.float32) * x[None, :], axis=1)
            if GLU:
                acc_u += tl.sum(tl.load(wu_ptr + offs, mask=m2, other=0.0).to(tl.float32) * x[None, :], axis=1)
        if GLU:
            g = acc.to(tl.bfloat16).to(tl.float32)
            s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            tl.store(y_ptr + rows, (s * u).to(tl.bfloat16), mask=rmask)
        elif F32:
            tl.store(y_ptr + rows, acc, mask=rmask)
        else:
            tl.store(y_ptr + rows, acc.to(tl.bfloat16), mask=rmask)


def _gemv(x, w, y):
    """y = W x; y may be fp32 to keep the sums unrounded."""
    R, C = w.shape
    _gemv_kernel[lambda meta: (triton.cdiv(R, meta["BLOCK_R"]),)](x, w, w, y, R=R, C=C, GLU=False,
                                                                  F32=y.dtype == torch.float32)


def _gemv_glu(x, w_gate, w_up, y):
    R, C = w_gate.shape
    _gemv_kernel[lambda meta: (triton.cdiv(R, meta["BLOCK_R"]),)](x, w_gate, w_up, y, R=R, C=C, GLU=True, F32=False)


def _add_rmsnorm(x, delta, weight, h):
    """x += delta (in place, bf16), then h = rmsnorm(x) * weight."""
    N = x.shape[-1]
    _add_rmsnorm_kernel[(1,)](x, delta if delta is not None else x, weight, x, h, RMS_EPS, N=N,
                              BLOCK=triton.next_power_of_2(N), HAS_D=delta is not None, num_warps=4)


class _Layer:
    """The node's weights for one decoder layer, as plain CUDA tensors."""

    def __init__(self, layer):
        attn = layer.self_attn
        self.q, self.k, self.v, self.o = (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
                                          attn.o_proj.weight)
        self.norm_in = layer.input_layernorm.weight
        self.norm_post = layer.post_attention_layernorm.weight
        mlp = layer.mlp
        self.moe = hasattr(mlp, "experts")
        if self.moe:
            self.router = mlp.gate.weight
            self.top_k = mlp.gate.top_k
            bank = mlp.experts.gate_up_proj.weight  # [E, 2I, H]: gate rows, then up rows
            self.inter = bank.shape[1] // 2
            self.bank_gate, self.bank_up = bank, bank[:, self.inter:]
            self.bank_down = mlp.experts.down_proj.weight  # [E, H, I]
            shared = mlp.shared_experts
            self.mlp = (shared.gate_proj.weight, shared.up_proj.weight, shared.down_proj.weight)
        else:
            self.mlp = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)

    def tensors(self):
        names = ["q", "k", "v", "o", "norm_in", "norm_post"]
        if self.moe:
            names += ["router", "bank_gate", "bank_down"]
        return [getattr(self, n) for n in names] + list(self.mlp)


class Weights:
    """The node's decoder weights where they lie, checked once per load."""

    def __init__(self, net, device):
        inner = net.model
        self.layers = [_Layer(layer) for layer in inner.layers]
        self.embed = inner.embed_tokens.weight
        self.norm = inner.norm.weight
        self.lm_head = net.lm_head.weight
        self.heads = inner.layers[0].self_attn.num_heads
        self.head_dim = inner.layers[0].self_attn.head_dim
        tensors = [self.embed, self.norm, self.lm_head] + [t for layer in self.layers for t in layer.tensors()]
        bad = [t for t in tensors
               if type(t.data) is not torch.Tensor or t.device != device or t.dtype != torch.bfloat16
               or not t.data.is_contiguous()]
        bank = next(layer.bank_gate for layer in self.layers if layer.moe)
        self.ok = not bad and bank.stride()[0] == bank.shape[1] * bank.shape[2]
        self.key = tuple(t.data_ptr() for t in tensors[:4])

    def current(self, net):
        inner = net.model
        tensors = [inner.embed_tokens.weight, inner.norm.weight, net.lm_head.weight,
                   inner.layers[0].self_attn.q_proj.weight]
        return tuple(t.data_ptr() for t in tensors) == self.key


class Decoder:
    """Graph-replayed decode steps over one session's KV cache.

    The session owns the cache and its position; this only writes the keys
    and values of the tokens it decodes at the position it is given, so the
    node's own forward can take over at any point after the cache's `n` is
    set back to the session's position."""

    def __init__(self, weights, state, device):
        self.w, self.state, self.device = weights, state, device
        bf, f32 = torch.bfloat16, torch.float32
        e = lambda *shape, dtype=bf: torch.empty(*shape, device=device, dtype=dtype)
        hidden = weights.norm.shape[0]
        width = weights.heads * weights.head_dim
        vocab = weights.lm_head.shape[0]
        moe = next(layer for layer in weights.layers if layer.moe)
        dense = next(layer for layer in weights.layers if not layer.moe)
        self.x, self.h, self.o, self.m = e(hidden), e(hidden), e(hidden), e(hidden)
        self.qkv, self.q, self.attn = e(3 * width), e(width), e(width)
        parts = weights.heads * FLASH_PARTS
        self.flash = (e(parts, dtype=f32), e(parts, dtype=f32), e(parts, weights.head_dim, dtype=f32))
        # Router logits in fp32, as the node computes them.
        self.router = e(moe.router.shape[0], dtype=f32)
        self.idx, self.wt = e(moe.top_k, dtype=torch.int64), e(moe.top_k, dtype=f32)
        self.act, self.y = e(moe.top_k, moe.inter), e(moe.top_k, hidden)
        self.sact, self.sh = e(moe.mlp[0].shape[0]), e(hidden)
        self.dact = e(dense.mlp[0].shape[0])
        self.lm = e(vocab, 1)
        # Graph inputs and outputs.
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.token = torch.zeros(1, dtype=torch.long, device=device)
        self.logits = e(vocab, dtype=f32)
        self.out = torch.zeros(MULTI, dtype=torch.long, device=device)
        self.history = e(MULTI, vocab, dtype=f32)
        # Sampling: Gumbel noise per step and the temperature. The argmax of
        # logits / T + Gumbel noise is a sample of softmax(logits / T).
        self.noise = e(MULTI, vocab, dtype=f32)
        self.temp = torch.ones(1, device=device, dtype=f32)
        # The RoPE tables for every position, from the node's own cache.
        rope = state["rope"]
        rope.get(0, rope_len(state))
        self.cos, self.sin = rope.cos, rope.sin
        self.graphs = {}
        self.side = torch.cuda.Stream(device=device)

    # One token at self.token, position self.pos -> self.logits.
    def _layers(self):
        w, caches = self.w, self.state["layers"]
        torch.index_select(w.embed, 0, self.token, out=self.x.view(1, -1))
        _add_rmsnorm(self.x, None, w.layers[0].norm_in, self.h)
        width = w.heads * w.head_dim
        capturing = torch.cuda.is_current_stream_capturing()
        for i, (layer, cache) in enumerate(zip(w.layers, caches)):
            _gemv(self.h, layer.q, self.qkv[:width])
            _gemv(self.h, layer.k, self.qkv[width:2 * width])
            _gemv(self.h, layer.v, self.qkv[2 * width:])
            _rope_cache_kernel[(w.heads,)](self.qkv, self.cos, self.sin, self.pos, cache.k, cache.v, self.q,
                                           cache.k.shape[2], HEADS=w.heads, D=w.head_dim, num_warps=1)
            m, l, acc = self.flash
            _flash_split_kernel[(w.heads, FLASH_PARTS)](self.q, cache.k, cache.v, self.pos, m, l, acc,
                                                        cache.k.shape[2], float(w.head_dim) ** 0.5, D=w.head_dim,
                                                        PARTS=FLASH_PARTS, BLOCK_N=FLASH_BLOCK_N, num_warps=4)
            _flash_reduce_kernel[(w.heads,)](m, l, acc, self.attn, D=w.head_dim, PARTS=FLASH_PARTS, num_warps=4)
            _gemv(self.attn, layer.o, self.o)
            _add_rmsnorm(self.x, self.o, layer.norm_post, self.h)
            gate, up, down = layer.mlp
            if layer.moe:
                # The shared experts run on a parallel branch of the graph,
                # overlapping the router and the routed experts.
                main = torch.cuda.current_stream(self.device)
                if capturing:
                    self.side.wait_stream(main)
                    with torch.cuda.stream(self.side):
                        _gemv_glu(self.h, gate, up, self.sact)
                        _gemv(self.sact, down, self.sh)
                else:
                    _gemv_glu(self.h, gate, up, self.sact)
                    _gemv(self.sact, down, self.sh)
                _gemv(self.h, layer.router, self.router)
                _topk_softmax_kernel[(1,)](self.router, self.idx, self.wt, E=self.router.shape[0], K=layer.top_k,
                                           num_warps=1)
                H, I = self.h.shape[0], layer.inter
                es = layer.bank_gate.stride()[0]
                _moe_gate_up_kernel[lambda meta: (layer.top_k, triton.cdiv(I, meta["BLOCK_I"]))](
                    self.h, self.idx, layer.bank_gate, layer.bank_up, self.act, es, H=H, I=I)
                _moe_down_kernel[lambda meta: (layer.top_k, triton.cdiv(H, meta["BLOCK_O"]))](
                    self.act, self.idx, layer.bank_down, self.y, H=H, I=I)
                if capturing:
                    main.wait_stream(self.side)
                _moe_combine_kernel[(triton.cdiv(H, 512),)](self.y, self.wt, self.sh, self.m, H=H, K=layer.top_k,
                                                            BLOCK=512, num_warps=4)
            else:
                _gemv_glu(self.h, gate, up, self.dact)
                _gemv(self.dact, down, self.m)
            norm = w.layers[i + 1].norm_in if i + 1 < len(w.layers) else w.norm
            _add_rmsnorm(self.x, self.m, norm, self.h)
        torch.mm(w.lm_head, self.h.view(-1, 1), out=self.lm)
        self.logits.copy_(self.lm.view(-1))
        self.pos.add_(1)

    def _multi(self, sample=False):
        """MULTI steps from self.logits: each picks the argmax, or a sample,
        feeds it, and keeps the logits that follow it."""
        for j in range(MULTI):
            scores = self.logits / self.temp + self.noise[j] if sample else self.logits
            torch.argmax(scores, dim=0, keepdim=True, out=self.token)
            self.out[j:j + 1].copy_(self.token)
            self._layers()
            self.history[j].copy_(self.logits)

    def _replay(self, kind, body):
        key = (kind, self.state["layers"][0].k.data_ptr(), self.state["layers"][0].k.shape[2])
        graph = self.graphs.get(key)
        if graph is None:
            self.graphs = {k: g for k, g in self.graphs.items() if k[1:] == key[1:]}
            # Warm up outside the graph (Triton compiles and autotunes here).
            # Warm-up steps write keys past the session's position, where
            # nothing is read; the inputs are put back afterwards.
            saved = self.pos.clone(), self.token.clone(), self.logits.clone()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                body()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self.pos.copy_(saved[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                body()
            self.pos.copy_(saved[0])
            self.token.copy_(saved[1])
            self.logits.copy_(saved[2])
            self.graphs[key] = graph
        graph.replay()

    def feed(self, token, position):
        """The logits after feeding `token` at `position` (a fresh tensor)."""
        self.pos.fill_(position)
        self.token.fill_(token)
        self._replay("one", self._layers)
        return self.logits.clone()

    def run(self, logits, position, temperature=0.0, generator=None):
        """MULTI tokens after `logits`, fed from `position` on: greedy, or
        sampled at `temperature` with `generator`.

        Returns the tokens and, for each, the logits that follow it (rows of
        a buffer the next call overwrites)."""
        self.pos.fill_(position)
        self.logits.copy_(logits)
        if temperature > 0:
            self.noise.exponential_(generator=generator).log_().neg_()
            self.temp.fill_(temperature)
            self._replay("sample", lambda: self._multi(sample=True))
        else:
            self._replay("multi", self._multi)
        return self.out.tolist(), self.history


def rope_len(state):
    return state["layers"][0].max_capacity
