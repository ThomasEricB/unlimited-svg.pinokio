"""Unlimited-SVG with MLX on Apple Silicon.

Adapted from infer_mlx.py in baidu/Unlimited-SVG PR #27 (Zac Boyles), which
adapts, with the authors' permission, unlimited_svg_mlx.py, Copyright (c)
2026 Xylolabs, published with the MLX conversion of the weights at
https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-bf16 under the MIT License.

It replaces mlx-vlm's stream_generate, and follows Baidu's reference code
where that differs: the vision encoder and the projector run in float32,
and the global view's pixels are the padded image scaled to [-1, 1]. SAM
attention builds its relative-position bias a few rows at a time, which
gives the same result in a fraction of the memory: at 2048 px the stock
layer needs over 6 GB per layer and does not fit a 16 GB Mac.
"""
import numpy as np
from PIL import Image, ImageOps

SIZE = 2048
PROMPT = "<image> SVG:"
EOS = 1
# Query rows of the 128 x 128 SAM grid per attention chunk.
ROWS = 8

_stock_attention = None


def _sam_global_attention(self, x):
    """SAM attention with the relative-position bias built in row chunks."""
    import mlx.core as mx
    from mlx_vlm.models.deepseekocr import sam

    batch, height, width, _ = x.shape
    tokens = height * width
    if not self.use_rel_pos or tokens <= 4096:
        return _stock_attention(self, x)
    heads = self.num_heads
    qkv = self.qkv(x).reshape(batch, tokens, 3, heads, -1).transpose(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    dim = q.shape[-1]
    rel_h = sam.get_rel_pos(height, height, self.rel_pos_h)
    rel_w = sam.get_rel_pos(width, width, self.rel_pos_w)
    grid = q.reshape(batch, heads, height, width, dim)
    out = []
    for top in range(0, height, ROWS):
        rows = grid[:, :, top:top + ROWS]
        n = rows.shape[2]
        bias_h = mx.einsum("bnhwc,hkc->bnhwk", rows, rel_h[top:top + n])
        bias_w = mx.einsum("bnhwc,wkc->bnhwk", rows, rel_w)
        bias = (bias_h[..., :, None] + bias_w[..., None, :]).reshape(batch, heads, n * width, tokens)
        part = mx.fast.scaled_dot_product_attention(
            rows.reshape(batch, heads, n * width, dim), k, v, scale=self.scale, mask=bias.astype(q.dtype))
        mx.eval(part)
        out.append(part)
    y = mx.concatenate(out, axis=2)
    y = y.reshape(batch, heads, height, width, dim).transpose(0, 2, 3, 1, 4).reshape(batch, height, width, -1)
    return self.proj(y)


# The model's context: the prompt and image plus the drawing.
CONTEXT = 32768
# Decoding steps between clears of MLX's buffer cache. The KV cache grows in
# 256-token steps and MLX keeps each outgrown buffer for reuse, so without
# clearing, the cache grows with the square of the drawing's length: over
# 100 GB for a drawing that fills the context.
CLEAR_EVERY = 256


class MLXRunner:
    def __init__(self, directory):
        global _stock_attention
        import mlx.core as mx
        from mlx.utils import tree_map
        from mlx_vlm import load
        from mlx_vlm.models.deepseekocr import sam

        if _stock_attention is None:
            _stock_attention = sam.Attention.__call__
            sam.Attention.__call__ = _sam_global_attention
        self.model, self.processor = load(str(directory))
        for part in (self.model.sam_model, self.model.vision_model, self.model.projector):
            part.update(tree_map(lambda p: p.astype(mx.float32), part.parameters()))

    def _prefill(self, image):
        """The next-token logits and the KV cache after the image and prompt."""
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache

        model = self.model
        inputs = self.processor(text=PROMPT, images=[image], inference_mode=False, image_size=SIZE,
                                base_size=SIZE, cropping=False)
        pixels = mx.array(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        embeds = model.get_input_embeddings(inputs["input_ids"], [inputs["images"][0], pixels],
                                            inputs["images_spatial_crop"], inputs["images_seq_mask"]).inputs_embeds
        mx.eval(embeds)
        cache = [KVCache() for _ in model.language_model.layers]
        logits = model.language_model(inputs["input_ids"], inputs_embeds=embeds, cache=cache).logits[:, -1]
        return logits, cache

    def generate(self, image, on_text=None, max_tokens=None):
        """Greedy SVG text for an RGB image; on_text receives each new piece.

        Without max_tokens it draws until the model ends the drawing or its
        CONTEXT is full."""
        import mlx.core as mx
        from tokenizers.decoders import DecodeStream

        padded = ImageOps.pad(image.convert("RGB"), (SIZE, SIZE), method=Image.Resampling.BICUBIC,
                              color=(127, 127, 127))
        logits, cache = self._prefill(padded)
        room = CONTEXT - cache[0].offset
        if max_tokens is not None:
            room = min(room, max_tokens)
        tokenizer = self.processor.tokenizer.backend_tokenizer
        decoder = DecodeStream(skip_special_tokens=True)
        parts = []
        for step in range(1, max(0, room) + 1):
            token = mx.argmax(logits, axis=-1)
            mx.eval(token)
            if token.item() == EOS:
                break
            piece = decoder.step(tokenizer, token.item())
            if piece:
                parts.append(piece)
                if on_text is not None:
                    on_text(piece)
            if step % CLEAR_EVERY == 0:
                mx.clear_cache()
            logits = self.model.language_model(token[None], cache=cache).logits[:, -1]
        return "".join(parts)
