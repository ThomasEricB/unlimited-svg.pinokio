"""Run the upstream Unlimited-SVG ComfyUI model inside the local converter."""
import os
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from setup_backend import download, write_marker

CORE = "1271d3652df7a0f8a3f574587e11ddebb7d9c2b9"
NODE = "b3efe756c2cbecbb97b829fefc42c1463f889205"
WEIGHTS = "078498ddb3bc8b06fe9df37be9a9ef6d85e08411"
CHECKPOINT = "text_encoders/unlimited_svg_bf16.safetensors"
# Renders the drawing so repairs can be compared with the source image.
RESVG = "resvg-py==0.5.0"
# Applies clip paths to the exported SVG's shapes (see flatten.py).
PATHOPS = "skia-pathops==0.9.2"
# Triton for the fast decoder (fast_decode.py). PyTorch's Linux wheels bring
# it; on Windows it is the triton-windows build for each PyTorch minor.
TRITON_WINDOWS = {"2.12.1": "triton-windows==3.7.1.post27", "2.10.0": "triton-windows==3.6.0.post26"}
# Restoration upscaler for small sources (Real-ESRGAN anime 6B, BSD-3-Clause),
# loaded with spandrel from ComfyUI's requirements.
UPSCALER = "upscale/RealESRGAN_x4plus_anime_6B.pth"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
UPSCALER_SHA256 = "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"
UPSCALE_BELOW = 512
EOS_TOKEN = 1
# Tokens a traced fill value or path may take.
FILL_TOKENS = 24
TRACE_TOKENS = 800
# The overlap (intersection over union) with a close-up that brought
# nothing at which one is not drawn again.
ZOOM_SIMILAR = 0.6
# A drawing has no token limit of its own; only the model's context ends it.
# When the context is full, a fresh context gets the image again, the
# drawing's head and <defs>, and its last CONTINUE_TAIL characters of
# finished shapes, and the model goes on drawing from there. It stops when
# the model closes the SVG, or after a continuation adds less than
# CONTINUE_LEAST characters.
CONTINUE_TAIL = 12000
CONTINUE_LEAST = 200
CONTEXT_FULL = " (stopped: context full)"
# The model plans a drawing as shapes in its <defs>, then draws them. After
# thousands of tokens of one dense part, such as hair hatched stroke by
# stroke, it copies what it wrote last instead of its plan: a group it names
# "scarf" gets the hair's shapes. After REFRESH_TOKENS in one context, while
# planned shapes are still undrawn, drawing goes on in a fresh context with
# the <defs> and only the last REFRESH_TAIL characters of the drawing.
REFRESH_TOKENS = 6000
# A plan in <defs> takes the model 2,000 to 3,000 tokens. One still open
# after DEFS_RUNAWAY tokens is not a plan but a loop of definitions, which
# can fill the whole context before anything is drawn: it is closed at the
# next finished tag, and the model draws with what it planned.
DEFS_RUNAWAY = 4000
REFRESH_TAIL = 4000
CONTEXT_REFRESH = " (refreshed: planned shapes still undrawn)"
# Detail levels of the repair, coarse to fine: the per-pixel difference that
# counts as wrong and the smallest area worth repairing (share of the image).
REFINE_LEVELS = ((0.2, 0.002), (0.14, 0.001), (0.1, 0.0006), (0.07, 0.0004))
# Contrastive region guidance for zoomed drawings: on/off, its strength, and
# the plausibility cut (share of the most likely token's probability).
CRG = True
CRG_ALPHA = 0.5
CRG_BETA = 0.1
# A repair must lower the rendered difference by this much to be kept; at
# CLEAR_GAIN the remaining corners of the region are not traced. Small: a
# hand or an eye is wrong by less than 0.001 in all, so a larger floor would
# refuse even a perfect repair of it.
MIN_GAIN = 0.0003
CLEAR_GAIN = 0.003
# A repair must also fix this share of what its region gets wrong.
REGION_SHARE = 0.25
# Least share of an area with clear edges the drawing misses for a close-up.
ZOOM_MISSING = 0.03
# Taking one of the drawing's own shapes out must lower the difference this
# much: a stray line is small but plainly wrong.
REMOVE_GAIN = 0.0003
# A tone underlay must lower the difference this much on average over the
# pixels its shape shows, or by REMOVE_GAIN overall: a sleeve's shading is
# small in the whole image but plainly better on the sleeve.
TONE_GAIN = 0.01
# Share of a <defs> shape that must lie inside the wrong region to try it there.
SHAPE_OVERLAP = 0.3
# Least share of its region a traced path must paint.
TRACE_COVERAGE = 0.3
# Repetition checks: tokens compared for an exact loop, how often to check,
# and the text window and longest period for a shape repeated with new numbers.
LOOP_WINDOW = 600
LOOP_CHECK_EVERY = 100
SHAPE_WINDOW = 6000
SHAPE_PERIOD = 300
NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
# A shape repeated with only its numbers changing is hatching, stripes or a
# row of dots, real drawing, unless its numbers run off the canvas: past
# DRIFT_LIMIT user units the model is stepping a stripe into nowhere.
DRIFT_LIMIT = 4096
# Tokens between progress lines in the terminal.
PROGRESS_EVERY = 2000
# Tokens before a loop's restart that its rule matches on.
LOOP_CONTEXT = 12
# A loop back within this many tokens of the last escape was not escaped:
# the model only changed a token and went round again. Then the group it is
# in is closed, or at the top level a stretch is sampled.
ESCALATE_WITHIN = 2000
# The sampling temperature after a drift escape at the top level (Baidu
# recommends 0.5-0.8 for photos), and how many finished elements to remember
# as rewind points.
ESCAPE_TEMPERATURE = 0.6
# Best of several drawings: the first is greedy, the others are sampled at
# this temperature (Baidu's photo setting) from the same image prefill.
CANDIDATE_TEMPERATURE = 0.6
MAX_CANDIDATES = 4
# Tokens fed at once when a chosen candidate is fed back: the node builds
# an attention mask of this many rows by the whole context.
FEED_CHUNK = 2048
# Tokens sampled after an escape before decoding turns greedy again.
ESCAPE_TOKENS = 300
BOUNDARY_HISTORY = 256
# Live <defs> guard: references to ids the drawing never defined are caught
# as they are written. Fixes per drawing, ids scored per fix, and the room
# in the context a fix needs.
DEFS_FIXES = 12
DEFS_CANDIDATES = 32
DEFS_ROOM = 512
DEFINED_ID = re.compile(r'\bid="([^"]+)"')
DEFINED_ELEMENT = re.compile(r'<([A-Za-z][\w:.-]*)\b[^>]*?\sid="([^"]+)"')
REFERENCE = re.compile(r'(url\(#|href="#)([^)"\'\s]+)([)"\'])')
# The attribute a url(#...) is in, and the elements it may point at: a
# gradient in a filter attribute is as wrong as a missing one.
REFERENCE_ATTRIBUTE = re.compile(r'([\w:-]+)\s*[=:]\s*["\']?\s*$')
REFERENCE_KINDS = {
    "fill": {"linearGradient", "radialGradient", "pattern"},
    "stroke": {"linearGradient", "radialGradient", "pattern"},
    "filter": {"filter"},
    "clip-path": {"clipPath"},
    "mask": {"mask"},
    "marker-start": {"marker"}, "marker-mid": {"marker"}, "marker-end": {"marker"}, "marker": {"marker"},
}


def repeating(history, window=LOOP_WINDOW):
    """True when the last `window` tokens repeat one block at least three times.

    Real drawings keep changing coordinates, so an exactly periodic tail
    this long only appears when greedy decoding is stuck."""
    if len(history) < window:
        return False
    tail = history[-window:]
    return any(tail[:-period] == tail[period:] for period in range(1, window // 3 + 1))


def repeating_shape(text, window=SHAPE_WINDOW, longest=SHAPE_PERIOD):
    """True when the SVG text tail repeats one shape with only its numbers changing.

    On photos and pixel art greedy decoding can emit the same stripe with
    stepped coordinates until the token limit. Numbers are masked out, so this
    catches that drift. Checked against real logo and artwork SVGs, none
    repeated one masked shape across the whole window."""
    tail = NUMBER.sub("0", text[-window * 3:])[-window:]
    if len(tail) < window:
        return False
    return any(tail[:-period] == tail[period:] for period in range(4, longest + 1))


def loop_start(history, window=LOOP_WINDOW):
    """(start, period) of the exact repetition the history ends with: tokens
    from `start` on repeat with `period`. None if it does not end in one."""
    if len(history) < window:
        return None
    tail = history[-window:]
    period = next((p for p in range(1, window // 3 + 1) if tail[:-p] == tail[p:]), None)
    if period is None:
        return None
    start = len(history) - window
    while start > 0 and history[start - 1] == history[start - 1 + period]:
        start -= 1
    return start, period


def drifting(text, window=SHAPE_WINDOW):
    """True when the text repeats one shape with its numbers running off the canvas."""
    if not repeating_shape(text, window):
        return False
    numbers = [float(n) for n in NUMBER.findall(text[-window:])]
    return bool(numbers) and max(numbers) > DRIFT_LIMIT


def checkout(parent, repo, revision):
    dest = parent / revision
    if dest.is_dir():
        return dest
    with TemporaryDirectory(dir=parent) as temp:
        staged = Path(temp) / "source"
        subprocess.run(["git", "init", "--quiet", str(staged)], check=True)
        git = ["git", "-C", str(staged)]
        subprocess.run([*git, "fetch", "--quiet", "--depth=1", f"https://github.com/{repo}.git", revision], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", revision], check=True)
        try:
            staged.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
    return dest


def torch_packages(sm, driver):
    major = int(driver.split(".")[0])
    if major >= 580:
        return "cu130", "2.12.1", "0.27.1"
    if major >= 570:
        return "cu128", "2.10.0", "0.25.0"
    if sm < 100 and major >= 525:
        return "cu126", "2.10.0", "0.25.0"
    raise RuntimeError(f"Update the NVIDIA driver for sm_{sm} before installing ComfyUI (current driver {driver}).")


def prepare(directory, sm, driver):
    wheel, torch_version, vision_version = torch_packages(sm, driver)
    kind = f"comfy-{wheel}"
    env = Path(sys.prefix) / kind
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", sys.executable, str(env)], check=True)
    directory.mkdir(parents=True, exist_ok=True)
    core = checkout(directory, "Comfy-Org/ComfyUI", CORE)
    checkout(directory, "Nynxz/ComfyUI-UnlimitedSVG", NODE)
    print(f"Installing ComfyUI with prebuilt PyTorch {wheel} for sm_{sm}.", flush=True)
    install = ["uv", "pip", "install", "--python", str(python), "--only-binary", ":all:"]
    torch_pins = [f"torch=={torch_version}+{wheel}", f"torchvision=={vision_version}+{wheel}"]
    if os.name == "nt":
        torch_pins.append(TRITON_WINDOWS[torch_version])
    subprocess.run([*install, "--torch-backend", wheel, *torch_pins, RESVG, PATHOPS, "-r", str(core / "requirements.txt")],
                   check=True)
    download("nynxz/Unlimited-SVG", WEIGHTS, directory, CHECKPOINT)
    fetch(UPSCALER_URL, directory / UPSCALER, UPSCALER_SHA256)
    subprocess.run([str(python), __file__, str(directory), str(sm)], check=True)
    write_marker(env / "gpu-sm", str(sm))
    write_marker(env / "ready", "comfy")
    return kind


def fetch(url, dest, sha256):
    """Download a pinned file once, checking its SHA-256 before it is used."""
    import hashlib
    from urllib.request import urlopen

    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name}.", flush=True)
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{dest.name} failed its checksum. Run Install again.")
    temp = dest.with_suffix(".part")
    temp.write_bytes(data)
    os.replace(temp, dest)


class ComfyRunner:
    def __init__(self, directory, sm=None):
        import torch
        directory = Path(directory)
        if sm is None:
            sm = int((Path(sys.prefix) / "gpu-sm").read_text())
        for index in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(index)
            if major * 10 + minor == sm:
                torch.cuda.set_device(index)
                break
        else:
            raise RuntimeError(f"PyTorch cannot see the selected sm_{sm} NVIDIA GPU. Check CUDA_VISIBLE_DEVICES.")
        self.directory = directory
        self.upscaler = None
        self.weights = None
        self._load(directory, torch.device("cuda", index))

    def _load(self, directory, device):
        import torch
        sys.path[:0] = [str(directory / CORE), str(directory / NODE)]
        import comfy.sd
        import comfy.utils
        from unlimited_svg import integration
        integration.register()
        weights = comfy.utils.load_torch_file(str(directory / CHECKPOINT), safe_load=True)
        self.clip = comfy.sd.load_text_encoder_state_dicts(
            [weights], model_options={"load_device": device, "dtype": torch.bfloat16})
        if self.clip.patcher.load_device != device:
            raise RuntimeError(f"ComfyUI selected {self.clip.patcher.load_device} instead of {device}.")
        print(f"ComfyUI loaded {Path(CHECKPOINT).name} for {device}.", flush=True)

    def generate(self, image, on_text=None, on_rewind=None, max_tokens=None, repair=True, negative=None,
                 on_status=None, finish=None, candidates=1, sample=0):
        """Draw the image greedily, then repair what the drawing still misses.

        on_text receives each new piece of SVG text. on_rewind(length) means
        the text after `length` characters was taken back. With `negative`,
        the same image with the part that matters greyed out, decoding is
        steered towards what that part shows (contrastive region guidance).
        on_status receives progress messages during the repair, and setting
        the `finish` event ends the repair early with the drawing so far.
        With `candidates` above 1, that many drawings are made and the one
        closest to the image is repaired. A `sample` above 0 draws once,
        sampled with that seed, instead of greedily."""
        import comfy.model_management
        import comfy.ops
        import numpy as np
        import torch
        from unlimited_svg.model import DEFAULT_PROMPT

        started = monotonic()
        if repair:
            image = self._upscaled(image)
        clip = self.clip
        def prompt(picture):
            pixels = torch.from_numpy(np.asarray(picture.convert("RGB"), dtype=np.float32) / 255.0)
            return clip.tokenize(DEFAULT_PROMPT, image=pixels, image_size=2048)

        tokens = prompt(image)
        items = [item for item, _ in next(iter(tokens.values()))[0]]
        model = clip.cond_stage_model
        device = clip.patcher.load_device
        with torch.inference_mode():
            model.reset_clip_options()
            clip.load_model(tokens)
            model.set_clip_options({"layer": None, "execution_device": device})
            with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
                fast = self._fast(model, device)
                session = _Session(model, clip.tokenizer.tok, items, device, fast)
                if negative is not None:
                    masked = [item for item, _ in next(iter(prompt(negative).values()))[0]]
                    session = _Contrast(session, _Session(model, clip.tokenizer.tok, masked, device, fast))
                if candidates > 1 and negative is None and _can_render():
                    body, streamed, stop, kept_length = self._best_of(
                        session, image, min(candidates, MAX_CANDIDATES), on_text, on_rewind, on_status, finish,
                        max_tokens)
                else:
                    if on_status is not None and repair:
                        on_status("Drawing the whole image.")
                    if sample:
                        session.seed, session.generator = sample, None
                    # Finishing early only cuts close-ups short, never the drawing itself.
                    body, streamed, stop, kept_length = self._draw(
                        session, on_text, on_rewind, max_tokens, None if repair else finish,
                        temperature=CANDIDATE_TEMPERATURE if sample else 0.0)
                session.temperature = 0.0
                drawn = monotonic()
                print(f"ComfyUI drew {len(session.tokens)} tokens in {drawn - started:.2f}s{stop}.", flush=True)
                if body is None:
                    return streamed
                if on_rewind is not None and len(streamed) > kept_length:
                    on_rewind(kept_length)
                if on_text is not None and len(body) > kept_length:
                    on_text(body[kept_length:])
                continued = 0
                seen = set()
                progress = _Progress(image) if stop in (CONTEXT_FULL, CONTEXT_REFRESH) and _can_render() else None
                if progress is not None:
                    progress.better(body)
                while stop in (CONTEXT_FULL, CONTEXT_REFRESH) and \
                        not (finish is not None and finish.is_set() and not repair):
                    # The context is full, or the model is about to lose its
                    # plan, not the drawing finished: go on in a fresh one.
                    refreshing = stop == CONTEXT_REFRESH
                    prefix = _continuation_prefix(body, REFRESH_TAIL if refreshing else CONTINUE_TAIL)
                    drawn = set(USED_SHAPE.findall(body[max(0, body.find("</defs>")):]))
                    if prefix in seen:
                        # Greedy decoding would write the same again.
                        break
                    seen.add(prefix)
                    session = _Session(model, clip.tokenizer.tok, items, device, fast)
                    try:
                        session.feed_long(prefix)
                    except _OutOfContext:
                        break
                    base = len(body)
                    more, streamed, stop, kept_length = self._draw(
                        session, on_text,
                        None if on_rewind is None else (lambda length, base=base: on_rewind(base + length)),
                        max_tokens, None if repair else finish, prefix=prefix, drawn=drawn)
                    added = more[len(prefix):] if more is not None else ""
                    if on_rewind is not None and len(streamed) > kept_length:
                        on_rewind(base + kept_length - len(prefix))
                    if on_text is not None and len(more or "") > kept_length:
                        on_text(more[kept_length:])
                    continued += 1
                    print(f"Continued in a fresh context ({continued}{', to keep the plan in view' if refreshing else ''}): "
                          f"{len(session.tokens)} tokens, {len(added)} characters added{stop}.", flush=True)
                    if len(added) < CONTINUE_LEAST or (progress is not None and not progress.better(body + added)):
                        # Nothing more to draw, or more that does not help:
                        # the drawing ends as it was.
                        if on_rewind is not None:
                            on_rewind(base)
                        print("The continuation did not improve the drawing; ending it there.", flush=True)
                        break
                    body += added
                if negative is None and _can_render():
                    # A contrasted close-up has no single session to go on in.
                    body = self._complete_plan(session, image, body, on_text, on_status)
                if repair and _can_render():
                    mended = _mended(body)
                    if mended is None:
                        print("The drawing is not valid SVG even after mending; skipping the repair.", flush=True)
                        repair = False
                    elif mended != body:
                        # Later steps render and edit the text: give them valid SVG.
                        print("Mended the drawing's XML before repairing it.", flush=True)
                        body = mended
                        if on_rewind is not None and on_text is not None:
                            on_rewind(0)
                            on_text(body)
                if repair and _can_render():
                    # Gradient pass on the whole drawing before it is patched.
                    body = self._gradients(image, body, on_text, on_status, on_rewind, "Fitting gradient fills",
                                           "usvg-grad-pass")
                    body = self._patch(image, body, on_text, on_status, finish, on_rewind)
                    zoom = partial(self._zoom, finish=finish)
                    body = _Repair(session, image, body, on_text, zoom, on_status, finish, on_rewind).run()
                    # Gradient repair: last, over the whole drawing, no grid.
                    body = self._gradients(image, body, on_text, on_status, on_rewind,
                                           "Repairing gradient fills over the whole drawing", "usvg-grad-repair")
        text = body + ("" if body.endswith("\n") else "\n") + "</svg>"
        if on_text is not None:
            on_text(text[len(body):])
        if repair:
            print(f"Finished in {monotonic() - started:.2f}s.", flush=True)
        return text

    def _best_of(self, session, image, count, on_text, on_rewind, on_status, finish, max_tokens):
        """Draw up to `count` candidates from the same prefill and keep the
        one closest to the image, as _draw returns it.

        The first is greedy, the others are sampled, each with its own seed.
        After the Best-of-N reranking of filliptm/ComfyUI-FL-UnlimitedSVG
        and NidAll/ComfyUI-Unlimited-SVG; the score is the repair's own.
        Finishing early skips the candidates not yet started."""
        import pick
        from convert import ConversionError, extract_svg

        prompt = session.mark()
        best = None
        for number in range(count):
            if number:
                if finish is not None and finish.is_set():
                    break
                session.rewind(prompt)
                session.seed, session.generator = number, None
                if on_rewind is not None:
                    on_rewind(0)
            if on_status is not None:
                on_status(f"Drawing candidate {number + 1} of {count}; the closest to your image is kept.")
            result = self._draw(session, on_text, on_rewind, max_tokens,
                                temperature=CANDIDATE_TEMPERATURE if number else 0.0)
            score = pick.FAILED
            if result[0] is not None:
                try:
                    score = pick.score(image, extract_svg(result[0] + "\n</svg>"))
                except ConversionError:
                    pass
            print(f"Candidate {number + 1} of {count}: {len(session.tokens)} tokens, "
                  f"difference {score:.3f}{result[2]}.", flush=True)
            if best is None or score < best[0]:
                best = score, number, result
        _, number, result = best
        body = result[0]
        if number == count - 1 or body is None:
            return result
        # Feed the chosen drawing back, so the repair continues from it.
        session.rewind(prompt)
        session.feed_long(body)
        if on_rewind is not None:
            on_rewind(0)
        if on_text is not None:
            on_text(body)
        return body, body, result[2], len(body)

    def _fast(self, model, device):
        """A fast decoder factory for sessions, or None for the node's PyTorch path."""
        import fast_decode
        if not fast_decode.available(device):
            return None
        net = model.net
        if self.weights is None or not self.weights.current(net):
            self.weights = fast_decode.Weights(net, device)
            if not self.weights.ok:
                print("Fast decoding is off: ComfyUI did not keep every weight on the GPU.", flush=True)
        if not self.weights.ok:
            return None
        return partial(fast_decode.Decoder, self.weights, device=device)

    def _upscaled(self, image):
        """Small sources upscaled 4x with Real-ESRGAN (anime 6B), others unchanged.

        The model pads every image to 2048 px with plain resampling, so a
        128 px logo reaches it as a 16x blur. A restoration upscaler gives it
        real edges and flat colours to trace instead."""
        if max(image.size) >= UPSCALE_BELOW:
            return image
        path = self.directory / UPSCALER
        if not path.is_file():
            print("Skipping the upscale of small images: run Update in Pinokio to download it.", flush=True)
            return image
        import numpy as np
        import torch
        from PIL import Image

        device = self.clip.patcher.load_device
        if self.upscaler is None:
            from spandrel import ModelLoader
            self.upscaler = ModelLoader().load_from_file(str(path)).to(device).eval()
        pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
        with torch.inference_mode():
            out = self.upscaler(pixels.permute(2, 0, 1).unsqueeze(0).to(device)).clamp(0, 1)
        result = Image.fromarray((out[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8))
        print(f"Upscaled {image.width}x{image.height} to {result.width}x{result.height} with Real-ESRGAN.",
              flush=True)
        return result

    def _complete_plan(self, session, image, body, on_text, on_status):
        """Draw the shapes the drawing planned in its <defs> but never drew,
        on top, each only if it brings the drawing closer to the image.

        The app writes `<use href="#face"` and the model finishes the tag:
        its fill, stroke or hatch, from the paints its plan defines."""
        undrawn = _undrawn(body)
        if not undrawn:
            return body
        if on_status is not None:
            on_status(f"Drawing {len(undrawn)} planned part(s) the drawing left out.")
        progress = _Progress(image)
        progress.better(body)
        opening = ("" if body.endswith("\n") else "\n") + "  "
        for name in undrawn:
            start = f'{opening}<use href="#{name}"'
            mark = session.mark()
            try:
                session.feed_text(start)
                rest = session.continue_until(_path_end, TRACE_TOKENS)
            except _OutOfContext:
                session.rewind(mark)
                break
            if rest is None:
                session.rewind(mark)
                print(f"  planned #{name}: the model did not finish it.", flush=True)
                continue
            piece = start + rest[:rest.index("/>") + 2] + "\n"
            before = progress.best
            if progress.better(body + piece):
                session.rewind(mark)
                try:
                    session.feed_text(piece)
                except _OutOfContext:
                    pass
                body += piece
                if on_text is not None:
                    on_text(piece)
                print(f"  planned #{name}: drawn ({before:.3f} -> {progress.best:.3f}).", flush=True)
            else:
                session.rewind(mark)
                print(f"  planned #{name}: left out, it did not bring the drawing closer.", flush=True)
        return body

    @staticmethod
    def _gradients(image, body, on_text, on_status, on_rewind, message, tag):
        """The drawing with its fills fitted to the image's colours, flat or
        as linear gradients (see gradient.py); shown again when it changed."""
        import gradient
        if on_status is not None:
            on_status(message + ".")
        complete = body + ("" if body.endswith("\n") else "\n") + "</svg>"
        fitted, changed = gradient.fit(complete, image, log=lambda line: print(line, flush=True),
                                       tag=tag)
        if not changed:
            return body
        body = fitted[:fitted.rindex("</svg>")]
        if on_rewind is not None and on_text is not None:
            on_rewind(0)
            on_text(body)
        return body

    def _patch(self, image, body, on_text, on_status, finish, on_rewind=None):
        """Lay tiles and missing features, each drawn on its own, over the
        drawing where they bring it closer to the image (see patch.py)."""
        import numpy as np
        import patch
        import pick

        started = monotonic()

        def kept(piece):
            if on_text is not None:
                on_text(piece)

        def draw(crop, attempt, part):
            # Shown at its place in the preview while it is drawn, cut to the
            # cell or feature it is for, and taken back afterwards.
            body_now = patcher.body
            cell = part.region if not isinstance(part.region, np.ndarray) else part.window
            x0, y0, _ = pick.user_point(body_now, image, cell[0], cell[1])
            x1, y1, _ = pick.user_point(body_now, image, cell[2], cell[3])
            show, take_back, end = _streamed_at(body_now, on_text, on_rewind,
                                                pick.placement(body_now, image, part.window), (x0, y0, x1, y1))
            message = f"Drawing {part.label} on its own" + (f", try {attempt + 1}" if attempt else "") + "."
            if on_status is not None:
                on_status(message)
            else:
                print(message, flush=True)
            try:
                return self._zoom(crop, finish=finish, sample=attempt, on_text=show, on_rewind=take_back)
            finally:
                end()

        patcher = patch.Patcher(image, body, draw, on_status, finish,
                                log=lambda message: print(message, flush=True), on_piece=kept)
        if patcher.error is None:
            print("Could not render the drawing to compare it; skipping the patches.", flush=True)
            return body
        first = float(patcher.error.mean())
        try:
            patcher.run_tiles()
            patcher.run_features()
            # Then the whole image, with no grid: its line style as one, and
            # whatever is still missing once that changed.
            if patcher.run_whole():
                patcher.run_features()
        except Exception:
            import traceback
            traceback.print_exc()
            print("The patch step failed; keeping the drawing so far.", flush=True)
        print(f"Patched {patcher.kept} of {patcher.count} part(s) in {monotonic() - started:.1f}s: "
              f"detail difference {first:.3f} -> {float(patcher.error.mean()):.3f}.", flush=True)
        if patcher.restyled and on_text is not None and on_rewind is not None:
            # The whole text changed: show it again from the start.
            on_rewind(0)
            on_text(patcher.body)
        return patcher.body

    def _zoom(self, crop, negative=None, finish=None, on_text=None, on_rewind=None, candidates=1, sample=0):
        """Draw a crop of the source on its own canvas, without repairs; the SVG text or None.

        A small crop is upscaled first, as a small image is: otherwise the
        model sees a 180 px crop as a 2048 px blur. Upscaling keeps the
        aspect ratio, so the drawing still lands on the crop's window."""
        from convert import ConversionError, extract_svg
        crop = self._upscaled(crop)
        if negative is not None:
            negative = self._upscaled(negative)
        try:
            text = self.generate(crop, on_text, on_rewind, repair=False,
                                 negative=negative, finish=finish, candidates=candidates, sample=sample)
            return extract_svg(text).decode("utf-8")
        except ConversionError:
            return None

    def _draw(self, session, on_text, on_rewind, max_tokens, finish=None, temperature=0.0, prefix="", drawn=()):
        """Greedy decoding up to the model's closing </svg>.

        Returns the text up to the last finished top-level element (the session
        is rewound to that point), everything streamed so far, and a note on
        how drawing ended.

        When the drawing starts repeating itself, which greedy decoding does on
        photos and pixel art, it is rewound to the last tag before the
        repetition. Inside a group, the group is closed there and drawing
        goes on greedily with the next part; at the top level, a short
        stretch is sampled at Baidu's recommended photo temperature to get
        past it. Clean artwork never repeats, so it stays fully greedy.
        With a `temperature`, the whole drawing is sampled at it instead.

        With a `prefix`, the session has already been fed that text (the
        start of a drawing continued in a fresh context): drawing goes on
        after it, the returned texts include it, and on_text and on_rewind
        see only what comes after it, at lengths counted without it.
        max_tokens None means no limit but the model's context. `drawn` are
        planned shapes drawn before the prefix. After REFRESH_TOKENS, while
        planned shapes are undrawn, drawing stops at the next finished tag
        with CONTEXT_REFRESH, for the caller to go on in a fresh context."""
        from collections import deque
        from tokenizers.decoders import DecodeStream

        decoder = DecodeStream(skip_special_tokens=True)
        depth = _Depth()
        depth.feed(prefix)
        streamed = prefix
        if on_rewind is not None and prefix:
            shown_rewind = on_rewind
            on_rewind = lambda length: shown_rewind(max(0, length - len(prefix)))  # noqa: E731
        # Points just after a tag, at any depth: (position mark, text length,
        # open tags). Points inside groups matter: models often wrap the whole
        # picture in one <g>, and a rewind to the last top-level point would
        # throw away everything drawn in it.
        boundaries = deque(maxlen=BOUNDARY_HISTORY)
        # Points after each recent token, (mark, text length), for the guard.
        token_ends = deque(maxlen=BOUNDARY_HISTORY)
        guard = _DefsGuard(drawn) if isinstance(session, _Session) else None
        refresh = False
        defs_from = None
        if guard is not None:
            guard.checked = len(prefix)
        # Text length after each token drawn here, for cutting an exact loop
        # down to one copy, and the tokens banned at each cut so far.
        first = len(session.tokens)
        text_at = []
        banned = {}
        last_loop = None
        if prefix:
            boundaries.append((session.light_mark(), len(streamed), tuple(depth.open)))
        escapes = 0
        quiet_until = 0
        greedy_from = 0
        session.temperature = temperature
        stop = ""
        while True:
            if max_tokens is not None and len(session.tokens) >= max_tokens:
                stop = " (stopped: token limit)"
                break
            if finish is not None and finish.is_set() and len(session.tokens) % 64 == 0:
                stop = " (stopped: finish requested)"
                break
            token = session.step()
            if token is None:
                if not session.room(1):
                    stop = CONTEXT_FULL
                break
            fragment = decoder.step(session.tok, token)
            if fragment:
                streamed += fragment
                if on_text is not None:
                    on_text(fragment)
                clean = depth.feed(fragment)
                # A closing tag at depth 1 can only close the root <svg>; a
                # nested <svg> closes deeper (baidu/Unlimited-SVG PR #7).
                if depth.closing_root:
                    break
                if clean:
                    boundaries.append((session.light_mark(), len(streamed), tuple(depth.open)))
                    if refresh:
                        stop = CONTEXT_REFRESH
                        break
                    if "defs" in depth.open:
                        if defs_from is None:
                            defs_from = len(session.tokens)
                        elif len(session.tokens) - defs_from >= DEFS_RUNAWAY:
                            # Close the plan and whatever is open inside it.
                            index = depth.open.index("defs")
                            closer = "".join(f"</{tag}>" for tag in reversed(depth.open[index:])) + "\n"
                            try:
                                session.feed_text(closer)
                            except _OutOfContext:
                                stop = CONTEXT_FULL
                                break
                            streamed += closer
                            if on_text is not None:
                                on_text(closer)
                            depth.feed(closer)
                            boundaries.append((session.light_mark(), len(streamed), tuple(depth.open)))
                            defs_from = None
                            print(f"The plan in <defs> ran past {DEFS_RUNAWAY} tokens; closed it and went on "
                                  "to drawing.", flush=True)
                if guard is not None and ('"' in fragment or ")" in fragment):
                    fixed = guard.repair(session, streamed, token_ends, boundaries)
                    if fixed is not None:
                        length, text, depth = fixed
                        streamed = streamed[:length] + text
                        if on_rewind is not None:
                            on_rewind(length)
                        if on_text is not None:
                            on_text(text)
                        decoder = DecodeStream(skip_special_tokens=True)
            if guard is not None:
                token_ends.append((session.light_mark(), len(streamed)))
            del text_at[max(0, len(session.tokens) - first - 1):]
            text_at.extend([len(streamed)] * (len(session.tokens) - first - len(text_at)))
            count = len(session.tokens)
            if count % PROGRESS_EVERY == 0:
                print(f"  {count - first} tokens drawn.", flush=True)
            if count % LOOP_CHECK_EVERY == 0 and not refresh and count - first >= REFRESH_TOKENS and \
                    isinstance(session, _Session) and _undrawn(streamed, drawn):
                refresh = True
            if session.temperature != temperature and count >= greedy_from:
                # Sampling only has to get past the repeated spot; the rest of
                # the picture follows the model's most likely path again.
                session.temperature = temperature
            if count % LOOP_CHECK_EVERY or count < quiet_until:
                continue
            loop = loop_start(session.tokens)
            if loop is not None and loop[0] + loop[1] > first and isinstance(session, _Session):
                # An exact loop: keep one copy of the repeated block, take the
                # others back, and forbid the token that started the second
                # copy there, so greedy decoding must take another path.
                start, period = loop
                cut = max(start + period, first + 1)
                before = session.mark()
                offset = before[0] - before[1]
                ban = session.tokens[cut] if cut < len(session.tokens) else None
                session.rewind((offset + cut, cut, None))
                length = text_at[cut - first - 1] if cut > first else len(prefix)
                del text_at[cut - first:]
                while boundaries and (boundaries[-1][1] > length or boundaries[-1][0][1] > cut):
                    boundaries.pop()
                while token_ends and token_ends[-1][1] > length:
                    token_ends.pop()
                kept = boundaries[-1] if boundaries else None
                depth = _Depth(kept[2] if kept else ())
                depth.feed(streamed[kept[1] if kept else 0:length])
                streamed = streamed[:length]
                if on_rewind is not None:
                    on_rewind(length)
                decoder = DecodeStream(skip_special_tokens=True)
                if ban is not None:
                    # Never start another copy of the block right after one,
                    # here or anywhere later in the drawing.
                    context = session.tokens[max(first, cut - min(period, LOOP_CONTEXT)):cut]
                    if context:
                        session.forbid(context, ban)
                escapes += 1
                again = last_loop is not None and count - last_loop < ESCALATE_WITHIN
                last_loop = count
                how = "steered away"
                if again and kept is not None and kept[0][1] > first:
                    # Steering was not enough: go back to the last finished
                    # tag and move on from the part being repeated.
                    session.rewind(kept[0])
                    length = kept[1]
                    del text_at[kept[0][1] - first:]
                    while token_ends and token_ends[-1][1] > length:
                        token_ends.pop()
                    streamed = streamed[:length]
                    if on_rewind is not None:
                        on_rewind(length)
                    depth = _Depth(kept[2])
                    if depth.depth >= 2:
                        closer = f"</{depth.open[-1]}>\n"
                        try:
                            session.feed_text(closer)
                        except _OutOfContext:
                            stop = CONTEXT_FULL
                            break
                        streamed += closer
                        if on_text is not None:
                            on_text(closer)
                        depth.feed(closer)
                        text_at.extend([len(streamed)] * (len(session.tokens) - first - len(text_at)))
                        boundaries.append((session.light_mark(), len(streamed), tuple(depth.open)))
                        how = f"closed its <{closer[2:-2]}> group"
                    else:
                        session.temperature = max(ESCAPE_TEMPERATURE, temperature)
                        greedy_from = len(session.tokens) + ESCAPE_TOKENS
                        how = "continued with sampling"
                elif ban is not None:
                    banned.setdefault(cut, set()).add(ban)
                    logits = session.logits.clone()
                    logits[list(banned[cut])] = float("-inf")
                    session.logits = logits
                quiet_until = len(session.tokens) + LOOP_WINDOW
                print(f"Repeating itself after {count} tokens (a block of {period}); kept one copy, "
                      f"took back {count - len(session.tokens)} tokens and {how} (escape {escapes}).", flush=True)
                continue
            if loop is None and not drifting(streamed[-SHAPE_WINDOW * 3:]):
                continue
            # Go back to before the repeated stretch, not into it.
            limit_tokens, limit_text = count - LOOP_WINDOW, len(streamed) - SHAPE_WINDOW
            target = next((b for b in reversed(boundaries)
                           if b[0][1] <= limit_tokens and b[1] <= limit_text), None)
            if target is None:
                stop = " (stopped: repeating itself)"
                break
            escapes += 1
            mark, length, open_tags = target
            session.rewind(mark)
            streamed = streamed[:length]
            if on_rewind is not None:
                on_rewind(length)
            while boundaries and boundaries[-1][1] > length:
                boundaries.pop()
            decoder = DecodeStream(skip_special_tokens=True)
            depth = _Depth(open_tags)
            rewound = count - len(session.tokens)
            quiet_until = len(session.tokens) + LOOP_WINDOW
            if depth.depth >= 2:
                # The repetition is inside a group, such as hair strands drawn
                # one after another: what came before it is kept, the group is
                # closed, and the model goes on greedily with the next part.
                closer = f"</{depth.open[-1]}>\n"
                try:
                    session.feed_text(closer)
                except _OutOfContext:
                    stop = CONTEXT_FULL
                    break
                streamed += closer
                if on_text is not None:
                    on_text(closer)
                depth.feed(closer)
                boundaries.append((session.light_mark(), len(streamed), tuple(depth.open)))
                how = f"closed its <{closer[2:-2]}> group"
            else:
                session.temperature = max(ESCAPE_TEMPERATURE, temperature)
                greedy_from = len(session.tokens) + ESCAPE_TOKENS
                how = "continued with sampling"
            print(f"Repeating itself after {count} tokens; rewound {rewound} tokens and {how} "
                  f"(escape {escapes}).", flush=True)
        if escapes and not stop:
            stop = f" ({escapes} repetition escape{'s' if escapes > 1 else ''})"
        if not boundaries:
            return None, streamed, stop, 0
        mark, length, open_tags = boundaries[-1]
        session.rewind(mark)
        # Close the groups still open there, and let the model see them closed.
        closers = _Depth(open_tags).closers()
        if closers:
            closers += "\n"
            try:
                session.feed_text(closers)
            except _OutOfContext:
                pass
        return streamed[:length] + closers, streamed, stop, length


def _mended(body):
    """body as valid SVG text without its closing tag: unchanged when it
    parses, repaired by extract_svg when it does not, None when it cannot be."""
    from xml.etree import ElementTree
    from convert import ConversionError, extract_svg
    complete = body + ("" if body.endswith("\n") else "\n") + "</svg>"
    try:
        ElementTree.fromstring(complete)
        return body
    except ElementTree.ParseError:
        pass
    try:
        svg = extract_svg(complete).decode("utf-8")
    except ConversionError:
        return None
    return svg[:svg.rindex("</svg>")] + "\n"


class _Progress:
    """Whether a continued drawing is closer to the image than before."""

    def __init__(self, image):
        self.image, self.best = image, None

    def better(self, body):
        import pick
        from convert import ConversionError, extract_svg
        try:
            score = pick.score(self.image, extract_svg(body + ("" if body.endswith("\n") else "\n") + "</svg>"))
        except ConversionError:
            return False
        if self.best is not None and score >= self.best - MIN_GAIN:
            return False
        self.best = score
        return True


def _continuation_prefix(body, tail=CONTINUE_TAIL):
    """What a fresh context is fed to continue `body`: its root tag, its
    <defs>, so later shapes can still use them, and its last finished
    top-level shapes, at most CONTINUE_TAIL characters, so the model sees
    where it was and what it drew last."""
    head = re.search(r"<svg\b[^>]*>", body)
    if head is None:
        return body
    defs = "".join(re.findall(r"<defs\b.*?</defs\s*>", body, re.DOTALL))
    drawn_from = body.rfind("</defs>")
    drawn_from = drawn_from + len("</defs>") if drawn_from >= 0 else head.end()
    # Points just after a top-level element: the tail starts at the first one
    # that leaves at most CONTINUE_TAIL characters.
    depth, start = _Depth(), len(body)
    for index, char in enumerate(body):
        depth.feed(char)
        if index + 1 >= drawn_from and depth.clean and depth.depth == 1 and \
                len(body) - (index + 1) <= tail:
            start = index + 1
            break
    return f"{body[:head.end()]}\n{defs}\n{body[start:].lstrip()}"


class _DefsGuard:
    """Catch a reference to an id the drawing never defined as it is written,
    and let the model choose among the ids its <defs> do define.

    A renderer paints a shape whose fill or gradient is missing with nothing
    at all. extract_svg mends a misspelt id that shares a prefix with a real
    one; this also mends a name that matches nothing, by the model's own
    choice. Only references after </defs> to an id defined nowhere yet are
    touched. Ported from the live <defs> constraint in
    filliptm/ComfyUI-FL-UnlimitedSVG (MIT), which scores only each id's first
    token; this scores the whole id."""

    def __init__(self, drawn=()):
        self.checked = 0
        self.fixes = 0
        # Each wrong id is pointed at the same id every time it recurs.
        self.chosen = {}
        # Planned shapes drawn before this context (a continuation's earlier part).
        self.drawn = set(drawn)
        self.steered = 0

    def _wrong(self, streamed):
        """The first new reference to an undefined id: (match, <defs> ids of
        the kind it may point at)."""
        end = streamed.find("</defs>")
        if end < 0:
            return None
        start = max(end + len("</defs>"), self.checked)
        found = None
        defined = None
        for match in REFERENCE.finditer(streamed, start):
            if defined is None:
                defined = set(DEFINED_ID.findall(streamed))
            if match.group(2) not in defined:
                found = match
                break
            undrawn = self._stale(streamed, match, end)
            if undrawn:
                self.checked = match.end()
                return match, undrawn, True
        if found is None:
            # A reference still being written ends within the last few characters.
            self.checked = max(start, len(streamed) - 64)
            return None
        self.checked = found.end()
        kinds = None
        if found.group(1) == "url(#":
            attribute = REFERENCE_ATTRIBUTE.search(streamed, max(0, found.start() - 40), found.start())
            kinds = REFERENCE_KINDS.get(attribute.group(1)) if attribute else None
            if kinds is None:
                return None
        defs = streamed[max(0, streamed.find("<defs")):end]
        candidates = list(dict.fromkeys(i for tag, i in DEFINED_ELEMENT.findall(defs)
                                        if kinds is None or tag in kinds))
        return (found, candidates, False) if candidates else None

    def _stale(self, streamed, match, defs_end):
        """The planned shapes not drawn yet, when `match` draws a planned shape
        again that was drawn in another group; None otherwise. Drawing one
        shape twice in one group, a fill and then a hatch, is how the model
        layers it."""
        if match.group(1) != 'href="#':
            return None
        name = match.group(2)
        planned = list(dict.fromkeys(i for tag, i in DEFINED_ELEMENT.findall(streamed[:defs_end])
                                     if tag in PLANNED_SHAPES))
        if name not in planned:
            return None
        before = streamed[defs_end:match.start()]
        used = self.drawn | set(USED_SHAPE.findall(before))
        if name not in used:
            return None
        undrawn = [shape for shape in planned if shape not in used]
        if not undrawn:
            return None
        last = streamed.rfind(f'href="#{name}"', defs_end, match.start())
        if last >= 0 and _group_at(streamed, last) == _group_at(streamed, match.start()):
            return None
        return undrawn

    def repair(self, session, streamed, token_ends, boundaries):
        """Rewrite the reference; (text length kept, new text after it, depth
        tracker) or None when nothing changed."""
        wrong = self._wrong(streamed)
        if wrong is None or not session.room(DEFS_ROOM):
            return None
        match, candidates, stale = wrong
        if not stale and self.fixes >= DEFS_FIXES:
            return None
        start, closer = match.start(2), match.group(3)
        target = next(((mark, length) for mark, length in reversed(token_ends) if length <= start), None)
        if target is None:
            return None
        mark, length = target
        session.rewind(mark)
        head = streamed[length:start]
        session.feed_text(head)
        if stale:
            # A planned part not drawn yet, the one the model finds likeliest here.
            choice = _likeliest(session, candidates[:DEFS_CANDIDATES], closer)
            self.steered += 1
        else:
            choice = self.chosen.get(match.group(2))
            if choice not in candidates:
                choice = _likeliest(session, candidates[:DEFS_CANDIDATES], closer)
                self.chosen[match.group(2)] = choice
            self.fixes += 1
        session.feed_text(choice + closer)
        text = head + choice + closer
        self.checked = length + len(text)
        if stale:
            print(f"Steered #{match.group(2)}, drawn already in another part, to #{choice}, a planned shape "
                  f"not drawn yet ({len(candidates) - 1} more left).", flush=True)
        else:
            print(f"Pointed #{match.group(2)} at #{choice}, which the drawing defines.", flush=True)
        # Rebuild the tag tracker from the last point before the change.
        while boundaries and boundaries[-1][1] > length:
            boundaries.pop()
        while token_ends and token_ends[-1][1] > length:
            token_ends.pop()
        kept = boundaries[-1] if boundaries else None
        depth = _Depth(kept[2] if kept else ())
        depth.feed((streamed[:length] + text)[kept[1] if kept else 0:])
        return length, text, depth


# Elements in <defs> that are parts of the picture, as opposed to paints,
# clips and filters, and a shape drawn by reference.
PLANNED_SHAPES = {"path", "g", "rect", "circle", "ellipse", "polygon", "polyline", "line", "symbol"}
USED_SHAPE = re.compile(r'href="#([^"]+)"')
_GROUP_TAG = re.compile(r"<(/?)g\b(?:[^>\"']|\"[^\"]*\"|'[^']*')*?(/?)>")


def _group_at(text, position):
    """Where the innermost <g> still open at `position` starts; -1 at the top."""
    depth = 0
    for tag in reversed(list(_GROUP_TAG.finditer(text, 0, position))):
        if tag.group(1):
            depth += 1
        elif tag.group(2):
            continue
        elif depth:
            depth -= 1
        else:
            return tag.start()
    return -1


def _undrawn(text, drawn=()):
    """Planned shapes of the drawing's <defs> it has not drawn yet."""
    end = text.find("</defs>")
    if end < 0:
        return []
    used = set(drawn) | set(USED_SHAPE.findall(text[end:]))
    return [i for tag, i in DEFINED_ELEMENT.findall(text[:end]) if tag in PLANNED_SHAPES and i not in used]


def _likeliest(session, candidates, closer):
    """The candidate id the model finds most likely here, followed by closer."""
    import torch
    base = session.mark()
    best, best_score = candidates[0], float("-inf")
    for candidate in candidates:
        ids = session.tok.encode(candidate + closer, add_special_tokens=False).ids
        score = 0.0
        for index, token in enumerate(ids):
            score += float(torch.log_softmax(session.logits, dim=-1)[token])
            if score <= best_score:
                break
            if index + 1 < len(ids):
                session.feed([token])
        if score > best_score:
            best, best_score = candidate, score
        session.rewind(base)
    return best


def _can_render():
    """True when the repair's renderer is installed.

    Installs made before the repair existed lack resvg-py until Update runs;
    they keep converting, just without the repair."""
    from importlib.util import find_spec
    if find_spec("resvg_py") and find_spec("scipy"):
        return True
    print("Skipping the repair step: run Update in Pinokio to install resvg-py.", flush=True)
    return False


class _Session:
    """Greedy decoder over the node's model that can rewind its KV cache.

    The node's own generate() only runs forward. Repairs need to try a shape,
    look at it, and take it back, so this keeps the cache and position itself.

    With a fast decoder (fast_decode.py), greedy steps are decoded MULTI at a
    time on the GPU and handed out one by one. Those tokens are already in
    the cache past the session's position; any other call first settles the
    session at its position, so the ones not taken are simply overwritten."""

    def __init__(self, model, tok, items, device, fast=None):
        self.model, self.tok, self.device = model, tok, device
        self.dtype = model.compute_dtype
        self.limit = model.net.config.max_position_embeddings - 1
        self.state = model.net.model.init_state(self.limit + 1, device=device, dtype=self.dtype)
        self.tokens = []
        self.temperature = 0.0
        self.seed = 0
        self.generator = None
        # Loops already escaped: after these tokens, never this token again
        # ({context length: {context: banned tokens}}).
        self.rules = {}
        # Tokens decoded ahead: [tokens, logits after each, first position,
        # taken, temperature].
        self._ahead = None
        self._logits = self._forward(model._build_embeds(items, device, self.dtype))
        self.fast = fast(self.state) if fast is not None else None

    @property
    def logits(self):
        if self._ahead is not None and self._logits is None:
            history, taken = self._ahead[1], self._ahead[3]
            self._logits = history[taken - 1].clone()
        return self._logits

    @logits.setter
    def logits(self, value):
        self._logits = value

    def _settle(self):
        """Drop the tokens decoded ahead and point the cache at the position."""
        if self._ahead is not None:
            self._logits = self.logits
            self._ahead = None
        for cache in self.state["layers"]:
            cache.n = self.state["pos"]

    def _forward(self, embeds):
        hidden = self.model.net.model.forward_embeds(embeds, self.state)[:, -1]
        return self.model.net.lm_head(hidden).float()[0]

    def _embed(self, ids):
        import torch
        return self.model.net.model.embed_tokens(
            torch.tensor([ids], dtype=torch.long, device=self.device), out_dtype=self.dtype)

    def _reserve(self, count):
        """Grow the cache to hold `count` more tokens, as the node's would."""
        for cache in self.state["layers"]:
            cache._ensure_capacity(self.state["pos"] + count, cache.k)

    def _fast_call(self, call):
        """call() on the fast decoder, or None after turning it off on failure."""
        import fast_decode
        try:
            return call()
        except Exception as exc:  # a kernel that fails to build or launch
            fast_decode.disable(f"{type(exc).__name__}: {exc}")
            self.fast = None
            return None

    def room(self, count):
        return self.state["pos"] + count <= self.limit

    def mark(self):
        self._settle()
        return self.state["pos"], len(self.tokens), self.logits

    def light_mark(self):
        """A mark without the logits: cheap to keep many, re-derived on rewind."""
        return self.state["pos"], len(self.tokens), None

    def rewind(self, mark):
        position, count, logits = mark
        self._settle()
        if logits is None:
            # Rewind one token further and feed it again to get its logits back.
            last = self.tokens[count - 1]
            self.rewind((position - 1, count - 1, self.logits))
            self.feed([last])
            return
        self.state["pos"] = position
        for cache in self.state["layers"]:
            cache.n = position
        del self.tokens[count:]
        self._logits = logits

    def feed(self, ids):
        if not ids:
            return
        self._settle()
        if not self.room(len(ids)):
            raise _OutOfContext
        if self.fast is not None and len(ids) == 1:
            position = self.state["pos"]
            self._reserve(1)
            logits = self._fast_call(lambda: self.fast.feed(ids[0], position))
            if logits is not None:
                self._logits = logits
                self.state["pos"] = position + 1
                for cache in self.state["layers"]:
                    cache.n = position + 1
                self.tokens.extend(ids)
                return
        self._logits = self._forward(self._embed(ids))
        self.tokens.extend(ids)

    def feed_text(self, text):
        self.feed(self.tok.encode(text, add_special_tokens=False).ids)

    def feed_long(self, text):
        """feed_text for a whole drawing, in chunks of FEED_CHUNK tokens."""
        ids = self.tok.encode(text, add_special_tokens=False).ids
        for start in range(0, len(ids), FEED_CHUNK):
            self.feed(ids[start:start + FEED_CHUNK])

    def _random(self):
        """The sampling generator; the seed keeps sampled drawings reproducible."""
        import torch
        if self.generator is None:
            self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
        return self.generator

    def _decode_ahead(self):
        """Decode MULTI tokens ahead on the GPU; False if it cannot."""
        import fast_decode
        if self.fast is None or not self.room(fast_decode.MULTI):
            return False
        self._settle()
        position, temperature = self.state["pos"], self.temperature
        generator = self._random() if temperature > 0 else None
        self._reserve(fast_decode.MULTI)
        result = self._fast_call(lambda: self.fast.run(self.logits, position, temperature, generator))
        if result is None:
            return False
        tokens, history = result
        self._ahead = [tokens, history, position, 0, temperature]
        return True

    def forbid(self, context, token):
        """Never write `token` right after the tokens `context` again."""
        self.rules.setdefault(len(context), {}).setdefault(tuple(context), set()).add(token)

    def _forbidden(self):
        """Tokens the rules forbid at the current position."""
        banned = set()
        for length, contexts in self.rules.items():
            if len(self.tokens) >= length:
                banned |= contexts.get(tuple(self.tokens[-length:]), set())
        return banned

    def step(self):
        """Append the next token; None at end of text or of the context.

        Greedy unless `temperature` was raised to escape a repetition; the
        fixed seed keeps such drawings reproducible. A token a loop rule
        forbids here is never taken: the next best one is."""
        import torch
        if getattr(self, "rules", None):
            banned = self._forbidden()
            if banned:
                ahead = self._ahead
                upcoming = ahead[0][ahead[3]] if ahead is not None and ahead[3] < len(ahead[0]) else None
                if ahead is None or upcoming in banned:
                    self._settle()
                    logits = self.logits.clone()
                    logits[list(banned)] = float("-inf")
                    self._logits = logits
                    return self._slow_step()
        ahead = self._ahead
        if ahead is not None and ahead[4] != self.temperature:
            self._settle()
            ahead = None
        if (ahead is None or ahead[3] == len(ahead[0])) and self._decode_ahead():
            ahead = self._ahead
        if ahead is not None and ahead[3] < len(ahead[0]):
            tokens, _, position, taken, _ = ahead
            token = tokens[taken]
            if token == EOS_TOKEN or not self.room(1):
                self._settle()
                return None
            ahead[3] = taken + 1
            self._logits = None
            self.state["pos"] = position + taken + 1
            self.tokens.append(token)
            return token
        return self._slow_step()

    def _slow_step(self):
        """One token from the current logits, without the fast decoder."""
        import torch
        if self.temperature > 0:
            probs = torch.softmax(self.logits / self.temperature, dim=-1)
            token = int(torch.multinomial(probs, 1, generator=self._random()))
        else:
            token = int(self.logits.argmax())
        if token == EOS_TOKEN or not self.room(1):
            return None
        self.feed([token])
        return token

    def continue_until(self, done, limit):
        """Generate until done(text) is true for the new text; return it or None."""
        from tokenizers.decoders import DecodeStream

        decoder = DecodeStream(skip_special_tokens=True)
        text = ""
        for _ in range(limit):
            token = self.step()
            if token is None:
                return None
            text += decoder.step(self.tok, token) or ""
            verdict = done(text)
            if verdict is not None:
                return text if verdict else None
        return None


class _Contrast:
    """Two sessions decoded in lockstep: the image, and the image with the
    region being repaired greyed out.

    Each step takes (1 + alpha) times the first session's logits minus alpha
    times the second's, which favours what that region shows over what the
    model would write anyway (contrastive region guidance, Wan et al., ECCV
    2024; the same form as VCD). Only tokens the first session already finds
    plausible may win, so SVG syntax cannot break."""

    def __init__(self, image, masked):
        self.image, self.masked = image, masked
        self.tok = image.tok

    @property
    def tokens(self):
        return self.image.tokens

    @property
    def temperature(self):
        return self.image.temperature

    @temperature.setter
    def temperature(self, value):
        self.image.temperature = value

    # Marks keep the session layout (position, token count, extra) so the
    # drawing loop can read the token count; the extra holds both marks.
    def light_mark(self):
        image = self.image.light_mark()
        return image[0], image[1], (image, self.masked.light_mark())

    def mark(self):
        image = self.image.mark()
        return image[0], image[1], (image, self.masked.mark())

    def rewind(self, mark):
        image, masked = mark[2]
        self.image.rewind(image)
        self.masked.rewind(masked)

    def feed_text(self, text):
        self.image.feed_text(text)
        self.masked.feed_text(text)

    def step(self):
        import torch
        logits = self.image.logits
        probs = torch.softmax(logits, dim=-1)
        guided = (1 + CRG_ALPHA) * logits - CRG_ALPHA * self.masked.logits
        guided = torch.where(probs >= CRG_BETA * probs.max(), guided, torch.full_like(guided, float("-inf")))
        if self.image.temperature > 0:
            if self.image.generator is None:
                self.image.generator = torch.Generator(device=self.image.device).manual_seed(0)
            token = int(torch.multinomial(torch.softmax(guided / self.image.temperature, dim=-1), 1,
                                          generator=self.image.generator))
        else:
            token = int(guided.argmax())
        if token == EOS_TOKEN or not self.image.room(1) or not self.masked.room(1):
            return None
        self.image.feed([token])
        self.masked.feed([token])
        return token


class _OutOfContext(Exception):
    pass


class _Depth:
    """Track SVG element nesting over streamed text.

    feed() returns True when the text so far ends just after a tag inside the
    root <svg> (plus whitespace): a clean point to stop or rewind to, at any
    depth. closers() is the text that closes the groups still open there."""

    def __init__(self, open_tags=()):
        self.open = list(open_tags)
        self.state = "text"
        self.closing = False
        self.name = ""
        self.naming = False
        self.root_closed = False
        self.quote = None
        self.previous = ""
        self.clean = False

    @property
    def depth(self):
        return len(self.open)

    def closers(self):
        """Closing tags for every open element but the root <svg>."""
        return "".join(f"</{name}>" for name in reversed(self.open[1:]))

    def feed(self, chunk):
        for char in chunk:
            if self.state == "text":
                if char == "<":
                    self.state, self.clean = "open", False
                elif not char.isspace():
                    self.clean = False
            elif self.state == "open":
                if char == "/":
                    self.state, self.closing, self.naming, self.name = "tag", True, True, ""
                elif char in "!?":
                    self.state = "declaration"
                else:
                    self.state, self.closing, self.naming, self.name = "tag", False, True, char
            elif self.state == "declaration":
                if char == ">":
                    self.state = "text"
            elif self.quote:
                if char == self.quote:
                    self.quote = None
            elif char in "\"'":
                self.quote = char
            elif char == ">":
                if self.closing:
                    if self._ends_root():
                        # The model sometimes closes the root with groups still
                        # open; that is the end of the drawing all the same.
                        self.root_closed = True
                        self.open.clear()
                    elif self.open:
                        self.open.pop()
                elif self.previous != "/":
                    self.open.append(self.name)
                self.state = "text"
                self.clean = self.depth >= 1
            elif self.naming:
                if char.isspace() or char == "/":
                    self.naming = False
                else:
                    self.name += char
            self.previous = char
        return self.clean

    def _ends_root(self):
        # </svg> closes the root unless the model opened a nested <svg>.
        return self.closing and self.name == "svg" and self.open.count("svg") <= 1

    @property
    def closing_root(self):
        """True once the text has started (or finished) the root's closing tag."""
        if self.root_closed:
            return True
        if self.state != "tag" or not self.closing:
            return False
        return self.depth == 1 or (not self.naming and self._ends_root())


class _Repair:
    """Add the shapes a finished drawing still misses, inside the same generation.

    The drawing is rendered and compared with the image. For the largest wrong
    region three kinds of shape are tried: the drawing's own <defs> shapes that
    cover the region, with each fill the drawing uses; a fresh drawing of the
    surrounding crop, which the model draws far better because the crop fills
    its whole canvas; and new paths the model traces from the region's
    corners. The closest option is fed back to the model so later repairs see
    it, and an option that does not improve the drawing is dropped."""

    def __init__(self, session, image, body, on_text, zoom=None, on_status=None, finish=None, on_rewind=None):
        self.session, self.image, self.body, self.on_text = session, image, body, on_text
        self.on_rewind = on_rewind
        self.zoom = zoom
        self.on_status = on_status
        self.finish = finish
        self.can_trace = True
        self.drawn = {}
        self.failed_windows = []
        self.svg = None
        self.score = None
        # Whether the drawing changed since the last pass over its shapes.
        self.changed = True
        # Tone gradients added so far, for unique ids.
        self.tones = 0
        # In a line drawing, traced repairs are strokes in the ink's style.
        import pick
        self.line = pick.line_style(image)

    def _render(self, text):
        """The drawing's SVG and score, or (None, FAILED) if it is not valid
        XML as written. extract_svg would repair small XML mistakes, but the
        repair keeps building on the text itself, so a candidate must parse
        without repair."""
        import pick
        from xml.etree import ElementTree
        from convert import ConversionError, extract_svg
        complete = text + ("" if text.endswith("\n") else "\n") + "</svg>"
        try:
            ElementTree.fromstring(complete)
            svg = extract_svg(complete)
        except (ConversionError, ElementTree.ParseError):
            return None, pick.FAILED
        return svg, pick.score(self.image, svg)

    @staticmethod
    def _rated(overlay, pieces):
        """(score, piece) for each piece; FAILED for one that harms what it paints."""
        return [(overlay.acceptable(piece), piece) for piece in pieces]

    def _trace(self, opening, x, y):
        """Let the model choose a fill, then trace a path from (x, y). The session is left unchanged."""
        session = self.session
        mark = session.mark()
        try:
            session.feed_text(opening + '<path fill="')
            fill = session.continue_until(lambda text: True if '"' in text else None, FILL_TOKENS)
            session.rewind(mark)
            if fill is None:
                return None
            fill = fill.split('"', 1)[0]
            start = f' d="M{x} {y}'
            session.feed_text(f'{opening}<path fill="{fill}"{start}')
            shape = session.continue_until(_path_end, TRACE_TOKENS)
        except _OutOfContext:
            shape = None
        session.rewind(mark)
        if shape is None:
            return None
        return fill, start + shape[:shape.index("/>") + 2]

    def run(self):
        import pick

        started = monotonic()
        self.svg, self.score = self._render(self.body)
        first = self.score
        kept, removed, retoned, polished, zooms, rounds = 0, 0, 0, 0, 0, 0
        # Coarse to fine: at each detail level, rounds over all wrong areas
        # continue while a round still improves the drawing; then the next
        # level looks for subtler differences and smaller areas. Every kept
        # repair or removal lowers the score by at least MIN_GAIN or
        # REMOVE_GAIN, so this always ends.
        for level, (threshold, min_area) in enumerate(REFINE_LEVELS, 1):
            progress = True
            while progress and self.svg is not None and not self._finishing():
                progress, tried, rounds = False, set(), rounds + 1
                if self.changed:
                    # First take out shapes the model drew wrong, such as hair
                    # over the face or a stray line; then give its remaining
                    # hatching the image's tone. Toning first would make a
                    # wrong layer look half right and keep it. Both come
                    # before additions, so what is added next lands on the page.
                    self.changed = False
                    for step, name in ((self._remove, "removal"), (self._retone, "shading"),
                                       (self._polish, "colour and position")):
                        try:
                            done = step(pick)
                        except Exception:
                            import traceback
                            traceback.print_exc()
                            print(f"The {name} step failed; keeping the drawing so far.", flush=True)
                            return self.body
                        if step == self._retone:
                            retoned += done
                        elif step == self._remove:
                            removed += done
                        else:
                            polished += done
                        progress = progress or done > 0
                while not self._finishing():
                    regions = [region for region in pick.problem_regions(
                                   self.image, self.svg, threshold=threshold, min_area=min_area)
                               if _key(region) not in tried]
                    if not regions:
                        break
                    region = regions[0]
                    tried.add(_key(region))
                    self._status(f"Repairing at detail level {level} of {len(REFINE_LEVELS)}: area {len(tried)} "
                                 f"of {len(tried) + len(regions) - 1}, {kept} shape(s) added, "
                                 f"difference {first:.3f} -> {self.score:.3f}.")
                    try:
                        result = self._repair_region(pick, region, zooms)
                    except _OutOfContext:
                        result, self.can_trace = None, False
                    except Exception:
                        # Keep the drawing so far rather than fail the conversion.
                        import traceback
                        traceback.print_exc()
                        print("The repair step failed; keeping the drawing so far.", flush=True)
                        return self.body
                    if result is None:
                        continue
                    zooms = result
                    kept += 1
                    progress = True
                    self.changed = True
        if first is not None:
            print(f"Repaired {kept} region(s), removed {removed} shape(s), shaded {retoned} and "
                  f"fitted {polished} in {rounds} round(s), "
                  f"{monotonic() - started:.1f}s: "
                  f"difference {first:.3f} -> {self.score:.3f}.", flush=True)
        return self.body

    def _remove(self, pick):
        """Take out the drawing's own shapes and groups whose absence brings it
        closer to the image; the number taken out.

        Each shape is tried alone first. The ones that help are then taken
        out best first, each checked again against the drawing as it is by
        then, since two shapes can cover for each other. A removal that makes
        a clear share of the pixels it uncovers worse is refused."""
        def complete(text):
            return text + ("" if text.endswith("\n") else "\n") + "</svg>"

        body = self.body
        spans = _patch_units(body, pick.with_underlays(body, pick.drawn_elements(body)))
        judge = pick.Removal(self.image, complete(body))
        current = float(judge.base_error.mean())
        helpful = []
        for number, span in enumerate(spans, 1):
            if self._finishing():
                return 0
            if number % 25 == 1:
                self._status(f"Checking the drawing's own shapes: {number} of {len(spans)}, "
                             f"difference {current:.3f}.")
            score, harm, coarse = judge.judge(complete(pick.without(body, [span])))
            if harm <= pick.HARM_LIMIT and score < current - REMOVE_GAIN and coarse < judge.base_coarse:
                helpful.append((score, span))
        taken = []
        for _, (start, end) in sorted(helpful):
            if self._finishing():
                break
            if any(s <= start and end <= e for s, e in taken):
                continue  # already gone with a group around it
            trial = pick.without(body, taken + [(start, end)])
            score, harm, coarse = judge.judge(complete(trial))
            if harm > pick.HARM_LIMIT or score >= current - REMOVE_GAIN or coarse >= judge.base_coarse:
                continue
            taken.append((start, end))
            print(f"  removed {body[start:end].strip()[:60]!r}: difference {current:.3f} -> {score:.3f}",
                  flush=True)
            current = score
            judge = pick.Removal(self.image, complete(trial))
        if not taken:
            return 0
        self.body = pick.without(body, taken)
        self.svg, self.score = self._render(self.body)
        self.changed = True
        if self.on_text is not None:
            # Rewrite the preview from the first shape taken out.
            first = min(start for start, _ in taken)
            if self.on_rewind is not None:
                self.on_rewind(first)
                self.on_text(self.body[first:])
        return len(taken)

    def _retone(self, pick):
        """Give the drawing's own hatched shapes the image's tone; the number changed.

        The model's hatch patterns are sparse, so its shadows come out pale
        wherever it shades. Each pattern-filled shape is tried with a flat
        copy in the image's colour under it, kept when the drawing gets
        closer, at the coarse blur too, without making what it covers
        clearly worse: a shape over both light and dark areas would get a
        muddy average and is left alone."""
        def complete(text):
            return text + ("" if text.endswith("\n") else "\n") + "</svg>"

        shapes = pick.pattern_shapes(self.body)
        if not shapes:
            return 0
        body = self.body
        judge = pick.Removal(self.image, complete(body))
        current = float(judge.base_error.mean())
        first, count = None, 0
        # From the end, so earlier positions stay valid as text is inserted.
        for number, (start, end) in enumerate(reversed(shapes), 1):
            if self._finishing():
                break
            if number % 25 == 1:
                self._status(f"Matching the drawing's shading: {number} of {len(shapes)}, "
                             f"difference {current:.3f}.")
            if pick.has_underlay(body, start):
                continue
            mask = pick.shape_mask(self.image, complete(body), start, end)
            if mask is None:
                continue
            needed = min(REMOVE_GAIN, TONE_GAIN * mask.sum() / mask.size)
            rated = []
            for kind, added in pick.shading_options(self.image, body, body[start:end], mask,
                                                    f"usvg-tone{self.tones}"):
                trial = body[:start] + added + body[start:]
                score, harm, coarse = judge.judge(complete(trial))
                # A tone that turns crisp hatching into a smooth grey is refused.
                if harm <= pick.HARM_LIMIT and coarse < judge.base_coarse and \
                        ("hatching" in kind or judge.keeps_texture(mask)):
                    rated.append((score, kind, trial))
            best = pick.choose_shading(rated, current, needed)
            if best is None:
                continue
            score, kind, trial = best
            self.tones += 1
            print(f"  shaded {body[start:end][:50]!r} with {kind}: difference {current:.3f} -> {score:.3f}",
                  flush=True)
            body, current, first, count = trial, score, start, count + 1
            judge = pick.Removal(self.image, complete(body))
        if not count:
            return 0
        self.body = body
        self.svg, self.score = self._render(self.body)
        self.changed = True
        if self.on_text is not None and self.on_rewind is not None:
            self.on_rewind(first)
            self.on_text(self.body[first:])
        return count

    def _polish(self, pick):
        """Fit the colours of the drawing's shapes and the positions of its
        groups to the image (see polish.py); the number of changes kept."""
        import polish

        def complete(text):
            return text + ("" if text.endswith("\n") else "\n") + "</svg>"

        self._status("Fitting the drawing's colours and positions to your image.")
        body = self.body
        judge = pick.Removal(self.image, complete(body))
        current = float(judge.base_error.mean())
        changes = []
        colours = polish.colour_edits(self.image, body)
        if colours:
            trial = polish.apply(body, colours)
            score, harm, coarse = judge.judge(complete(trial))
            if harm <= pick.HARM_LIMIT and score < current - REMOVE_GAIN and coarse <= judge.base_coarse:
                print(f"  fitted {len(colours)} colour(s): difference {current:.3f} -> {score:.3f}", flush=True)
                changes += colours
                body, current = trial, score
                judge = pick.Removal(self.image, complete(body))
        if self._finishing():
            return 0
        best = None
        for factor in polish.STROKE_FACTORS:
            weights = polish.stroke_weight_edits(body, factor)
            if not weights:
                break
            score, harm, _ = judge.judge(complete(polish.apply(body, weights)))
            if harm <= pick.HARM_LIMIT and score < current - REMOVE_GAIN and (best is None or score < best[0]):
                best = (score, factor, weights)
        if best is not None:
            score, factor, weights = best
            print(f"  stroke widths x{factor:g}: difference {current:.3f} -> {score:.3f}", flush=True)
            changes += weights
            body, current = polish.apply(body, weights), score
            judge = pick.Removal(self.image, complete(body))
        if self._finishing():
            return 0
        moves = polish.group_moves(self.image, body, judge, REMOVE_GAIN)
        if moves:
            trial = polish.apply(body, moves)
            score, _, _ = judge.judge(complete(trial))
            print(f"  moved {len(moves)} group(s): difference {current:.3f} -> {score:.3f}", flush=True)
            body = trial
        count = len(changes) + len(moves)
        if not count:
            return 0
        first = next((i for i, (a, b) in enumerate(zip(self.body, body)) if a != b), len(self.body))
        self.body = body
        self.svg, self.score = self._render(self.body)
        self.changed = True
        if self.on_text is not None and self.on_rewind is not None:
            self.on_rewind(first)
            self.on_text(self.body[first:])
        return count

    def _zoom_preview(self, transform, clip=None):
        """Stream a close-up into the preview at its place (see _streamed_at)."""
        return _streamed_at(self.body, self.on_text, self.on_rewind, transform, clip)

    def _finishing(self):
        return self.finish is not None and self.finish.is_set()

    def _status(self, message):
        if self.on_status is not None:
            self.on_status(message)

    def _repair_region(self, pick, region, zooms):
        """Try every kind of repair for one region and keep the best one.

        Returns the new zoom count when a repair was kept, None otherwise."""
        opening = ("" if self.body.endswith("\n") else "\n") + "  "
        clear = self.score - max(CLEAR_GAIN, REGION_SHARE * region.potential)
        overlay = pick.Overlay(self.image, self.body)
        # The drawing's own <defs> shapes need no model call. A zoomed drawing
        # usually beats them, so it competes whenever the crop has enough
        # pixels; traces run only while nothing clearly helps.
        rated = self._rated(overlay, [f'{opening}<use href="#{shape_id}" fill="{fill}"/>\n'
                                      for shape_id in pick.defined_shapes(self.body)
                                      if pick.shape_overlap(self.image, self.body, shape_id, region) >= SHAPE_OVERLAP
                                      for fill in pick.fill_options(self.body, None, region)])
        # A close-up can only add what the drawing misses. Areas that differ
        # in tone or texture alone, such as a photo's vignette or a lighter
        # shadow, are left to the shading step, and lines the drawing has but
        # the image lacks to the removal step: redrawn, they only gain made-up
        # texture.
        window = (pick.zoom_window(self.image, region)
                  if self.zoom is not None and region.missing >= ZOOM_MISSING else None)
        if window is not None and any(_overlap(window, failed) >= ZOOM_SIMILAR for failed in self.failed_windows):
            window = None  # a close-up of nearly this area already brought nothing
        if window is not None:
            # Decoding is deterministic, so a window drawn in an earlier round
            # would come out the same: reuse it.
            if window not in self.drawn:
                self._status("Drawing a close-up of the area to compare.")
                crop = self.image.crop(window)
                negative = None
                if CRG:
                    # Grey out the object being repaired, as the model's own
                    # padding does, for the guidance's contrast pass.
                    from PIL import ImageDraw
                    fx0, fy0, fx1, fy1 = pick.focus_box(self.image, region)
                    negative = crop.copy()
                    ImageDraw.Draw(negative).rectangle(
                        (fx0 - window[0], fy0 - window[1], fx1 - window[0], fy1 - window[1]), fill=(127, 127, 127))
                focus = pick.focus_box(self.image, region)
                x0, y0, _ = pick.user_point(self.body, self.image, focus[0], focus[1])
                x1, y1, _ = pick.user_point(self.body, self.image, focus[2], focus[3])
                show, take_back, end = self._zoom_preview(pick.placement(self.body, self.image, window),
                                                          (x0, y0, x1, y1))
                try:
                    drawing = self.zoom(crop, negative, on_text=show, on_rewind=take_back)
                finally:
                    end()
                if self._finishing():
                    return None
                self.drawn[window] = drawing
            drawing = self.drawn[window]
            placed = None
            if drawing is not None:
                placed = pick.place_drawing(self.body, self.image, window, drawing, f"usvg-zoom{zooms}",
                                            pick.focus_box(self.image, region))
            if placed is None:
                self.failed_windows.append(window)
                print(f"  close-up at {tuple(round(v, 2) for v in region.box)} brought no shape that helps",
                      flush=True)
            else:
                zooms += 1
                piece = opening + placed + "\n"
                rated.append((overlay.score(piece), piece))  # each shape was judged already
        if self.can_trace:
            for fx, fy in region.anchors:
                if rated and min(rated)[0] <= clear:
                    break
                traced = self._trace(opening, *pick.canvas_point(self.body, fx, fy))
                # A path that paints only a sliver of the region, such as an
                # outline, or mostly outside it traced something else, not
                # the missing shape.
                if traced is not None and pick.coverage(
                        self.image, self.body, f'<path{traced[1]}', region) >= TRACE_COVERAGE and \
                        pick.share_inside(self.image, self.body, f'<path{traced[1]}',
                                           pick.focus_box(self.image, region))[0] >= pick.SHAPE_INSIDE:
                    model_fill, shape = traced
                    if self.line is not None:
                        # A missing part of a line drawing is a missing line.
                        width = self.line.width * pick.view_box(self.body)[2]
                        rated += self._rated(overlay, [
                            f'{opening}<path fill="none" stroke="{colour}" stroke-width="{width * factor:.1f}" '
                            f'stroke-linecap="round" stroke-linejoin="round"{shape}\n'
                            for colour in dict.fromkeys((self.line.colour, region.colour))
                            for factor in (1.0, 0.6)])
                    else:
                        rated += self._rated(overlay, [f'{opening}<path fill="{fill}"{shape}\n'
                                                       for fill in pick.fill_options(self.body, model_fill, region)])
        if not rated:
            return None
        score, piece = min(rated, key=lambda item: item[0])
        # A shape that fixes only a sliver of the region is not the missing shape.
        needed = self.score - max(MIN_GAIN, REGION_SHARE * region.potential)
        if score > needed:
            return None
        # Confirm the winner with one full render; this also checks the XML.
        svg, score = self._render(self.body + piece)
        if svg is None or score > needed:
            return None
        kind = "zoomed drawing" if "usvg-zoom" in piece else "defined shape" if "<use href" in piece else "traced path"
        if kind != "zoomed drawing" and self.can_trace:
            # Later traces should see this shape. Zoomed drawings run to
            # thousands of tokens and would fill the model's context, so the
            # model is not shown those.
            try:
                self.session.feed_text(piece)
            except _OutOfContext:
                self.can_trace = False
        print(f"  {kind} at {tuple(round(v, 2) for v in region.box)}: "
              f"difference {self.score:.3f} -> {score:.3f}", flush=True)
        self.body += piece
        self.svg, self.score = svg, score
        if self.on_text is not None:
            self.on_text(piece)
        return zooms


def _streamed_at(body, on_text, on_rewind, transform, clip=None):
    """Callbacks that stream a close-up into the preview at its place in the
    image while it is drawn, and a third that takes it back afterwards.

    The streamed text stays `body` plus the close-up being drawn, cut to
    `clip` (left, top, right, bottom in the drawing's units): the area being
    repaired, so the rest of the close-up's canvas does not cover the drawing
    around it. Once it is done the preview returns to the drawing, and a kept
    repair is streamed as usual."""
    if on_text is None or on_rewind is None:
        return None, None, lambda: None
    base = len(body)
    prefix = "" if body.endswith("\n") else "\n"
    if clip is not None:
        x0, y0, x1, y1 = clip
        prefix += (f'  <clipPath id="usvg-close-up"><rect x="{x0:.1f}" y="{y0:.1f}" '
                   f'width="{x1 - x0:.1f}" height="{y1 - y0:.1f}"/></clipPath>'
                   '<g clip-path="url(#usvg-close-up)">')
    prefix += f'<g transform="{transform}">' if clip is not None else f'  <g transform="{transform}">'
    state = {"text": "", "shown": 0}

    def visible():
        text = state["text"]
        head = text.find(">")
        if head < 0:
            return ""
        inner = text[head + 1:]
        end = inner.find("</svg")
        return prefix + (inner if end < 0 else inner[:end])

    def show(fragment):
        state["text"] += fragment
        now = visible()
        if len(now) > state["shown"]:
            on_text(now[state["shown"]:])
            state["shown"] = len(now)

    def take_back(length):
        state["text"] = state["text"][:length]
        now = len(visible())
        if now < state["shown"]:
            on_rewind(base + now)
            state["shown"] = now

    def end():
        if state["shown"]:
            on_rewind(base)
            state["shown"] = 0

    return show, take_back, end


def _patch_units(body, spans):
    """spans without those inside a patch's group: a patch drawn on its own
    is taken out whole or not at all. A tiled drawing has thousands of
    strokes, and trying each one alone would take hours."""
    groups = [(start, end) for start, end in spans if body[start:end].lstrip().startswith('<g id="usvg-patch')]
    if not groups:
        return spans
    return [(start, end) for start, end in spans
            if not any(a <= start and end <= b and (start, end) != (a, b) for a, b in groups)]


def _overlap(a, b):
    """Intersection over union of two (left, top, right, bottom) boxes."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.0


def _key(region):
    fx, fy = region.anchors[0]
    return round(fx, 2), round(fy, 2)


def _path_end(text):
    """True when a traced path closed itself, False when the model left the path."""
    if "/>" in text:
        return True
    if ">" in text or "</" in text:
        return False
    return None


def probe(runner):
    from PIL import Image, ImageDraw
    from convert import extract_svg

    image = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(image).ellipse((48, 48, 208, 208), fill="red")
    preview = []

    def rewind(length):
        text = "".join(preview)[:length]
        preview[:] = [text]

    output = runner.generate(image, preview.append, rewind, max_tokens=512)
    svg = extract_svg(output)
    if "".join(preview) != output:
        raise RuntimeError("ComfyUI live preview did not match the generated SVG.")
    print(f"ComfyUI image probe passed ({len(svg)} SVG bytes).", flush=True)


if __name__ == "__main__":
    probe(ComfyRunner(Path(sys.argv[1]), int(sys.argv[2])))
