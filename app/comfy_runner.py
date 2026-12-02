"""Run the upstream Unlimited-SVG ComfyUI model inside the local converter."""
import os
import re
import subprocess
import sys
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
EOS_TOKEN = 1
# Repair limits: shapes kept, regions tried, seconds, and the tokens a traced
# fill value or path may take.
REPAIR_LIMIT = 16
REPAIR_ATTEMPTS = 24
REPAIR_SECONDS = 60
FILL_TOKENS = 24
TRACE_TOKENS = 800
# A zoomed drawing may take this many tokens, and starts only while this many
# seconds of the repair budget remain.
ZOOM_TOKENS = 8000
ZOOM_SECONDS = 10
# Least share of the rendered difference a region must account for to zoom.
ZOOM_POTENTIAL = 0.008
# A repair must lower the rendered difference by this much to be kept; at
# CLEAR_GAIN the remaining corners of the region are not traced.
MIN_GAIN = 0.0015
CLEAR_GAIN = 0.003
# A repair must also fix this share of what its region gets wrong.
REGION_SHARE = 0.25
# Share of a <defs> shape that must lie inside the wrong region to try it there.
SHAPE_OVERLAP = 0.3
# Least share of its region a traced path must paint.
TRACE_COVERAGE = 0.3
# Repetition checks: tokens compared for an exact loop, how often to check,
# and the text window and longest period for a shape repeated with new numbers.
LOOP_WINDOW = 600
LOOP_CHECK_EVERY = 100
SHAPE_WINDOW = 1200
SHAPE_PERIOD = 300
NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
# Repetition escapes per drawing, the sampling temperature after one (Baidu
# recommends 0.5-0.8 for photos), and how many finished elements to remember
# as rewind points.
LOOP_ESCAPES = 3
ESCAPE_TEMPERATURE = 0.6
BOUNDARY_HISTORY = 256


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
    subprocess.run([*install, "--torch-backend", wheel, *torch_pins, RESVG, "-r", str(core / "requirements.txt")], check=True)
    download("nynxz/Unlimited-SVG", WEIGHTS, directory, CHECKPOINT)
    subprocess.run([str(python), __file__, str(directory), str(sm)], check=True)
    write_marker(env / "gpu-sm", str(sm))
    write_marker(env / "ready", "comfy")
    return kind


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

    def generate(self, image, on_text=None, on_rewind=None, max_tokens=30000, repair=True):
        """Draw the image greedily, then repair what the drawing still misses.

        on_text receives each new piece of SVG text. on_rewind(length) means
        the text after `length` characters was taken back."""
        import comfy.model_management
        import comfy.ops
        import numpy as np
        import torch
        from unlimited_svg.model import DEFAULT_PROMPT

        started = monotonic()
        clip = self.clip
        pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
        tokens = clip.tokenize(DEFAULT_PROMPT, image=pixels, image_size=2048)
        items = [item for item, _ in next(iter(tokens.values()))[0]]
        model = clip.cond_stage_model
        device = clip.patcher.load_device
        with torch.inference_mode():
            model.reset_clip_options()
            clip.load_model(tokens)
            model.set_clip_options({"layer": None, "execution_device": device})
            with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
                session = _Session(model, clip.tokenizer.tok, items, device)
                body, streamed, stop = self._draw(session, on_text, on_rewind, max_tokens)
                session.temperature = 0.0
                drawn = monotonic()
                print(f"ComfyUI drew {len(session.tokens)} tokens in {drawn - started:.2f}s{stop}.", flush=True)
                if body is None:
                    return streamed
                if on_rewind is not None and len(streamed) > len(body):
                    on_rewind(len(body))
                if repair and _can_render():
                    body = _Repair(session, image, body, on_text, self._zoom).run()
        text = body + ("" if body.endswith("\n") else "\n") + "</svg>"
        if on_text is not None:
            on_text(text[len(body):])
        if repair:
            print(f"Finished in {monotonic() - started:.2f}s.", flush=True)
        return text

    def _zoom(self, crop):
        """Draw a crop of the source on its own canvas, without repairs; the SVG text or None."""
        from convert import ConversionError, extract_svg
        try:
            return extract_svg(self.generate(crop, max_tokens=ZOOM_TOKENS, repair=False)).decode("utf-8")
        except ConversionError:
            return None

    def _draw(self, session, on_text, on_rewind, max_tokens):
        """Greedy decoding up to the model's closing </svg>.

        Returns the text up to the last finished top-level element (the session
        is rewound to that point), everything streamed so far, and a note on
        how drawing ended.

        When the drawing starts repeating itself, which greedy decoding does on
        photos and pixel art, it is rewound to the last finished element before
        the repetition and continues with sampling at Baidu's recommended photo
        temperature. Clean artwork never repeats, so it stays fully greedy."""
        from collections import deque
        from tokenizers.decoders import DecodeStream

        decoder = DecodeStream(skip_special_tokens=True)
        depth = _Depth()
        streamed = ""
        # Points just after finished top-level elements: (position mark, text length).
        boundaries = deque(maxlen=BOUNDARY_HISTORY)
        escapes = 0
        quiet_until = 0
        stop = ""
        while True:
            if len(session.tokens) >= max_tokens:
                stop = " (stopped: token limit)"
                break
            token = session.step()
            if token is None:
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
                    boundaries.append((session.light_mark(), len(streamed)))
            count = len(session.tokens)
            if count % LOOP_CHECK_EVERY or count < quiet_until:
                continue
            if not (repeating(session.tokens) or repeating_shape(streamed[-SHAPE_WINDOW * 3:])):
                continue
            # Go back to before the repeated stretch, not into it.
            limit_tokens, limit_text = count - LOOP_WINDOW, len(streamed) - SHAPE_WINDOW
            target = next((b for b in reversed(boundaries)
                           if b[0][1] <= limit_tokens and b[1] <= limit_text), None)
            if target is None or escapes >= LOOP_ESCAPES:
                stop = " (stopped: repeating itself)"
                break
            escapes += 1
            mark, length = target
            session.rewind(mark)
            streamed = streamed[:length]
            if on_rewind is not None:
                on_rewind(length)
            while boundaries and boundaries[-1][1] > length:
                boundaries.pop()
            decoder = DecodeStream(skip_special_tokens=True)
            depth = _Depth(depth=1)
            session.temperature = ESCAPE_TEMPERATURE
            quiet_until = len(session.tokens) + LOOP_WINDOW
            print(f"Repeating itself after {count} tokens; rewound {count - len(session.tokens)} tokens "
                  f"and continued with sampling (escape {escapes}).", flush=True)
        if escapes and not stop:
            stop = f" ({escapes} repetition escape{'s' if escapes > 1 else ''})"
        if not boundaries:
            return None, streamed, stop
        mark, length = boundaries[-1]
        session.rewind(mark)
        return streamed[:length], streamed, stop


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
    look at it, and take it back, so this keeps the cache and position itself."""

    def __init__(self, model, tok, items, device):
        self.model, self.tok, self.device = model, tok, device
        self.dtype = model.compute_dtype
        self.limit = model.net.config.max_position_embeddings - 1
        self.state = model.net.model.init_state(self.limit + 1, device=device, dtype=self.dtype)
        self.tokens = []
        self.temperature = 0.0
        self.generator = None
        self.logits = self._forward(model._build_embeds(items, device, self.dtype))

    def _forward(self, embeds):
        hidden = self.model.net.model.forward_embeds(embeds, self.state)[:, -1]
        return self.model.net.lm_head(hidden).float()[0]

    def _embed(self, ids):
        import torch
        return self.model.net.model.embed_tokens(
            torch.tensor([ids], dtype=torch.long, device=self.device), out_dtype=self.dtype)



    def room(self, count):
        return self.state["pos"] + count <= self.limit

    def mark(self):
        return self.state["pos"], len(self.tokens), self.logits

    def light_mark(self):
        """A mark without the logits: cheap to keep many, re-derived on rewind."""
        return self.state["pos"], len(self.tokens), None

    def rewind(self, mark):
        position, count, logits = mark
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
        self.logits = logits

    def feed(self, ids):
        if not ids:
            return
        if not self.room(len(ids)):
            raise _OutOfContext
        self.logits = self._forward(self._embed(ids))
        self.tokens.extend(ids)

    def feed_text(self, text):
        self.feed(self.tok.encode(text, add_special_tokens=False).ids)

    def step(self):
        """Append the next token; None at end of text or of the context.

        Greedy unless `temperature` was raised to escape a repetition; the
        fixed seed keeps such drawings reproducible."""
        import torch
        if self.temperature > 0:
            if self.generator is None:
                self.generator = torch.Generator(device=self.device).manual_seed(0)
            probs = torch.softmax(self.logits / self.temperature, dim=-1)
            token = int(torch.multinomial(probs, 1, generator=self.generator))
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


class _OutOfContext(Exception):
    pass


class _Depth:
    """Track SVG element nesting over streamed text.

    feed() returns True when the text so far ends just after a finished
    element directly inside <svg> (plus whitespace): a clean point to stop,
    rewind to or add a shape at."""

    def __init__(self, depth=0):
        self.depth = depth
        self.state = "text"
        self.closing = False
        self.quote = None
        self.previous = ""
        self.clean = False

    def feed(self, chunk):
        for char in chunk:
            if self.state == "text":
                if char == "<":
                    self.state, self.clean = "open", False
                elif not char.isspace():
                    self.clean = False
            elif self.state == "open":
                if char == "/":
                    self.state, self.closing = "tag", True
                elif char in "!?":
                    self.state = "declaration"
                else:
                    self.state, self.closing = "tag", False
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
                    self.depth -= 1
                elif self.previous != "/":
                    self.depth += 1
                self.state = "text"
                self.clean = self.depth == 1
            self.previous = char
        return self.clean

    @property
    def closing_root(self):
        """True once the text has started (or finished) the root's closing tag."""
        return (self.state == "tag" and self.closing and self.depth == 1) or (
            self.depth == 0 and self.previous == ">" and self.closing)


class _Repair:
    """Add the shapes a finished drawing still misses, inside the same generation.

    The drawing is rendered and compared with the image. For the largest wrong
    region three kinds of shape are tried: the drawing's own <defs> shapes that
    cover the region, with each fill the drawing uses; a fresh drawing of the
    surrounding crop, which the model draws far better because the crop fills
    its whole canvas; and new paths the model traces from the region's
    corners. The closest option is fed back to the model so later repairs see
    it, and an option that does not improve the drawing is dropped."""

    def __init__(self, session, image, body, on_text, zoom=None):
        self.session, self.image, self.body, self.on_text = session, image, body, on_text
        self.zoom = zoom
        self.svg = None
        self.score = None

    def _render(self, text):
        import pick
        from convert import ConversionError, extract_svg
        try:
            svg = extract_svg(text + ("" if text.endswith("\n") else "\n") + "</svg>")
        except ConversionError:
            return None, pick.FAILED
        return svg, pick.score(self.image, svg)

    @staticmethod
    def _rated(overlay, pieces):
        """(score, piece) for each piece."""
        return [(overlay.score(piece), piece) for piece in pieces]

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
        tried, kept, zooms = set(), 0, 0
        for _ in range(REPAIR_ATTEMPTS):
            if kept >= REPAIR_LIMIT or monotonic() - started > REPAIR_SECONDS or self.svg is None:
                break
            regions = [region for region in pick.problem_regions(self.image, self.svg)
                       if _key(region) not in tried]
            if not regions:
                break
            region = regions[0]
            tried.add(_key(region))
            opening = ("" if self.body.endswith("\n") else "\n") + "  "
            clear = self.score - max(CLEAR_GAIN, REGION_SHARE * region.potential)
            overlay = pick.Overlay(self.image, self.body)
            # The drawing's own <defs> shapes need no model call. A zoomed
            # drawing usually beats them, so it always competes when the crop
            # is large enough; traces run only while nothing clearly helps.
            rated = self._rated(overlay, [f'{opening}<use href="#{shape_id}" fill="{fill}"/>\n'
                                          for shape_id in pick.defined_shapes(self.body)
                                          if pick.shape_overlap(self.image, self.body, shape_id, region) >= SHAPE_OVERLAP
                                          for fill in pick.fill_options(self.body, None, region)])
            window = None
            # Zoom only where a lot is missing: drawing a crop costs seconds,
            # and it pays off where whole shapes are missing.
            if (self.zoom is not None and region.potential >= ZOOM_POTENTIAL
                    and monotonic() - started < REPAIR_SECONDS - ZOOM_SECONDS):
                window = pick.zoom_window(self.image, region)
            if window is not None:
                drawing = self.zoom(self.image.crop(window))
                placed = None
                if drawing is not None:
                    placed = pick.place_drawing(self.body, self.image, window, drawing, f"usvg-zoom{zooms}",
                                                pick.focus_box(self.image, region))
                if placed is not None:
                    zooms += 1
                    piece = opening + placed + "\n"
                    rated.append((overlay.score(piece), piece))
            for fx, fy in region.anchors:
                if rated and min(rated)[0] <= clear:
                    break
                traced = self._trace(opening, *pick.canvas_point(self.body, fx, fy))
                # A path that paints only a sliver of the region traced something
                # else, such as an outline, not the missing shape.
                if traced is not None and pick.coverage(
                        self.image, self.body, f'<path{traced[1]}', region) >= TRACE_COVERAGE:
                    model_fill, shape = traced
                    rated += self._rated(overlay, [f'{opening}<path fill="{fill}"{shape}\n'
                                                   for fill in pick.fill_options(self.body, model_fill, region)])
            best = min(rated, key=lambda item: item[0]) if rated else None
            # A shape that fixes only a sliver of the region is not the missing shape.
            needed = self.score - max(MIN_GAIN, REGION_SHARE * region.potential)
            if best is None or best[0] > needed:
                continue
            piece = best[1]
            # Confirm the winner with one full render; this also checks the XML.
            svg, score = self._render(self.body + piece)
            if svg is None or score > needed:
                continue
            try:
                self.session.feed_text(piece)
            except _OutOfContext:
                break
            kind = "zoomed drawing" if "usvg-zoom" in piece else "defined shape" if "<use href" in piece else "traced path"
            print(f"  {kind} at {tuple(round(v, 2) for v in region.box)}: "
                  f"difference {self.score:.3f} -> {score:.3f}", flush=True)
            self.body += piece
            self.svg, self.score = svg, score
            kept += 1
            if self.on_text is not None:
                self.on_text(piece)
        if first is not None:
            print(f"Repaired {kept} region(s) in {monotonic() - started:.1f}s: "
                  f"difference {first:.3f} -> {self.score:.3f}.", flush=True)
        return self.body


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
