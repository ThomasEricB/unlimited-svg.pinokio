"""Local image preparation and image-to-SVG inference."""
import re
import sys
from functools import partial
from io import BytesIO
from time import monotonic
from xml.etree import ElementTree

from PIL import Image, ImageOps, UnidentifiedImageError
from setup_backend import MODELS, backend

PREVIEW_INTERVAL = 0.12


class ConversionError(Exception):
    pass


class _SVGPreview:
    """Observe the greedy decoder's existing token history without changing its scores."""

    def __init__(self, tokenizer, on_text, prompt_length):
        self.tokenizer = tokenizer
        self.on_text = on_text
        self.position = prompt_length
        self.next_update = 0.0
        self.pending = []
        self.printed = 0

    def __call__(self, input_ids, scores):
        now = monotonic()
        if now >= self.next_update and input_ids.shape[1] > self.position:
            self.flush(input_ids)
            self.next_update = now + PREVIEW_INTERVAL
        return scores

    def flush(self, input_ids, final=False):
        tokens = self.pending.copy()
        if input_ids.shape[1] > self.position:
            new_ids = input_ids[0, self.position:].tolist()
            self.position = input_ids.shape[1]
            tokens.extend(i for i in new_ids if i != self.tokenizer.eos_token_id)
        if not tokens:
            return
        text = self.tokenizer.decode(tokens)
        delta = text[self.printed:]
        if not final and text.endswith("\ufffd"):
            # ByteLevel may replace an incomplete UTF-8 suffix with one U+FFFD.
            # At most three bytes can still belong to the unfinished character.
            delta = delta[:-1]
            self.pending = tokens[-3:]
            self.printed = len(self.tokenizer.decode(self.pending)) - 1
        else:
            self.pending.clear()
            self.printed = 0
        if delta:
            self.on_text(delta)


def _generate_with_preview(generate, tokenizer, on_text, inputs, **kwargs):
    preview = _SVGPreview(tokenizer, on_text, inputs.shape[1])
    kwargs["logits_processor"] = [*(kwargs.get("logits_processor") or []), preview]
    ids = generate(inputs, **kwargs)
    preview.flush(ids, final=True)
    return ids


def _eight_bit_gray(image):
    """Scale 16-bit grayscale to 8 bits; Pillow's RGB conversion clips it to white.

    From baidu/Unlimited-SVG PR #9. A PNG transparency key is applied at the
    original sample depth and becomes white, where transparency is composited."""
    if image.mode not in ("I;16", "I;16L", "I;16B", "I;16N"):
        return image
    samples = image.convert("I")
    key = samples.info.pop("transparency", None)
    levels = [(value + 128) // 257 for value in range(65536)]
    if key is not None:
        levels[key] = 255
    return samples.point(levels, mode="L")


def read_image(data):
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as source:
            if source.width * source.height > 24_000_000:
                raise ValueError("Use an image with at most 24 megapixels.")
            rgba = _eight_bit_gray(ImageOps.exif_transpose(source)).convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            transparent = rgba.getchannel("A")
            if transparent.getextrema()[0] < 255:
                # The model sees white there; the drawing is cut to the alpha at the end.
                rgb.info["alpha"] = transparent
            return rgb
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a readable PNG, JPEG, or WebP image up to 24 megapixels.") from exc


# Control markers the model sometimes leaks into its text (from
# tengyunzhihuo's svg_utils in baidu/Unlimited-SVG PR #14). Only these
# are removed; any other <|...|> is left for the parser to reject.
_LEAKED_TOKEN = re.compile(r"<\|(?:det|ref|/ref|end▁of▁sentence)\|>")
# XML repair, ported from svg_utils.py in NidAll/ComfyUI-Unlimited-SVG (MIT).
_TAG_TOKEN = re.compile(r"<(/?)([a-zA-Z][\w:-]*)([^>]*?)(/?)>")
_ATTRIBUTE = re.compile(r"""([^\s=/<>"']+)\s*=\s*("[^"]*"|'[^']*')""")
_ID_ATTRIBUTE = re.compile(r"""(?<![\w:-])id\s*=\s*["']([^"']+)["']""")
_REFERENCE = re.compile(r"""(?:url\(\s*["']?#|\bhref\s*=\s*["']#)([^)"'\s]+)""")
_BARE_AMP = re.compile(r"&(?!(?:#[0-9]+|#x[0-9a-fA-F]+|[A-Za-z][\w.-]*);)")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _dedup_attributes(text):
    """Keep the first of any attribute written twice on one tag, a hard XML error."""
    def fix(match):
        if match.group(1):
            return match.group(0)
        attributes, seen, drop = match.group(3), set(), []
        for attribute in _ATTRIBUTE.finditer(attributes):
            if attribute.group(1) in seen:
                drop.append(attribute.span())
            else:
                seen.add(attribute.group(1))
        for start, end in reversed(drop):
            attributes = attributes[:start].rstrip() + attributes[end:]
        return f"<{match.group(2)}{attributes}{match.group(4)}>" if drop else match.group(0)

    return _TAG_TOKEN.sub(fix, text)


def _balance_tags(text):
    """Drop stray closing tags and close every element still open, in order."""
    stack, parts, cursor = [], [], 0
    for match in _TAG_TOKEN.finditer(text):
        parts.append(text[cursor:match.start()])
        cursor = match.end()
        closing_tag, tag, self_closing = match.group(1), match.group(2), match.group(4)
        if closing_tag:
            if tag in stack:
                while stack and stack[-1] != tag:
                    parts.append(f"</{stack.pop()}>")
                stack.pop()
                parts.append(match.group(0))
        else:
            parts.append(match.group(0))
            if not self_closing:
                stack.append(tag)
    parts.append(text[cursor:])
    parts.extend(f"</{tag}>" for tag in reversed(stack))
    return "".join(parts)


def _error_offset(text, error):
    line, column = getattr(error, "position", (0, 0))
    if line <= 0:
        return -1
    position = 0
    for _ in range(line - 1):
        position = text.find("\n", position) + 1
        if position == 0:
            return -1
    return position + column


def _repair_xml(svg):
    """Fix local XML errors (duplicate attributes, bare `&`, control
    characters), then remove each tag the parser still rejects on its own,
    keeping everything after it; None if the drawing cannot be parsed."""
    repaired = _balance_tags(_dedup_attributes(_BARE_AMP.sub("&amp;", _CONTROL_CHARS.sub("", svg))))
    # As many tags as it takes: a long drawing can have hundreds of slips.
    # Each drop shortens the text, so this always ends.
    while True:
        try:
            ElementTree.fromstring(repaired)
            return repaired
        except ElementTree.ParseError as error:
            offset = _error_offset(repaired, error)
            start = repaired.rfind("<", 0, offset + 1) if offset >= 0 else -1
            end = repaired.find(">", start) if start > 0 else -1
            if end == -1:
                return None
            shorter = _balance_tags(repaired[:start] + repaired[end + 1:])
            if len(shorter) >= len(repaired):
                return None
            repaired = shorter


_NOT_DRAWN = {"defs", "clipPath", "mask", "pattern", "marker", "symbol", "linearGradient", "radialGradient",
              "filter", "style", "title", "desc", "metadata"}
_DRAWN = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "use", "image"}


def _draws_something(svg):
    """Whether a repaired SVG still draws anything: a closing tag the model
    left out can pull the whole drawing into <defs>, which renders blank
    (the check follows kiyohken2000/unlimited-svg-poc)."""
    def walk(node):
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag in _NOT_DRAWN:
                continue
            if tag in _DRAWN or walk(child):
                return True
        return False

    return walk(ElementTree.fromstring(svg))


def _fix_references(svg):
    """Point `url(#x)` and `href="#x"` at an existing id when exactly one id
    shares the prefix, such as #skinGrad for #skinGradient: a renderer paints
    a shape whose paint is missing with nothing at all. Ambiguous references
    are left alone so a shape never gets an unrelated paint."""
    ids = set(_ID_ATTRIBUTE.findall(svg))
    if not ids:
        return svg

    def fix(match):
        reference = match.group(1)
        if reference in ids or len(reference) < 3:
            return match.group(0)
        found = [i for i in ids if i.startswith(reference) or reference.startswith(i)]
        if len(found) != 1:
            return match.group(0)
        return match.group(0)[:match.start(1) - match.start()] + found[0]

    return _REFERENCE.sub(fix, svg)


def extract_svg(text):
    match = re.search(r"<svg\b.*</svg\s*>", _LEAKED_TOKEN.sub("", text), re.DOTALL)
    if not match:
        raise ConversionError("The model returned an incomplete drawing. Try a simpler image.")
    svg = match.group()
    if "<!" in svg and re.search(r"<!\s*(DOCTYPE|ENTITY)", svg, re.I):
        raise ConversionError("The drawing contained an unsupported XML declaration.")
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        svg = _repair_xml(svg)
        if svg is None or not _draws_something(svg):
            raise ConversionError("The model returned invalid SVG. Try a simpler image.") from exc
    svg = _fix_references(svg)
    root = ElementTree.fromstring(svg)
    if root.tag == "svg":
        root.set("xmlns", "http://www.w3.org/2000/svg")
        svg = ElementTree.tostring(root, encoding="unicode")
    elif root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ConversionError("The model returned an unrecognized SVG namespace.")
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag in {"script", "foreignobject", "iframe", "animate", "set", "animatetransform", "animatemotion"}:
            raise ConversionError("The drawing contains unsupported interactive content.")
        for key, value in elem.attrib.items():
            attr = key.rsplit("}", 1)[-1].lower()
            if attr.startswith("on") or (attr in {"href", "src"} and not value.strip().startswith("#")):
                raise ConversionError("The drawing contains an unsupported link or event.")
    return _unique_ids(svg).encode("utf-8")


_ID = re.compile(r'(?<=\s)id="([^"]*)"')


def _unique_ids(svg):
    """Rename repeated ids after their first use.

    The model sometimes gives a gradient and a later group the same id.
    Browsers resolve url(#id) to the first element but resvg does not, so the
    fill vanished in some renderers (baidu/Unlimited-SVG issue #8). Renaming
    the later ones keeps what browsers show and makes every renderer agree."""
    taken = set(_ID.findall(svg))
    seen = set()

    def rename(match):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            return match.group()
        number = 2
        while f"{name}-{number}" in taken:
            number += 1
        taken.add(f"{name}-{number}")
        return f'id="{name}-{number}"'

    return _ID.sub(rename, svg)


class Converter:
    def __init__(self):
        self.kind = backend()
        self.directory = MODELS / self.kind
        self.model = None
        self.processor = None

    @property
    def variant(self):
        """The MLX weights' precision, bf16 or 8bit; None on other backends."""
        if self.kind != "mlx":
            return None
        from setup_backend import mlx_weights
        return mlx_weights(self.directory)[1]

    @property
    def max_candidates(self):
        """How many drawings a conversion may choose from on this backend."""
        if self.kind == "comfy":
            from comfy_runner import MAX_CANDIDATES
            return MAX_CANDIDATES
        return 1

    def generate(self, image, on_text=None, on_rewind=None, on_status=None, finish=None, candidates=1,
                 clean=False):
        """Return the SVG bytes. on_rewind(length) takes back streamed text after length
        characters; on_status gets repair progress, and setting `finish` ends the repair early.
        With `candidates` above 1 (ComfyUI only), the closest of that many drawings is kept.

        Clip paths are applied to the shapes' geometry where possible, so
        viewers without clip-path support (Qt's, in KDE) show the same
        drawing as browsers."""
        import flatten
        import page
        shown = on_status
        transparent = image.info.get("alpha") if isinstance(image, Image.Image) else None

        def on_status(message):
            # Every step the app reports is also in the terminal.
            print(f"[status] {message}", flush=True)
            if shown is not None:
                shown(message)

        if clean and isinstance(image, Image.Image):
            cleaned = page.clean(image)
            if cleaned is not None:
                # A drawing on paper: the model draws the ink, not the paper's
                # tint, grain and shadows, and the repair compares with the ink.
                on_status("Cleaned the paper's shadows and grain from the page.")
                image = cleaned
            else:
                on_status("Not a drawing on paper; converting the image as it is.")
        svg = self._drawing(image, on_text, on_rewind, on_status, finish, candidates)
        if transparent is not None:
            import cutout
            on_status("Cutting the drawing to your image's transparent parts.")
            svg = cutout.cut(svg, transparent)
        return flatten.flatten(svg)

    def _drawing(self, image, on_text, on_rewind, on_status, finish, candidates=1):
        if self.kind == "comfy":
            if self.model is None:
                from comfy_runner import ComfyRunner
                self.model = ComfyRunner(self.directory)
            import pick
            svg = extract_svg(self.model.generate(image, on_text, on_rewind, on_status=on_status, finish=finish,
                                                  candidates=candidates))
            return pick.crop_to_aspect(svg, *image.size)

        if self.kind == "gguf":
            if self.model is None:
                from gguf_runner import GGUFRunner
                self.model = GGUFRunner(self.directory)
            return extract_svg(self.model.generate(image, on_text))

        if self.kind == "mlx":
            if self.model is None:
                from mlx_runner import MLXRunner
                from setup_backend import mlx_weights
                load_started = monotonic()
                folder, precision = mlx_weights(self.directory)
                self.model = MLXRunner(folder)
                print(f"Loaded the {precision} MLX weights in {monotonic() - load_started:.1f}s.", flush=True)
            started = monotonic()
            raw = self.model.generate(image, on_text)
            print(f"MLX drew the SVG in {monotonic() - started:.1f}s.", flush=True)
            return extract_svg(raw)

        if self.model is None:
            sys.path.insert(0, str(self.directory))
            from torch.cuda import get_device_name
            from transformers import AutoTokenizer
            from experiment import chunk_vision_attention
            load_started = monotonic()
            print(f"Loading {self.kind.upper()} on {get_device_name()}.", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(self.directory, trust_remote_code=True)
            if self.kind == "fp16":
                from fp16 import load_fp16
                model = load_fp16(self.directory)
            else:
                from experiment import load_model
                model, _ = load_model("fp8", self.directory / "model.safetensors")
            chunk_vision_attention(model, 512)
            self.model, self.processor = model, tokenizer
            print(f"Model loaded in {monotonic() - load_started:.1f}s.", flush=True)

        from experiment import infer_svg_text
        original_generate = self.model.generate
        try:
            if on_text is not None:
                self.model.generate = partial(_generate_with_preview, original_generate, self.processor, on_text)
            raw, tokens, seconds = infer_svg_text(self.model, self.processor, image, 32768)  # the context: no limit of its own
            mode = "live preview" if on_text is not None else "final SVG only"
            print(f"{self.kind.upper()} ({mode}) generated {tokens:,} tokens in {seconds:.1f}s "
                  f"including image encoding.", flush=True)
        finally:
            self.model.generate = original_generate
        return extract_svg(raw)
