"""Local image preparation and image-to-SVG inference."""
import re
import sys
from contextlib import closing
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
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
            return rgb
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a readable PNG, JPEG, or WebP image up to 24 megapixels.") from exc


def extract_svg(text):
    match = re.search(r"<svg\b.*</svg\s*>", text, re.DOTALL)
    if not match:
        raise ConversionError("The model returned an incomplete drawing. Try a simpler image.")
    svg = match.group()
    if "<!" in svg and re.search(r"<!\s*(DOCTYPE|ENTITY)", svg, re.I):
        raise ConversionError("The drawing contained an unsupported XML declaration.")
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        raise ConversionError("The model returned invalid SVG. Try a simpler image.") from exc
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

    def generate(self, image, on_text=None, on_rewind=None, on_status=None, finish=None):
        """Return the SVG bytes. on_rewind(length) takes back streamed text after length
        characters; on_status gets repair progress, and setting `finish` ends the repair early."""
        if self.kind == "comfy":
            if self.model is None:
                from comfy_runner import ComfyRunner
                self.model = ComfyRunner(self.directory)
            import pick
            svg = extract_svg(self.model.generate(image, on_text, on_rewind, on_status=on_status, finish=finish))
            return pick.crop_to_aspect(svg, *image.size)

        if self.kind == "gguf":
            if self.model is None:
                from gguf_runner import GGUFRunner
                self.model = GGUFRunner(self.directory)
            return extract_svg(self.model.generate(image, on_text))

        if self.model is None:
            sys.path.insert(0, str(self.directory))
            if self.kind == "mlx":
                from mlx_vlm import load
                import sam_chunked_attention
                sam_chunked_attention.apply()
                self.model, self.processor = load(str(self.directory))
            else:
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

        if self.kind in ("fp8", "fp16"):
            from experiment import infer_svg_text
            original_generate = self.model.generate
            try:
                if on_text is not None:
                    self.model.generate = partial(_generate_with_preview, original_generate, self.processor, on_text)
                raw, tokens, seconds = infer_svg_text(self.model, self.processor, image, 30000)
                mode = "live preview" if on_text is not None else "final SVG only"
                print(f"{self.kind.upper()} ({mode}) generated {tokens:,} tokens in {seconds:.1f}s "
                      f"including image encoding.", flush=True)
            finally:
                self.model.generate = original_generate
        else:
            from mlx_vlm import stream_generate
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "input.png"
                ImageOps.pad(image, (2048, 2048), method=Image.Resampling.BICUBIC,
                             color=(127, 127, 127)).save(path)
                chunks = stream_generate(
                    self.model, self.processor, "<image> SVG:", image=[str(path)],
                    image_size=2048, base_size=2048, cropping=False, inference_mode=False,
                    max_tokens=30000, temperature=0.0,
                )
                parts = []
                with closing(chunks):
                    for chunk in chunks:
                        if chunk.text:
                            parts.append(chunk.text)
                            if on_text is not None:
                                on_text(chunk.text)
                raw = "".join(parts)
        return extract_svg(raw)
