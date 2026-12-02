"""Compare a drawing with the source image, find what it still gets wrong,
and fit the canvas to the source.

On busy artwork the model often stops before drawing everything: letters are
defined in <defs> and outlined but never filled. The repair step in
comfy_runner uses these helpers to find such regions and to judge whether a
shape the model adds there brings the drawing closer to the image.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageFilter

SIDE = 256
REGION_SIDE = 384
FAILED = 1.0
# Per-pixel mean RGB difference that counts as wrong, and the smallest wrong
# region worth repairing as a share of the image area.
REGION_THRESHOLD = 0.2
REGION_MIN_AREA = 0.002
# Colours the source is reduced to when grouping wrong pixels into regions.
REGION_COLOURS = 12
# Zoom repair: margin around a region as a share of its size, the smallest
# window as a share of the image, and the fewest source pixels worth zooming.
ZOOM_MARGIN = 0.35
ZOOM_LEAST = 0.3
ZOOM_MIN_PIXELS = 160
# Largest wrong object, as a share of the image area, a zoom window grows to cover.
ZOOM_EXTENT = 0.3
# Margin around that object, as a share of the image, a zoomed drawing may change.
FOCUS_MARGIN = 0.03
# A shape from a zoomed drawing is kept only if it lies this much inside its
# focus and lowers the rendered difference by at least this much.
SHAPE_INSIDE = 0.8
SHAPE_GAIN = 0.0002
_BLUR = ImageFilter.GaussianBlur(1.5)
_SHAPES = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "g"}


def _image_box(width, height, side):
    """Where ImageOps.pad places the image on the model's square canvas."""
    scale = side / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return (side - w) // 2, (side - h) // 2, w, h


def render(svg, side=SIDE, background="#ffffff"):
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_string=svg.decode("utf-8"), width=side, height=side,
                                background=background, skip_system_fonts=True)
    with Image.open(BytesIO(bytes(png))) as raster:
        return raster.convert("RGB" if background else "RGBA")


def score(image, svg):
    """Mean absolute RGB error (0 = identical, 1 = opposite) over the image area.

    A light blur forgives sub-pixel offsets and anti-aliasing, so missing
    shapes and wrong colours dominate the score."""
    x, y, w, h = _image_box(*image.size, SIDE)
    try:
        drawn = render(svg).crop((x, y, x + w, y + h))
    except Exception:
        return FAILED
    wanted = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    a = np.asarray(drawn.filter(_BLUR), dtype=np.float32)
    b = np.asarray(wanted.filter(_BLUR), dtype=np.float32)
    return float(np.abs(a - b).mean() / 255.0)


def _number(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def crop_to_aspect(svg, width, height):
    """Trim the square canvas's letterbox margins to the source aspect ratio.

    Only the root viewBox, width and height change; drawn paths stay as they
    are. SVGs without a square viewBox are returned unchanged. Adapted from
    crop_svg_viewbox in Nynxz/ComfyUI-UnlimitedSVG (Apache-2.0)."""
    if width == height:
        return svg
    ElementTree.register_namespace("", "http://www.w3.org/2000/svg")
    root = ElementTree.fromstring(svg)
    parts = re.split(r"[\s,]+", root.get("viewBox", "").strip())
    try:
        vx, vy, vw, vh = (float(p) for p in parts)
    except ValueError:
        return svg
    if vw <= 0 or abs(vw - vh) > 1e-3:
        return svg
    if width > height:
        nw, nh = vw, vh * height / width
    else:
        nw, nh = vw * width / height, vh
    nx, ny = vx + (vw - nw) / 2, vy + (vh - nh) / 2
    root.set("viewBox", " ".join(_number(v) for v in (nx, ny, nw, nh)))
    for name, value in (("width", nw), ("height", nh)):
        if root.get(name) is not None:
            root.set(name, _number(value))
    return ElementTree.tostring(root, encoding="unicode").encode("utf-8")


@dataclass
class Region:
    """A connected area where the drawing differs clearly from the image.

    potential is how much score() would drop if the area were drawn exactly;
    box is its bounding box as fractions of the source image (left, top,
    right, bottom), and extent the box of the whole connected wrong area it
    belongs to, whatever its colours: a letter's orange and yellow parts are
    one object to redraw."""
    weight: float
    potential: float
    anchors: list
    colour: str
    box: tuple
    mask: np.ndarray = field(repr=False)
    extent: tuple = None


def _arrays(image, svg, side):
    x, y, w, h = _image_box(*image.size, side)
    drawn = render(svg, side).crop((x, y, x + w, y + h))
    wanted = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    a = np.asarray(drawn.filter(_BLUR), dtype=np.float32) / 255.0
    b = np.asarray(wanted.filter(_BLUR), dtype=np.float32) / 255.0
    return a, b, (x, y)


def problem_regions(image, svg, side=REGION_SIDE):
    """Wrong areas, largest total error first.

    Wrong pixels are grouped by the image's own colours, so a blurry or
    slightly offset drawing does not merge several letters into one blob.
    Anchors are a region's extreme points as fractions of the square canvas;
    shapes usually start at such a corner. Opening the mask drops the thin
    seams that slightly offset outlines leave behind."""
    from scipy import ndimage

    a, b, (ox, oy) = _arrays(image, svg, side)
    diff = np.abs(a - b).mean(axis=2)
    wrong = diff > REGION_THRESHOLD
    wanted = Image.fromarray((b * 255).astype(np.uint8))
    palette = np.asarray(wanted.quantize(colors=REGION_COLOURS, method=Image.Quantize.MEDIANCUT))
    objects, _ = ndimage.label(ndimage.binary_opening(wrong, iterations=1))
    h, w = diff.shape

    def bounds(ys, xs):
        return float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)

    regions = []
    for colour_index in np.unique(palette[wrong]):
        mask = ndimage.binary_opening(wrong & (palette == colour_index), iterations=1)
        labels, count = ndimage.label(mask)
        for index in range(1, count + 1):
            part = labels == index
            ys, xs = np.nonzero(part)
            if len(ys) < REGION_MIN_AREA * diff.size:
                continue
            points = []
            for corner in (_top, _left, _right, _bottom):
                y, x = corner(ys, xs)
                point = ((ox + x + 0.5) / side, (oy + y + 0.5) / side)
                if point not in points:
                    points.append(point)
            colour = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in b[ys, xs].mean(axis=0))
            weight = float(diff[part].sum())
            box = bounds(ys, xs)
            extent = box
            owners = objects[part]
            owners = owners[owners > 0]
            if owners.size:
                extent = bounds(*np.nonzero(objects == np.bincount(owners).argmax()))
            regions.append(Region(weight, weight / diff.size, points, colour, box, part, extent))
    regions.sort(key=lambda region: region.weight, reverse=True)
    return regions


def _top(ys, xs):
    y = ys.min()
    return y, xs[ys == y].min()


def _bottom(ys, xs):
    y = ys.max()
    return y, xs[ys == y].min()


def _left(ys, xs):
    x = xs.min()
    return ys[xs == x].min(), x


def _right(ys, xs):
    x = xs.max()
    return ys[xs == x].min(), x


def view_box(svg_text):
    match = re.search(r"<svg\b[^>]*>", svg_text)
    box = re.search(r'viewBox="([^"]+)"', match.group()) if match else None
    try:
        vx, vy, vw, vh = (float(p) for p in re.split(r"[\s,]+", box.group(1).strip()))
    except (AttributeError, ValueError):
        return 0.0, 0.0, 1024.0, 1024.0
    return vx, vy, vw, vh


def canvas_point(svg_text, fx, fy):
    """Canvas fractions to the drawing's own user units, rounded like the model writes them."""
    vx, vy, vw, vh = view_box(svg_text)
    return round(vx + fx * vw), round(vy + fy * vh)


def fill_options(svg_text, model_fill, region, limit=6):
    """Fills to try for a repair: the model's choice, the image's colour there,
    every gradient or pattern the drawing defines and its most used flat fills."""
    options = [model_fill, region.colour]
    options += [f"url(#{name})" for name in
                re.findall(r'<(?:linearGradient|radialGradient|pattern)\b[^>]*\bid="([^"]+)"', svg_text)]
    flat = Counter(re.findall(r'fill="(#[0-9a-fA-F]{3,8})"', svg_text))
    options += [colour for colour, _ in flat.most_common(limit)]
    return [option for option in dict.fromkeys(options) if option and '"' not in option]


def defined_shapes(svg_text):
    """Ids of shapes inside <defs> that a <use> can draw."""
    match = re.search(r"<defs\b.*?</defs\s*>", svg_text, re.DOTALL)
    if not match:
        return []
    found = re.findall(r"<(\w+)\b[^>]*\bid=\"([^\"]+)\"", match.group())
    return [name for tag, name in found if tag in _SHAPES]


def shape_overlap(image, svg_text, shape_id, region, side=REGION_SIDE):
    """Share of a defined shape's area that falls inside the region."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    defs = re.search(r"<defs\b.*?</defs\s*>", svg_text, re.DOTALL)
    if not head or not defs:
        return 0.0
    probe = f'{head.group()}{defs.group()}<use href="#{shape_id}" fill="#000" stroke="none"/></svg>'
    try:
        alpha = np.asarray(render(probe.encode("utf-8"), side, background=None))[..., 3]
    except Exception:
        return 0.0
    x, y, w, h = _image_box(*image.size, side)
    drawn = alpha[y:y + h, x:x + w] > 127
    total = drawn.sum()
    return float((drawn & region.mask).sum() / total) if total else 0.0


def coverage(image, svg_text, piece, region, side=REGION_SIDE):
    """Share of the region that `piece` paints, with the drawing's <defs> available."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    if not head:
        return 0.0
    defs = "".join(re.findall(r"<defs\b.*?</defs\s*>", svg_text, re.DOTALL))
    try:
        alpha = np.asarray(render(f"{head.group()}{defs}{piece}</svg>".encode("utf-8"), side,
                                  background=None))[..., 3]
    except Exception:
        return 0.0
    x, y, w, h = _image_box(*image.size, side)
    painted = alpha[y:y + h, x:x + w] > 127
    total = region.mask.sum()
    return float((painted & region.mask).sum() / total) if total else 0.0


def zoom_window(image, region, margin=ZOOM_MARGIN, least=ZOOM_LEAST):
    """Source pixels around a region to draw again on their own, or None if too small.

    The model draws far better when an object fills its canvas, but a crop
    with few real pixels only gives it a blur to trace."""
    w, h = image.size
    x0, y0, x1, y1 = region.box
    if region.extent is not None:
        ex0, ey0, ex1, ey1 = region.extent
        # Redraw the whole wrong object, unless it spans most of the image.
        if (ex1 - ex0) * (ey1 - ey0) <= ZOOM_EXTENT:
            x0, y0, x1, y1 = min(x0, ex0), min(y0, ey0), max(x1, ex1), max(y1, ey1)
    bw, bh = x1 - x0, y1 - y0
    mx = max(bw * margin, (least - bw) / 2, 0.0)
    my = max(bh * margin, (least - bh) / 2, 0.0)
    box = (max(0, int((x0 - mx) * w)), max(0, int((y0 - my) * h)),
           min(w, int(round((x1 + mx) * w))), min(h, int(round((y1 + my) * h))))
    if max(box[2] - box[0], box[3] - box[1]) < ZOOM_MIN_PIXELS:
        return None
    return box


def _user_point(svg_text, image, px, py):
    """Source pixel to the drawing's user units, and the units per source pixel."""
    w, h = image.size
    side = max(w, h)
    vx, vy, vw, vh = view_box(svg_text)
    return vx + (px + (side - w) / 2) / side * vw, vy + (py + (side - h) / 2) / side * vh, vw / side


def place_drawing(svg_text, image, window, drawing, tag, focus=None):
    """Shapes from `drawing`, made from the crop `window`, that improve svg_text.

    The crop's drawing is placed over its window, and its shapes are tried
    one by one in paint order. A shape is kept only if it brings the drawing
    closer to the image and lies inside `focus` (source pixels; the window by
    default). Whole shapes keep edges crisp and letters in one style, unlike
    pasting pixels, and shapes reaching outside the focus belong to
    neighbouring letters the model redrew a little offset. None if no shape
    helps.

    Its ids get the `tag` prefix so its gradients cannot collide with the
    drawing's own; the namespacing follows composite_region_svgs in
    NidAll/ComfyUI-Unlimited-SVG (MIT)."""
    drawing = re.sub(r'\bid="([^"]+)"', rf'id="{tag}-\1"', drawing)
    drawing = re.sub(r"url\(#([^)]+)\)", rf"url(#{tag}-\1)", drawing)
    drawing = re.sub(r'href="#([^"]+)"', rf'href="#{tag}-\1"', drawing)
    sx, sy, sw, _ = view_box(drawing)
    cw, ch = window[2] - window[0], window[3] - window[1]
    side = max(cw, ch)
    # The crop's drawing covers the crop padded to a side x side square.
    ux, uy, unit = _user_point(svg_text, image, window[0] - (side - cw) / 2, window[1] - (side - ch) / 2)
    scale = side * unit / sw
    opening = (f'<g id="{tag}" transform="translate({_number(ux - sx * scale)} {_number(uy - sy * scale)}) '
               f'scale({scale:.5f})">')
    try:
        defs, shapes = _drawing_parts(drawing)
    except ElementTree.ParseError:
        return None

    def group(parts):
        return f"{opening}{defs}{''.join(parts)}</g>"

    focus = focus or window
    overlay = Overlay(image, svg_text)
    current = overlay.score("")
    kept = []
    for shape in shapes:
        if _share_inside(image, svg_text, group([shape]), focus) < SHAPE_INSIDE:
            continue
        trial = overlay.score(group(kept + [shape]))
        if trial < current - SHAPE_GAIN:
            kept.append(shape)
            current = trial
    return group(kept) if kept else None


_LEAVES = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "use", "text", "image"}
_CONTAINERS = {"g", "a", "switch"}
_SVG_NS = "http://www.w3.org/2000/svg"


def _drawing_parts(drawing):
    """The drawing's definitions, and each drawn shape wrapped in copies of
    its groups' attributes, so it paints the same on its own."""
    from xml.sax.saxutils import quoteattr

    ElementTree.register_namespace("", _SVG_NS)
    ElementTree.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ElementTree.fromstring(drawing)
    definitions, shapes = [], []

    def text(node):
        return re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", ElementTree.tostring(node, encoding="unicode"))

    def walk(node, chain):
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag in _CONTAINERS:
                attributes = " ".join(f"{key.rsplit('}', 1)[-1]}={quoteattr(value)}"
                                      for key, value in child.attrib.items() if key != "id")
                walk(child, chain + [f"<g {attributes}>" if attributes else "<g>"])
            elif tag in _LEAVES:
                shapes.append("".join(chain) + text(child) + "</g>" * len(chain))
            else:
                # <defs>, gradients, clip paths, styles: kept whole for references.
                definitions.append(text(child))

    walk(root, [])
    return "".join(definitions), shapes


def _share_inside(image, svg_text, piece, box):
    """Share of what `piece` paints that lies inside `box` (source pixels)."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    if not head:
        return 0.0
    try:
        alpha = np.asarray(render(f"{head.group()}{piece}</svg>".encode("utf-8"), background=None))[..., 3]
    except Exception:
        return 0.0
    x, y, w, h = _image_box(*image.size, SIDE)
    painted = alpha[y:y + h, x:x + w] > 127
    total = painted.sum()
    if not total:
        return 0.0
    scale = w / image.size[0]
    inside = np.zeros_like(painted)
    inside[int(box[1] * scale):int(np.ceil(box[3] * scale)), int(box[0] * scale):int(np.ceil(box[2] * scale))] = True
    return float((painted & inside).sum() / total)


def focus_box(image, region, margin=FOCUS_MARGIN):
    """Source pixels around the wrong object a zoomed drawing was made for."""
    w, h = image.size
    x0, y0, x1, y1 = region.extent or region.box
    pad = margin * max(w, h)
    return (max(0, x0 * w - pad), max(0, y0 * h - pad), min(w, x1 * w + pad), min(h, y1 * h + pad))


class Overlay:
    """Score shapes added on top of a drawing without rendering it again.

    The drawing is rendered once. Each candidate shape is rendered alone, with
    the drawing's <defs> so its gradients and references resolve, and
    composited over that render: the same picture as rendering the whole
    drawing with the shape appended, at a fraction of the cost."""

    def __init__(self, image, svg_text):
        self.x, self.y, self.w, self.h = _image_box(*image.size, SIDE)
        head = re.search(r"<svg\b[^>]*>", svg_text)
        self.head = head.group() if head else '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
        # Everything a new shape can refer to: <defs> blocks and paint servers
        # the model sometimes writes outside them.
        self.defs = "".join(re.findall(r"<defs\b.*?</defs\s*>", svg_text, re.DOTALL)) + "".join(
            match.group() for match in re.finditer(
                r"<(linearGradient|radialGradient|pattern)\b[^>]*?(?:/>|>.*?</\1\s*>)", svg_text, re.DOTALL))
        box = (self.x, self.y, self.x + self.w, self.y + self.h)
        self.box = box
        self.base = np.asarray(render((svg_text + "</svg>").encode("utf-8")).crop(box), dtype=np.float32)
        wanted = image.convert("RGB").resize((self.w, self.h), Image.Resampling.LANCZOS)
        self.wanted = np.asarray(wanted.filter(_BLUR), dtype=np.float32)
        self.base_error = self._error(self.base)

    def _error(self, drawn):
        blurred = np.asarray(Image.fromarray(drawn.round().astype(np.uint8)).filter(_BLUR), dtype=np.float32)
        return np.abs(blurred - self.wanted).mean(axis=2) / 255.0

    def scores(self, piece):
        """score() of the drawing with `piece` appended, and the score it would
        get if `piece` showed only where it helps; FAILED twice if it does not render."""
        probe = f"{self.head}{self.defs}{piece}</svg>".encode("utf-8")
        try:
            layer = np.asarray(render(probe, background=None).crop(self.box), dtype=np.float32)
        except Exception:
            return FAILED, FAILED
        alpha = layer[..., 3:4] / 255.0
        error = self._error(self.base * (1.0 - alpha) + layer[..., :3] * alpha)
        return float(error.mean()), float(np.minimum(error, self.base_error).mean())

    def score(self, piece):
        """score() of the drawing with `piece` appended, or FAILED if it does not render."""
        return self.scores(piece)[0]
