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
# Edge strength that counts as a clear edge, and the pixels within which a
# drawn edge counts as the same edge, when finding what the drawing misses.
STRONG_EDGE = 0.25
EDGE_NEAR = 2
# Hatched or textured objects alternate dark strokes and light paper, so
# grouping by colour cuts them into specks. The difference smoothed over this
# many pixels (at REGION_SIDE) finds them as one area.
TEXTURE_SIGMA = 3.0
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
# ...or by this much on average over the pixels the shape paints: a small
# object such as a blush or a button gains little in the whole image.
SHAPE_PIXEL_GAIN = 0.01
# A close-up object (a group of its drawing) is taken only when
# shapes covering at least this share of its painted area pass.
OBJECT_KEPT = 0.5
# A shape painting this share of its crop is the close-up's paper or
# backdrop, not an object: it would cover the drawing with a flat patch.
BACKDROP_COVER = 0.85
# Alpha (0-255) from which a rendered pixel counts as painted when placing shapes.
VISIBLE = 8
# Bands across a shape whose colours make a tone gradient under its hatching.
TONE_BANDS = 6
# Opacity below which a close-up shape counts as a see-through wash.
SOLID = 0.9
# Denser hatching is used over a tone underlay when it brings this share of
# the underlay's improvement.
HATCH_SHARE = 0.6
# How much thicker the lines of bolder hatching are: the model draws
# hatching a quarter of a pixel wide, where ink hatching covers half the paper.
BOLD = (2.5, 5.0, 8.0)
# A see-through close-up shape is taken only on less than this share of the
# image where the image is at least this colourful (channel spread): a blush.
SMALL_DETAIL = 0.01
COLOURFUL = 0.1
# Share of a crop side a close-up shape may run along before it counts as
# cut off by the crop: its straight edge would show as a seam.
CUT_SHARE = 0.25
# Shading must keep this share of the image's texture where it paints, so
# crisp hatching is never turned into a smooth grey...
TEXTURE_KEEP = 0.6
# ...where the image has at least this much texture (mean edge strength).
TEXTURED = 0.05
# Pixels in from a shape's outline where its texture is measured.
TEXTURE_INSET = 3
# A shape adding at least GHOST_LEAST edge pixels ghosts when more than
# GHOST_SHARE of them have no edge in the image nearby.
GHOST_LEAST = 12
GHOST_SHARE = 0.3
# Weight of the edge-map difference in score(), and how much the edge maps
# are softened (pixels) before comparing.
EDGE_WEIGHT = 0.5
EDGE_SOFT = 1.0
# A line drawing: pixels darker than the paper by INK_CONTRAST (0-255) are
# ink, they cover less than LINE_ART_INK of the image, and at least
# LINE_ART_THIN of them are within a pixel of the ink's edge.
INK_CONTRAST = 60
LINE_ART_INK = 0.4
LINE_ART_THIN = 0.6
# Weight of line distance in score(), and the distance (score pixels) from
# which a line counts as wholly missing or invented.
LINE_WEIGHT = 0.5
LINE_CAP = 8.0
# A repair may make at most HARM_LIMIT of the pixels it paints worse by more
# than HARM_STEP.
HARM_STEP = 0.1
HARM_LIMIT = 0.1
_BLUR = ImageFilter.GaussianBlur(1.5)
# Blur at which a line a few pixels off still covers the image's line.
_COARSE_BLUR = ImageFilter.GaussianBlur(4)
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
    """How far the drawing is from the image: 0 = identical, about 1 = opposite.

    Mean colour error after a light blur, which forgives sub-pixel offsets
    and anti-aliasing, plus the difference of their edge maps. A blurred
    colour difference alone barely notices a doubled outline, a stray line
    or a missing stroke; the edges do (the L2-Canny idea from RLRF)."""
    x, y, w, h = _image_box(*image.size, SIDE)
    try:
        drawn = render(svg).crop((x, y, x + w, y + h))
    except Exception:
        return FAILED
    return float(_Target(image, w, h).error(np.asarray(drawn, dtype=np.float32)).mean())


class _Target:
    """The image at score resolution, ready to compare drawings against."""

    def __init__(self, image, w, h):
        wanted = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        self.colour = np.asarray(wanted.filter(_BLUR), dtype=np.float32)
        self.edges = _edges(np.asarray(wanted, dtype=np.float32))
        self.lines = self.edges > STRONG_EDGE
        self.to_line = _line_distance(self.lines)

    def error(self, drawn):
        """Per-pixel error of a drawn RGB array (0-255 floats).

        Blurred colour, the edge maps' difference, and line distance: a
        clear line the drawing has costs its distance to the image's
        nearest clear line, and a clear line of the image costs its
        distance to the drawing's nearest one, both capped at LINE_CAP
        pixels. A line drawn in place is free, one a few pixels off costs
        a little, a stray or ghost line and a missing one cost the most;
        the edge maps alone stop telling a near miss from a far one after
        a pixel or two."""
        picture = Image.fromarray(drawn.round().astype(np.uint8))
        colour = np.abs(np.asarray(picture.filter(_BLUR), dtype=np.float32) - self.colour).mean(axis=2) / 255.0
        edges = _edges(drawn)
        drawn_lines = edges > STRONG_EDGE
        line = drawn_lines * self.to_line + self.lines * _line_distance(drawn_lines)
        return colour + EDGE_WEIGHT * np.abs(edges - self.edges) + LINE_WEIGHT * line


def _line_distance(lines):
    """Distance from each pixel to the nearest pixel of `lines`, capped at
    LINE_CAP and scaled to 0-1; 1 everywhere when there are no lines."""
    if not lines.any():
        return np.ones(lines.shape, np.float32)
    from scipy import ndimage
    return np.minimum(ndimage.distance_transform_edt(~lines), LINE_CAP).astype(np.float32) / LINE_CAP


def _edges(rgb):
    """Edge strength in 0-1, softened so a one-pixel offset is not an error."""
    from scipy import ndimage
    gray = ndimage.gaussian_filter(rgb.mean(axis=2) / 255.0, 1.0)
    strength = np.hypot(ndimage.sobel(gray, axis=0), ndimage.sobel(gray, axis=1))
    return ndimage.gaussian_filter(np.clip(strength / 2.0, 0.0, 1.0), EDGE_SOFT)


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
    # Share of the area where the image has a clear edge (an outline, a
    # stroke, an object's border) and the drawing has none nearby.
    missing: float = 0.0


def _arrays(image, svg, side):
    x, y, w, h = _image_box(*image.size, side)
    drawn = render(svg, side).crop((x, y, x + w, y + h))
    wanted = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    a = np.asarray(drawn.filter(_BLUR), dtype=np.float32) / 255.0
    b = np.asarray(wanted.filter(_BLUR), dtype=np.float32) / 255.0
    return a, b, (x, y)


def problem_regions(image, svg, side=REGION_SIDE, threshold=REGION_THRESHOLD, min_area=REGION_MIN_AREA):
    """Wrong areas, largest total error first.

    Wrong pixels are grouped by the image's own colours, so a blurry or
    slightly offset drawing does not merge several letters into one blob.
    Anchors are a region's extreme points as fractions of the square canvas;
    shapes usually start at such a corner. Opening the mask drops the thin
    seams that slightly offset outlines leave behind."""
    from scipy import ndimage

    a, b, (ox, oy) = _arrays(image, svg, side)
    diff = np.abs(a - b).mean(axis=2)
    wrong = diff > threshold
    drawn_edges = _edges(a * 255.0) > STRONG_EDGE
    absent = (_edges(b * 255.0) > STRONG_EDGE) & ~ndimage.binary_dilation(drawn_edges, iterations=EDGE_NEAR)

    def missing(part):
        return float(absent[ndimage.binary_dilation(part, iterations=3)].mean())
    # Group by the image's colours before blurring: blurred edges are in-between
    # shades that would split one shape into rings of different colours.
    _, _, sharp_w, sharp_h = _image_box(*image.size, side)
    sharp = image.convert("RGB").resize((sharp_w, sharp_h), Image.Resampling.LANCZOS)
    palette = np.asarray(sharp.quantize(colors=REGION_COLOURS, method=Image.Quantize.MEDIANCUT))
    sharp = np.asarray(sharp, dtype=np.float32) / 255.0
    objects, _ = ndimage.label(ndimage.binary_opening(wrong, iterations=1))
    h, w = diff.shape

    def bounds(ys, xs):
        return float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)

    regions = []
    covered = np.zeros_like(wrong)
    for colour_index in np.unique(palette[wrong]):
        mask = ndimage.binary_opening(wrong & (palette == colour_index), iterations=1)
        labels, count = ndimage.label(mask)
        for index in range(1, count + 1):
            part = labels == index
            ys, xs = np.nonzero(part)
            if len(ys) < min_area * diff.size:
                continue
            points = []
            for corner in (_top, _left, _right, _bottom):
                y, x = corner(ys, xs)
                point = ((ox + x + 0.5) / side, (oy + y + 0.5) / side)
                if point not in points:
                    points.append(point)
            colour = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in sharp[ys, xs].mean(axis=0))
            weight = float(diff[part].sum())
            box = bounds(ys, xs)
            extent = box
            owners = objects[part]
            owners = owners[owners > 0]
            if owners.size:
                extent = bounds(*np.nonzero(objects == np.bincount(owners).argmax()))
            regions.append(Region(weight, weight / diff.size, points, colour, box, part, extent, missing(part)))
            covered |= part
    # Whole objects the colour groups missed, such as a hatched scarf.
    textured = ndimage.gaussian_filter(diff, TEXTURE_SIGMA) > threshold
    labels, count = ndimage.label(textured)
    for index in range(1, count + 1):
        part = labels == index
        size = part.sum()
        if size < min_area * diff.size or (covered & part).sum() > size / 2:
            continue
        ys, xs = np.nonzero(part)
        box = bounds(ys, xs)
        if (box[2] - box[0]) * (box[3] - box[1]) > ZOOM_EXTENT:
            continue  # wrong texture all over, not one object
        points = []
        for corner in (_top, _left, _right, _bottom):
            y, x = corner(ys, xs)
            point = ((ox + x + 0.5) / side, (oy + y + 0.5) / side)
            if point not in points:
                points.append(point)
        colour = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in sharp[ys, xs].mean(axis=0))
        weight = float(diff[part].sum())
        regions.append(Region(weight, weight / diff.size, points, colour, box, part, box, missing(part)))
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


@dataclass
class LineStyle:
    """How a line drawing's ink looks: its colour and its typical stroke
    width as a share of the image's longer side."""
    colour: str
    width: float


def line_style(image, side=512):
    """A LineStyle when the image is a line drawing (ink covers less than
    LINE_ART_INK of it and is mostly thin strokes), otherwise None.

    In a line drawing a missing part is a missing line: repairs then draw
    strokes in the ink's colour and width, not filled shapes, which on a
    pencil sketch read as blobs."""
    from scipy import ndimage
    picture = image.convert("RGB")
    picture.thumbnail((side, side))
    rgb = np.asarray(picture, dtype=np.float32)
    lightness = rgb.mean(axis=2)
    paper = np.percentile(lightness, 90)
    ink = lightness < paper - INK_CONTRAST
    if not ink.any() or ink.mean() >= LINE_ART_INK:
        return None
    solid = ndimage.binary_erosion(ink, iterations=1)
    if 1 - solid.sum() / ink.sum() < LINE_ART_THIN:
        return None
    distance = ndimage.distance_transform_edt(ink)
    ridge = ink & (distance >= ndimage.maximum_filter(distance, 3))
    width = 2 * float(np.median(distance[ridge])) / max(picture.size)
    # The darker half of the ink: the rest is the soft edge of strokes.
    core = ink & (lightness <= np.median(lightness[ink]))
    colour = "#%02x%02x%02x" % tuple(int(round(c)) for c in np.median(rgb[core], axis=0))
    return LineStyle(colour, width)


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
    every gradient or pattern the drawing defines and its most used flat fills.
    Gradients that fade out are left out: they are the drawing's light and
    paper washes, and as a fill they lay a see-through veil over the drawing."""
    options = [model_fill, region.colour]
    options += [f"url(#{name})" for name in
                re.findall(r'<(?:linearGradient|radialGradient|pattern)\b[^>]*\bid="([^"]+)"', svg_text)
                if not _see_through(f'<path fill="url(#{name})"/>', svg_text)]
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


def user_point(svg_text, image, px, py):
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
    opening = f'<g id="{tag}" transform="{placement(svg_text, image, window, view_box(drawing))}">'
    try:
        defs, shapes, owners = _drawing_parts(drawing)
    except ElementTree.ParseError:
        return None

    def group(parts):
        return f"{opening}{defs}{''.join(parts)}</g>"

    focus = focus or window
    overlay = Overlay(image, svg_text)
    current = overlay.score("")
    patterns = set(re.findall(r'<pattern\b[^>]*\bid="([^"]+)"', defs))
    kept, kept_owners = [], []
    # Painted pixels of each object's shapes, and of those kept.
    object_area, kept_area, cut_objects = Counter(), Counter(), set()
    head = re.search(r"<svg\b[^>]*>", drawing).group()
    for shape, owner in zip(shapes, owners):
        area_mask = _piece_mask(image, svg_text, group([shape]))
        area = int(area_mask.sum()) if area_mask is not None else 0
        refused = _not_an_object(head, defs, shape, window, image.size)
        if refused != "backdrop":
            object_area[owner] += area
        if refused == "cut":
            cut_objects.add(owner)
        if refused:
            continue
        if _see_through(shape, defs) and not _small_colour_detail(
                image, _piece_mask(image, svg_text, group([shape]))):
            continue
        inside, _ = share_inside(image, svg_text, group([shape]), focus)
        if inside < SHAPE_INSIDE or share_inside(image, svg_text, group([shape]), window)[1] >= BACKDROP_COVER:
            continue
        mask = _piece_mask(image, svg_text, group([shape]))
        gain = min(SHAPE_GAIN, SHAPE_PIXEL_GAIN * (mask.mean() if mask is not None else 0.0))
        trial, best = overlay.acceptable(group(kept + [shape])), shape
        fills = re.findall(r'\bfill="url\(#([^)]+)\)"', shape)
        if fills and fills[-1] in patterns and mask is not None:
            # The model's hatching is pale: try it denser, crossed, or over
            # the image's tone, and keep the plain shape unless one clearly helps.
            rated = []
            for kind, text in shading_options(image, defs, shape, mask, f"{tag}-s{len(kept)}"):
                score = overlay.acceptable(group(kept + [text + shape]))
                # A tone that turns crisp hatching into a smooth grey is refused.
                if "hatching" in kind or overlay.keeps_texture(mask):
                    rated.append((score, kind, text + shape))
            choice = choose_shading(rated, trial, gain)
            if choice is not None:
                trial, best = choice[0], choice[2]
        if gain > 0 and trial < current - gain:
            kept.append(best)
            kept_owners.append(owner)
            kept_area[owner] += area
            current = trial
    # An object is taken whole or not at all. One cut off by the crop runs
    # on past the close-up, so what passed of it is a partial copy; and
    # pieces left from an object most of which was refused read as
    # fragments, such as a cloud's hatching without its outline.
    kept = [shape for shape, owner in zip(kept, kept_owners)
            if owner not in cut_objects and kept_area[owner] >= OBJECT_KEPT * object_area[owner]]
    return group(kept) if kept else None


def _not_an_object(head, defs, shape, window=None, size=None):
    """Why a close-up shape is not taken, or None.

    "backdrop": it spans nearly the whole crop, the close-up's paper or a
    texture over everything rather than an object. "cut": it runs along a
    side of the crop, so it was cut off there and its straight edge would
    show as a seam. The crop is letterboxed on the close-up's square
    canvas, so a narrow crop's paper spans only its strip."""
    try:
        alpha = np.asarray(render(f"{head}{defs}{shape}</svg>".encode("utf-8"), side=128, background=None))[..., 3]
    except Exception:
        return None
    painted = alpha > VISIBLE
    if not painted.any():
        return None
    side = alpha.shape[0]
    x0, y0, x1, y1 = 0, 0, side, side
    if window is not None:
        cw, ch = window[2] - window[0], window[3] - window[1]
        longest = max(cw, ch)
        x0, y0 = round(side * (1 - cw / longest) / 2), round(side * (1 - ch / longest) / 2)
        x1, y1 = side - x0, side - y0
    crop = painted[y0:y1, x0:x1]
    if window is not None and size is not None and crop.size:
        # A side that is the image's own border cuts nothing off.
        inner = [(crop[:, 1], window[0] > 0), (crop[:, -2], window[2] < size[0]),
                 (crop[1, :], window[1] > 0), (crop[-2, :], window[3] < size[1])]
        if any(interior and line.mean() > CUT_SHARE for line, interior in inner):
            return "cut"
    cys, cxs = np.nonzero(crop)
    if len(cys) and (cxs.max() - cxs.min() + 1) * (cys.max() - cys.min() + 1) >= \
            BACKDROP_COVER * crop.size and crop.mean() >= BACKDROP_COVER / 2:
        return "backdrop"
    return None


def _see_through(shape, defs):
    """Whether a close-up shape paints a see-through area: an opacity below
    SOLID on it or its groups, or a gradient fading out, on a shape that is
    filled. Over the drawing such shapes leave pale or grey veils. Lines
    (shapes with fill="none") are strokes, not areas."""
    fills = re.findall(r'\bfill="([^"]*)"', shape)
    if fills and fills[-1] == "none":
        return False
    values = re.findall(r'\b(?:fill-)?opacity="([^"]*)"', shape)
    for name in re.findall(r"url\(#([^)]+)\)", shape):
        paint = re.search(rf'<(\w+)\b[^>]*\bid="{re.escape(name)}".*?(?:</\1>|/>)', defs, re.DOTALL)
        if paint and paint.group(1) in ("linearGradient", "radialGradient"):
            values += re.findall(r'stop-opacity="([^"]*)"', paint.group())
    try:
        return any(float(value) < SOLID for value in values)
    except ValueError:
        return False


def _small_colour_detail(image, mask):
    """Whether `mask` is a small area where the image has colour, such as a
    blush on a cheek: the one see-through shape a close-up may add."""
    if mask is None or mask.mean() >= SMALL_DETAIL:
        return False
    wanted = np.asarray(image.convert("RGB").resize(mask.shape[::-1], Image.Resampling.LANCZOS), dtype=np.float32)
    chroma = (wanted.max(axis=2) - wanted.min(axis=2)) / 255.0
    return float(chroma[mask].mean()) >= COLOURFUL


def _piece_mask(image, svg_text, piece):
    """Where `piece` alone paints, at score resolution; None if nowhere."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    if not head:
        return None
    try:
        alpha = np.asarray(render(f"{head.group()}{piece}</svg>".encode("utf-8"), background=None))[..., 3]
    except Exception:
        return None
    x, y, w, h = _image_box(*image.size, SIDE)
    painted = alpha[y:y + h, x:x + w] > VISIBLE
    return painted if painted.any() else None


def tone_fills(image, mask, tag):
    """Fills that give a shape the image's tone where `mask` is: (definition,
    fill) pairs. A flat mean colour, and gradients top to bottom and left to
    right through the image's colour in bands across the shape: shading
    changes across one shape, such as a skirt dark under its hem, and a
    flat mean would turn it to mud."""
    wanted = np.asarray(image.convert("RGB").resize(mask.shape[::-1], Image.Resampling.LANCZOS),
                        dtype=np.float32)

    def colour(values):
        return "#%02x%02x%02x" % tuple(int(round(c)) for c in values.mean(axis=0))

    fills = [("", colour(wanted[mask]))]
    ys, xs = np.nonzero(mask)
    for name, along, low, high, end in (("v", ys, ys.min(), ys.max(), 'x2="0" y2="1"'),
                                        ("h", xs, xs.min(), xs.max(), 'x2="1" y2="0"')):
        if high - low < TONE_BANDS:
            continue
        band = np.minimum(((along - low) * TONE_BANDS // (high - low + 1)), TONE_BANDS - 1)
        stops = "".join(f'<stop offset="{(index + 0.5) / TONE_BANDS:.3f}" '
                        f'stop-color="{colour(wanted[ys[band == index], xs[band == index]])}"/>'
                        for index in range(TONE_BANDS) if (band == index).any())
        fills.append((f'<linearGradient id="{tag}-{name}" x1="0" y1="0" {end}>{stops}</linearGradient>',
                      f"url(#{tag}-{name})"))
    return fills


_LEAVES = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "use", "text", "image"}
_CONTAINERS = {"g", "a", "switch"}
_SVG_NS = "http://www.w3.org/2000/svg"


def placement(svg_text, image, window, view=(0.0, 0.0, 1024.0, 1024.0)):
    """The transform that puts a drawing of the crop `window`, whose viewBox is
    `view`, over that part of svg_text."""
    sx, sy, sw, _ = view
    cw, ch = window[2] - window[0], window[3] - window[1]
    side = max(cw, ch)
    # The crop's drawing covers the crop padded to a side x side square.
    ux, uy, unit = user_point(svg_text, image, window[0] - (side - cw) / 2, window[1] - (side - ch) / 2)
    scale = side * unit / sw
    return f"translate({_number(ux - sx * scale)} {_number(uy - sy * scale)}) scale({scale:.5f})"


def _drawing_parts(drawing):
    """The drawing's definitions, each drawn shape wrapped in copies of its
    groups' attributes, so it paints the same on its own, and for each shape
    the object it belongs to: the path of indices to its parent group (a
    shape at the top level is an object of its own)."""
    from xml.sax.saxutils import quoteattr

    ElementTree.register_namespace("", _SVG_NS)
    ElementTree.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ElementTree.fromstring(drawing)
    definitions, shapes, owners = [], [], []

    def text(node):
        return re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", ElementTree.tostring(node, encoding="unicode"))

    def walk(node, chain, path):
        for index, child in enumerate(node):
            tag = child.tag.rsplit("}", 1)[-1]
            if tag in _CONTAINERS:
                attributes = " ".join(f"{key.rsplit('}', 1)[-1]}={quoteattr(value)}"
                                      for key, value in child.attrib.items() if key != "id")
                walk(child, chain + [f"<g {attributes}>" if attributes else "<g>"], path + (index,))
            elif tag in _LEAVES:
                shapes.append("".join(chain) + text(child) + "</g>" * len(chain))
                owners.append(path if path else (index,))
            else:
                # <defs>, gradients, clip paths, styles: kept whole for references.
                definitions.append(text(child))

    walk(root, [], ())
    return "".join(definitions), shapes, owners


def share_inside(image, svg_text, piece, box):
    """Share of what `piece` paints that lies inside `box` (source pixels),
    and share of `box` it paints."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    if not head:
        return 0.0, 0.0
    try:
        alpha = np.asarray(render(f"{head.group()}{piece}</svg>".encode("utf-8"), background=None))[..., 3]
    except Exception:
        return 0.0, 0.0
    x, y, w, h = _image_box(*image.size, SIDE)
    # Any visible paint: hatching and translucent washes are thinner or
    # fainter than half a pixel at this size but still change the drawing.
    painted = alpha[y:y + h, x:x + w] > VISIBLE
    total = painted.sum()
    scale = w / image.size[0]
    inside = np.zeros_like(painted)
    inside[int(box[1] * scale):int(np.ceil(box[3] * scale)), int(box[0] * scale):int(np.ceil(box[2] * scale))] = True
    covered = (painted & inside).sum()
    return (float(covered / total) if total else 0.0), float(covered / max(inside.sum(), 1))


def focus_box(image, region, margin=FOCUS_MARGIN):
    """Source pixels around the wrong object a zoomed drawing was made for."""
    w, h = image.size
    x0, y0, x1, y1 = region.extent or region.box
    pad = margin * max(w, h)
    return (max(0, x0 * w - pad), max(0, y0 * h - pad), min(w, x1 * w + pad), min(h, y1 * h + pad))


# Elements that define things for others to use instead of painting.
_NOT_DRAWN = {"defs", "clipPath", "mask", "pattern", "marker", "symbol", "linearGradient",
              "radialGradient", "filter", "style", "title", "desc", "metadata", "font"}
_TAG = re.compile(r"""<!--.*?-->|<(/?)([A-Za-z][\w:.-]*)((?:[^"'>]|"[^"]*"|'[^']*')*?)(/?)>""", re.DOTALL)


def drawn_elements(svg_text):
    """(start, end) of each drawn element and group below the root, in text
    order; an element that is still open at the end of the text is left out.
    Whole lines are included when the element stands on its own lines."""
    stack, spans = [], []

    def whole_lines(start, end):
        line_start = svg_text.rfind("\n", 0, start) + 1
        line_end = svg_text.find("\n", end)
        line_end = len(svg_text) if line_end < 0 else line_end
        if svg_text[line_start:start].strip() or svg_text[end:line_end].strip() or line_end == len(svg_text):
            return start, end
        return line_start, line_end + 1

    for match in _TAG.finditer(svg_text):
        if match.group(2) is None:
            continue  # a comment
        name = match.group(2)
        local = name.rsplit(":", 1)[-1]
        if match.group(1):
            while stack:
                opened, start, hidden = stack.pop()
                if opened == name:
                    if not hidden and stack:
                        spans.append(whole_lines(start, match.end()))
                    break
            continue
        hidden = bool(stack and stack[-1][2]) or local in _NOT_DRAWN
        if match.group(4):
            if not hidden and stack:
                spans.append(whole_lines(match.start(), match.end()))
        else:
            stack.append((name, match.start(), hidden))
    return sorted(spans)


def without(svg_text, spans):
    """svg_text with the (start, end) spans cut out; nested or overlapping spans merge."""
    parts, position = [], 0
    for start, end in sorted(spans):
        if end <= position:
            continue
        parts.append(svg_text[position:max(start, position)])
        position = end
    parts.append(svg_text[position:])
    return "".join(parts)


def _keeps_texture(drawn, target, mask):
    """Whether `drawn` keeps the image's texture inside `mask`: its edges
    reach TEXTURE_KEEP of the image's there, or the image is smooth there.

    Only the inside counts, a few pixels in from the outline, so the
    contrast at a flat shape's border is not taken for texture; a thin shape
    such as a line has no inside and always passes."""
    from scipy import ndimage
    inside = ndimage.binary_erosion(mask, iterations=TEXTURE_INSET)
    if inside.sum() < TEXTURE_INSET ** 2 * 4:
        return True
    wanted = float(target.edges[inside].mean())
    return wanted < TEXTURED or float(_edges(drawn)[inside].mean()) >= TEXTURE_KEEP * wanted


class Removal:
    """Score a drawing with some of its own shapes taken out.

    judge() renders the changed drawing and compares it with the image and
    with the drawing as it is: a removal that lowers the total can still
    uncover the wrong thing, such as the background where hair belonged.

    It also compares both at a coarse blur. A right line drawn a few pixels
    off its place scores worse than no line at score()'s fine blur, so
    removing it looks like a gain; at the coarse blur it still sits on the
    image's line and removing it does not help. A stray line helps at both."""

    def __init__(self, image, svg_text):
        x, y, w, h = _image_box(*image.size, SIDE)
        self.box = (x, y, x + w, y + h)
        self.target = _Target(image, w, h)
        wanted = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        self.coarse = np.asarray(wanted.filter(_COARSE_BLUR), dtype=np.float32)
        self.base = np.asarray(render(svg_text.encode("utf-8")).crop(self.box), dtype=np.float32)
        self.base_error = self.target.error(self.base)
        self.base_coarse = self._coarse_error(self.base)

    def _coarse_error(self, drawn):
        picture = Image.fromarray(drawn.round().astype(np.uint8)).filter(_COARSE_BLUR)
        return float(np.abs(np.asarray(picture, dtype=np.float32) - self.coarse).mean() / 255.0)

    def judge(self, svg_text):
        """score() of svg_text, the share of the pixels the change touches
        that it makes clearly worse, and the error at the coarse blur;
        FAILED, 1.0 and FAILED if it does not render."""
        try:
            drawn = np.asarray(render(svg_text.encode("utf-8")).crop(self.box), dtype=np.float32)
        except Exception:
            return FAILED, 1.0, FAILED
        error = self.target.error(drawn)
        changed = np.abs(drawn - self.base).max(axis=2) > VISIBLE
        worse = (error > self.base_error + HARM_STEP) & changed
        self.last = drawn
        return float(error.mean()), float(worse.sum() / max(changed.sum(), 1)), self._coarse_error(drawn)

    def keeps_texture(self, mask):
        """Whether the drawing last judged keeps the image's texture where `mask` is."""
        return _keeps_texture(self.last, self.target, mask)


def pattern_shapes(svg_text):
    """(start, end) of each drawn shape filled with one of the drawing's own
    patterns: the model's hatching, whose tone depends on how dense it is."""
    patterns = set(re.findall(r'<pattern\b[^>]*\bid="([^"]+)"', svg_text))
    spans = drawn_elements(svg_text)
    # Close-up repairs were given their tone when they were placed.
    added = [(start, end) for start, end in spans if svg_text[start:end].lstrip().startswith('<g id="usvg-zoom')]
    found = []
    for start, end in spans:
        if any(a <= start and end <= b for a, b in added):
            continue
        tag = re.search(r"<(\w+)\b[^>]*?/?>", svg_text[start:end])
        if tag is None or tag.group(1) in _CONTAINERS:
            continue
        fill = re.search(r'\bfill="url\(#([^)]+)\)"', tag.group())
        if fill and fill.group(1) in patterns:
            found.append((start + tag.start(), start + tag.end()))
    return found


def shape_mask(image, svg_text, start, end):
    """Where the shape at svg_text[start:end] shows, at score resolution,
    found by painting it a probe colour; None if it does not show."""
    probe = re.sub(r'\bfill="[^"]*"', 'fill="#ff00ff"', svg_text[start:end])
    probe = re.sub(r'\s(?:fill-)?opacity="[^"]*"', "", probe)
    x, y, w, h = _image_box(*image.size, SIDE)
    try:
        base = np.asarray(render(svg_text.encode("utf-8")).crop((x, y, x + w, y + h)), dtype=np.float32)
        shown = np.asarray(render((svg_text[:start] + probe + svg_text[end:]).encode("utf-8"))
                           .crop((x, y, x + w, y + h)), dtype=np.float32)
    except Exception:
        return None
    mask = np.abs(shown - base).max(axis=2) > 32
    return mask if mask.any() else None


_UNDERLAY = re.compile(r'<(\w+)\b[^>]*\bdata-usvg-tone=""[^>]*/>')


def with_underlays(svg_text, spans):
    """`spans` where a shape and its tone underlay (and the underlay's
    gradient) count as one: removing hatching alone would leave its smooth
    tone, which a blurred comparison prefers to pencil lines. The underlays
    themselves are left out as separate spans."""
    units = {}
    for match in _UNDERLAY.finditer(svg_text):
        start = match.start()
        defs = svg_text.rfind("<defs>", 0, start)
        if defs >= 0 and svg_text[defs:start].endswith("</defs>") and "<linearGradient" in svg_text[defs:start] \
                and svg_text.count("<defs>", defs, start) == 1:
            start = defs
        units[match.end()] = (start, match.start(), match.end())
    # Repairs already passed their own checks when they were added; only the
    # model's drawing is judged for removal.
    added = [(start, end) for start, end in spans if svg_text[start:end].lstrip().startswith('<g id="usvg-zoom')]
    result = []
    for start, end in spans:
        inner = svg_text[start:end]
        lead = len(inner) - len(inner.lstrip())
        if any(a <= start and end <= b for a, b in added):
            continue
        if any(u[1] <= start + lead < u[2] for u in units.values()):
            continue  # an underlay on its own
        unit = units.get(start + lead)
        result.append((unit[0], end) if unit else (start, end))
    return result


def _mark(shape):
    """`shape` without ids and marked as shading that belongs to the shape after it."""
    shape = re.sub(r'\sid="[^"]*"', "", shape)
    leaf = shape.rfind("/>")
    return shape[:leaf].rstrip() + ' data-usvg-tone=""/>' + shape[leaf + 2:]


def denser_hatching(source, shape, tag):
    """Copies of a pattern-filled shape painted with it, its hatching shifted
    half a line spacing, turned 90 degrees, or drawn with bolder lines:
    (kind, definitions, copies). The model's hatching is thinner and
    sparser than ink hatching; an artist darkens a shadow with more, crossed
    or heavier lines, not with grey."""
    fills = re.findall(r'\bfill="url\(#([^)]+)\)"', shape)
    if not fills:
        return []
    found = re.search(rf'<pattern\b[^>]*\bid="{re.escape(fills[-1])}"[^>]*>.*?</pattern\s*>', source, re.DOTALL)
    if not found:
        return []
    pattern = found.group()
    head = re.match(r"<pattern\b[^>]*>", pattern).group()
    content = re.sub(r'\sid="[^"]*"', "", pattern[len(head):-len("</pattern>")])
    existing = re.search(r'\bpatternTransform="([^"]*)"', head)

    def number(name):
        value = re.search(rf'\b{name}="([0-9.]+)"', head)
        return float(value.group(1)) if value else None

    def variant(name, extra, bold):
        new_head = re.sub(r'\bid="[^"]*"', f'id="{tag}-{name}"', head, count=1)
        if extra:
            transform = (existing.group(1) + " " if existing else "") + extra
            if existing:
                new_head = new_head.replace(existing.group(0), f'patternTransform="{transform}"')
            else:
                new_head = new_head.replace("<pattern", f'<pattern patternTransform="{transform}"', 1)
        lines = content
        if bold != 1:
            lines = re.sub(r'stroke-width="([0-9.]+)"', lambda m: f'stroke-width="{float(m.group(1)) * bold:g}"', lines)
            lines = f'<g stroke-width="{bold:g}">{lines}</g>'
        copy = shape.replace(f"url(#{fills[-1]})", f"url(#{tag}-{name})")
        return new_head + lines + "</pattern>", _mark(copy)

    width, height = number("width"), number("height")
    shifts, bolds = [], [1.0]
    if 'patternUnits="userSpaceOnUse"' in head and width and height:
        shifts = [("x", f"translate({width / 2:g} 0)"), ("y", f"translate(0 {height / 2:g})")]
        # Lines wider than about a fifth of the tile run into each other and
        # are cut off at the tile's edge, which shows as a woven grid.
        widest = max([float(w) for w in re.findall(r'stroke-width="([0-9.]+)"', content)] or [1.0])
        bolds += [bold for bold in BOLD if widest * bold <= min(width, height) / 5]
    options = []
    for level, bold in enumerate(bolds):
        label = f"bolder ({bold:g}x) " if bold != 1 else ""
        key = f"{level}"
        if bold != 1:
            options.append((f"{label}hatching", *variant(f"b{key}", "", bold)))
        for name, extra in shifts:
            options.append((f"{label}denser hatching", *variant(f"d{name}{key}", extra, bold)))
        cross = variant(f"c{key}", "rotate(90)", bold)
        options.append((f"{label}cross-hatching", *cross))
        for name, extra in shifts:
            definition, copy = variant(f"c{name}{key}", f"rotate(90) {extra}", bold)
            options.append((f"{label}dense cross-hatching", cross[0] + definition, cross[1] + copy))
    return options


def shading_options(image, source, shape, mask, tag):
    """Ways to give a pattern-filled shape the image's tone where `mask` is:
    (kind, text to paint before the shape) pairs. Denser or crossed hatching
    first, then a flat or gradient tone under it."""
    options = [(kind, f"<defs>{definition}</defs>{copies}")
               for kind, definition, copies in denser_hatching(source, shape, tag)]
    options += [("gradient tone" if definition else "flat tone",
                 (f"<defs>{definition}</defs>" if definition else "") + underlay(shape, fill))
                for definition, fill in tone_fills(image, mask, f"{tag}-t")]
    return options


def choose_shading(rated, base, needed_gain):
    """The (kind, text) to use from (score, kind, text) options, or None.

    Hatching keeps the drawing's pencil look, so it wins whenever it brings
    HATCH_SHARE of what the best tone underlay would; an underlay under
    sparse lines reads as a grey smudge."""
    useful = [item for item in rated if item[0] < base - needed_gain]
    if not useful:
        return None
    hatching = [item for item in useful if "hatching" in item[1]]
    tones = [item for item in useful if "hatching" not in item[1]]
    best_hatch = min(hatching, key=lambda item: item[0]) if hatching else None
    best_tone = min(tones, key=lambda item: item[0]) if tones else None
    flat = [item for item in tones if item[1] == "flat tone"]
    if flat and best_tone[0] >= flat[0][0] - needed_gain:
        best_tone = flat[0]  # a gradient only where it clearly beats one flat tone
    if best_hatch and (best_tone is None or base - best_hatch[0] >= HATCH_SHARE * (base - best_tone[0])):
        return best_hatch
    return best_tone


def has_underlay(svg_text, start):
    """Whether the shape starting at `start` already has a tone underlay."""
    return svg_text[:start].rstrip().endswith('data-usvg-tone=""/>')


def underlay(shape, colour):
    """A flat copy of a pattern-filled shape filled with `colour` (a colour or
    a url() to a gradient), to paint under it: the fallback where denser
    hatching cannot reach the image's tone."""
    flat = re.sub(r'\bfill="[^"]*"', f'fill="{colour}"', shape)
    flat = re.sub(r'\bstroke="[^"]*"', 'stroke="none"', flat)
    flat = re.sub(r'\s(?:fill-)?opacity="[^"]*"', "", flat)
    return _mark(flat)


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
        self.target = _Target(image, self.w, self.h)
        self.base_error = self.target.error(self.base)
        from scipy import ndimage
        self.base_lines = _edges(self.base) > STRONG_EDGE
        self.image_lines = ndimage.binary_dilation(self.target.edges > STRONG_EDGE, iterations=EDGE_NEAR)

    def judge(self, piece):
        """score() of the drawing with `piece` appended, and the share of the
        pixels `piece` paints that it makes clearly worse; FAILED and 1.0 if
        it does not render.

        A shape can lower the total while painting the wrong colour, such as
        orange where black is less wrong than the white it covers. Such a
        shape is still wrong where it paints."""
        probe = f"{self.head}{self.defs}{piece}</svg>".encode("utf-8")
        try:
            layer = np.asarray(render(probe, background=None).crop(self.box), dtype=np.float32)
        except Exception:
            return FAILED, 1.0
        alpha = layer[..., 3:4] / 255.0
        drawn = self.base * (1.0 - alpha) + layer[..., :3] * alpha
        self.last = drawn
        error = self.target.error(drawn)
        painted = alpha[..., 0] > 0.5
        self.painted = painted
        worse = (error > self.base_error + HARM_STEP) & painted
        return float(error.mean()), float(worse.sum() / max(painted.sum(), 1))

    def keeps_texture(self, mask):
        """Whether the drawing last judged keeps the image's texture where `mask` is."""
        return _keeps_texture(self.last, self.target, mask)

    def score(self, piece):
        """score() of the drawing with `piece` appended, or FAILED if it does not render."""
        return self.judge(piece)[0]

    def acceptable(self, piece):
        """score() with `piece`, or FAILED when it harms too much of what it
        paints, turns the image's texture there into a smooth fill (a flat
        grey over pencil hatching is close in colour but reads as a smear),
        or ghosts: most of the lines it adds have no line in the image near
        them, as when a close-up draws an outline a little off the drawing's
        own or an object at another size."""
        total, harm = self.judge(piece)
        if harm > HARM_LIMIT or not _keeps_texture(self.last, self.target, self.painted):
            return FAILED
        added = (_edges(self.last) > STRONG_EDGE) & ~self.base_lines
        if added.sum() >= GHOST_LEAST and (added & ~self.image_lines).sum() > GHOST_SHARE * added.sum():
            return FAILED
        return total
