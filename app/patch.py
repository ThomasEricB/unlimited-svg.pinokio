"""Patches: parts of the image drawn on their own and laid over the drawing.

The model draws one image in one go, with one context, and it leaves things
out: on a busy picture it spends its drawing on what it sees first and never
reaches the clouds, the ears or the hands. It draws far better when a part
fills its canvas, and every part drawn on its own gets a context of its own,
so the whole picture is not limited by what one context holds.

A patch is a window of the image drawn by itself, placed over the drawing
and clipped to a region of it. It is kept only if the drawing gets closer to
the image inside that region, measured at DETAIL pixels, where an ear or a
row of eyelashes is still a shape and not a speck.

Two kinds of region are patched:

- Tiles. The image is cut into a grid of overlapping windows; each is drawn
  and clipped to its cell. A cell that is still clearly wrong is cut into
  four and drawn again, down to windows of LEAST_WINDOW pixels.
- Missing features. Where the image has lines the drawing has nowhere near,
  each group of them is drawn again from a plain crop of its window and
  clipped to the area around it. The crop is never blanked or masked: cut
  strokes and blurred paper are not a picture the model knows, and it
  draws them as black wedges and photo gradients.

Two repairs keep patches from showing as patches:

- Line style. Each drawing of a part comes in its own style: one tile's
  hatching thick and black, its neighbour's thin and grey. Before a patch is
  judged, its drawing is tried with its stroke widths scaled by each of
  STYLE_WIDTHS and with its dark colours set to the image's ink, and the
  version closest to the image in its region is used. Every part is matched
  to the same image, so neighbours end up drawn alike.
- Seams. A tile's drawing covers its whole window, a margin beyond its
  cell. Within that margin its edge is not a straight cut but the path
  where the tile and the drawing beneath it differ least, through paper and
  between strokes, the way seam carving joins two pictures; a stroke is
  not sliced partway along its length.
"""
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

import gradient
import pick

# Size the drawing and the image are compared at for patches.
DETAIL = 1024
# The first grid: cells per side, chosen so a cell's longer side is about
# TILE_SHARE of the image's, and the margin of context around each cell.
TILE_SHARE = 0.34
TILE_MARGIN = 0.12
# A cell is cut into four again while it is still worse than the drawing on
# average and its quarters' windows stay above LEAST_WINDOW pixels.
LEAST_WINDOW = 192
# A patch must lower the error in its region by LEAST_GAIN. Each part is
# drawn up to ATTEMPTS times, greedily first and then sampled, since the
# model's drawing of one crop varies a lot between tries; a try that lowers
# the error by CLEAR_GAIN ends the search early.
LEAST_GAIN = 0.02
ATTEMPTS = 3
CLEAR_GAIN = 0.4
# Lines: a line of the image counts as drawn when the drawing has one within
# NEAR pixels at DETAIL. Missing lines within GAP pixels belong to one
# feature, and a feature needs LEAST_AREA of the image's pixels.
NEAR = 4
GAP = 10
LEAST_AREA = 0.0004
# Context around a missing feature, as a share of its size, and the least
# window side as a share of the image's longer side.
FEATURE_MARGIN = 0.5
FEATURE_LEAST = 0.12
# Area around a feature its patch may paint, in pixels at DETAIL.
FEATURE_REACH = 14
# Wrong areas: the error blurred over WRONG_BLUR pixels at DETAIL above
# WRONG. They catch what missing lines alone do not: a shading drawn as the
# wrong texture, a part covered by wrong hatching, a seam between tiles.
WRONG_BLUR = 4.0
WRONG = 0.3
# Line style: stroke width factors tried on each drawing of a part.
STYLE_WIDTHS = (0.5, 0.7, 1.0, 1.4, 2.0)
# A colour this dark (mean of its channels, 0-1) is ink.
INK_DARK = 0.45
# Seams: the cost of each pixel of the cut is how much the two drawings
# differ there; SEAM_STRAY is added for running off the cell's own edge,
# at the far side of the margin.
SEAM_STRAY = 0.15

# A patch is kept only where it helps: its clip is cut down to the places
# where the error, blurred over GAIN_BLUR pixels at DETAIL and over
# GAIN_AROUND times that, drops. Holes
# narrower than GAIN_CLOSE pixels are filled and pieces smaller than
# GAIN_LEAST of the patch's region (or GAIN_SPECK pixels) dropped, so a
# drawing that fixes the hair but loses an eye keeps the hair and the eye,
# and a close-up's paper never covers the image's own as a lighter box.
GAIN_BLUR = 6.0
GAIN_AROUND = 4
GAIN_CLOSE = 9
GAIN_LEAST = 0.01
GAIN_SPECK = 256

# A kept area's edge moves up to SNAP_BAND pixels (at DETAIL) to pass where
# the part and the drawing below agree (closer than SNAP_AGREE colour
# levels) or along the picture's edges; pieces and holes smaller than
# SNAP_SPECK pixels go.
SNAP_BAND = 8
SNAP_AGREE = 16
SNAP_SPECK = 24

# Clips reach this many DETAIL pixels past their cells. Two clips that only
# meet edge to edge each soften that edge, and viewers paint the seam half
# covered twice: what lies beneath, such as a black shadow under coloured
# letters, shows through as a thin dark line.
CLIP_OVERLAP = 1.0
# How far (DETAIL pixels) a traced clip outline may stray from the mask's
# pixel edges, so steps of one pixel become one slope.
CLIP_SMOOTH = 0.8


@dataclass
class Patch:
    window: tuple  # source pixels: left, top, right, bottom
    region: np.ndarray  # bool mask at DETAIL over the image box
    isolate: bool = False  # a feature: clipped to its region, its paper dropped
    depth: int = 0
    label: str = ""


class Detail:
    """The image at DETAIL, and a drawing rendered there to compare with it."""

    def __init__(self, image):
        self.image = image
        self.x, self.y, self.w, self.h = pick._image_box(*image.size, DETAIL)
        self.target = pick._Target(image, self.w, self.h)
        self.scale = self.w / image.size[0]

    def drawn(self, svg):
        picture = pick.render(svg, side=DETAIL)
        return np.asarray(picture.crop((self.x, self.y, self.x + self.w, self.y + self.h)), dtype=np.float32)

    def error(self, svg):
        """Per-pixel error of the drawing at DETAIL; None if it does not render."""
        try:
            return self.target.error(self.drawn(svg))
        except Exception:
            return None

    def box_mask(self, box):
        """Mask of a box given in source pixels."""
        mask = np.zeros((self.h, self.w), bool)
        x0, y0, x1, y1 = (int(round(v * self.scale)) for v in box)
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        return mask


def tiles(image, depth=0, box=None):
    """The grid of tile patches over `box` (source pixels, the whole image by default)."""
    w, h = image.size
    box = box or (0, 0, w, h)
    bw, bh = box[2] - box[0], box[3] - box[1]
    if depth == 0:
        cols = max(1, round(bw / (TILE_SHARE * max(w, h))))
        rows = max(1, round(bh / (TILE_SHARE * max(w, h))))
    else:
        cols = rows = 2
    patches = []
    for row in range(rows):
        for col in range(cols):
            cell = (box[0] + bw * col / cols, box[1] + bh * row / rows,
                    box[0] + bw * (col + 1) / cols, box[1] + bh * (row + 1) / rows)
            mx, my = (cell[2] - cell[0]) * TILE_MARGIN, (cell[3] - cell[1]) * TILE_MARGIN
            window = (max(0, int(cell[0] - mx)), max(0, int(cell[1] - my)),
                      min(w, int(round(cell[2] + mx))), min(h, int(round(cell[3] + my))))
            patches.append(Patch(window, cell, depth=depth, label=f"tile {depth}:{row},{col}"))
    return patches


def missing_lines(detail, error_source):
    """Lines of the image with no line of the drawing near them, at DETAIL."""
    from scipy import ndimage
    drawn_lines = pick._edges(error_source) > pick.STRONG_EDGE
    far = ndimage.distance_transform_edt(~drawn_lines) > NEAR if drawn_lines.any() else \
        np.ones(drawn_lines.shape, bool)
    return detail.target.lines & far


def features(detail, svg):
    """Patches for groups of missing lines and clearly wrong areas, the
    most wrong first."""
    from scipy import ndimage
    try:
        drawn = detail.drawn(svg)
    except Exception:
        return []
    error = detail.target.error(drawn)
    wrong = ndimage.gaussian_filter(error, WRONG_BLUR) > WRONG
    missing = missing_lines(detail, drawn) | wrong
    groups, count = ndimage.label(ndimage.binary_dilation(missing, iterations=GAP))
    w, h = detail.image.size
    # A group larger than a tile, such as everything missing across a figure,
    # is drawn a tile-sized piece at a time.
    largest = max(1, int(TILE_SHARE * max(detail.w, detail.h)))
    pieces = []
    for index in range(1, count + 1):
        group = groups == index
        ys, xs = np.nonzero(group)
        if max(ys.max() - ys.min(), xs.max() - xs.min()) < largest:
            pieces.append(group)
            continue
        for top in range(ys.min(), ys.max() + 1, largest):
            for left in range(xs.min(), xs.max() + 1, largest):
                piece = np.zeros_like(group)
                piece[top:top + largest, left:left + largest] = group[top:top + largest, left:left + largest]
                if piece.any():
                    pieces.append(piece)
    found = []
    for group in pieces:
        part = group & missing
        size = int(part.sum())
        if size < LEAST_AREA * part.size:
            continue
        weight = float(error[part].sum())
        ys, xs = np.nonzero(part)
        box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32) / detail.scale
        side = max(box[2] - box[0], box[3] - box[1])
        pad = max(side * FEATURE_MARGIN, (FEATURE_LEAST * max(w, h) - side) / 2, 0)
        window = (max(0, int(box[0] - pad)), max(0, int(box[1] - pad)),
                  min(w, int(round(box[2] + pad))), min(h, int(round(box[3] + pad))))
        region = ndimage.binary_dilation(group, iterations=FEATURE_REACH)
        found.append((weight, Patch(window, region, isolate=True,
                                  label=f"feature at {tuple(round(float(v)) for v in box)}")))
    found.sort(key=lambda item: -item[0])
    return [patch for _, patch in found]


_HEX = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_WIDTH = re.compile(r'(stroke-width\s*[=:]\s*"?)\s*([0-9.]+)')


def restyle(drawing, factor=1.0, ink=None):
    """The drawing with its stroke widths times `factor` and, with `ink`,
    its dark colours (fills, strokes and gradient stops) set to that colour.
    Shapes without a stroke width get one through a group around them."""
    if factor != 1.0:
        drawing = _WIDTH.sub(lambda m: f"{m.group(1)}{float(m.group(2)) * factor:.3g}", drawing)
        head = re.search(r"<svg\b[^>]*>", drawing)
        end = drawing.rfind("</svg>")
        if head and end > head.end():
            drawing = (drawing[:head.end()] + f'<g stroke-width="{factor:.3g}">' + drawing[head.end():end]
                       + "</g>" + drawing[end:])
    if ink is not None:
        def recolour(match):
            value = match.group(1)
            if len(value) == 3:
                value = "".join(c * 2 for c in value)
            channels = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
            return ink if sum(channels) / 3 < INK_DARK else match.group(0)
        drawing = _HEX.sub(recolour, drawing)
    return drawing


def seam_cut(detail, below, above, cell, window):
    """The cell's mask, its edges moved within the window's margin to where
    `above` (the patch over the whole window) and `below` (the drawing)
    differ least. Images are RGB arrays at DETAIL; boxes in source pixels."""
    from scipy import ndimage
    s = detail.scale
    cx0, cy0, cx1, cy1 = (int(round(v * s)) for v in cell)
    wx0, wy0, wx1, wy1 = (int(round(v * s)) for v in window)
    cx1, cy1 = min(cx1, detail.w), min(cy1, detail.h)
    wx1, wy1 = min(wx1, detail.w), min(wy1, detail.h)
    mask = np.zeros((detail.h, detail.w), bool)
    mask[cy0:cy1, cx0:cx1] = True
    differ = ndimage.gaussian_filter(np.abs(below - above).mean(axis=2) / 255.0, 1.0)

    def path(cost):
        """Columns of the cheapest top-to-bottom path through cost, one per row."""
        rows, cols = cost.shape
        total = cost.copy()
        for row in range(1, rows):
            previous = total[row - 1]
            left = np.concatenate(([np.inf], previous[:-1]))
            right = np.concatenate((previous[1:], [np.inf]))
            total[row] += np.minimum(np.minimum(left, previous), right)
        steps = np.empty(rows, int)
        steps[-1] = int(total[-1].argmin())
        for row in range(rows - 2, -1, -1):
            col = steps[row + 1]
            low, high = max(0, col - 1), min(cols, col + 2)
            steps[row] = low + int(total[row, low:high].argmin())
        return steps

    def band(cost, nominal):
        """cost plus the penalty for straying from the nominal column."""
        cols = cost.shape[1]
        stray = np.abs(np.arange(cols) - nominal) / max(cols, 1) * SEAM_STRAY
        return cost + stray[None, :]

    # Left and right sides: a path down the rows of the cell.
    for side, start, end, nominal in (("left", wx0, min(2 * cx0 - wx0, cx1), cx0 - wx0),
                                      ("right", max(2 * cx1 - wx1, cx0), wx1, cx1 - max(2 * cx1 - wx1, cx0))):
        if end - start < 3 or (side == "left" and cx0 <= wx0) or (side == "right" and cx1 >= wx1):
            continue
        cut = path(band(differ[cy0:cy1, start:end], nominal))
        for offset, col in enumerate(cut):
            row = cy0 + offset
            if side == "left":
                mask[row, start:start + col] = False
                mask[row, start + col:end] = True
            else:
                mask[row, start:start + col] = True
                mask[row, start + col:end] = False
    # Top and bottom: the same across the columns, on the transposed image.
    for side, start, end, nominal in (("top", wy0, min(2 * cy0 - wy0, cy1), cy0 - wy0),
                                      ("bottom", max(2 * cy1 - wy1, cy0), wy1, cy1 - max(2 * cy1 - wy1, cy0))):
        if end - start < 3 or (side == "top" and cy0 <= wy0) or (side == "bottom" and cy1 >= wy1):
            continue
        cut = path(band(differ[start:end, cx0:cx1].T, nominal))
        for offset, row in enumerate(cut):
            col = cx0 + offset
            if side == "top":
                mask[start:start + row, col] = False
                mask[start + row:end, col] = True
            else:
                mask[start:start + row, col] = True
                mask[start + row:end, col] = False
    return mask


def region_mask(detail, patch):
    """The patch's region as a mask at DETAIL."""
    if isinstance(patch.region, np.ndarray):
        return patch.region
    return detail.box_mask(patch.region)


def snapped(keep, region, over, below, wanted):
    """`keep` with its edge moved, within SNAP_BAND pixels, to run where the
    layer over it and the drawing below show the same, or else along the
    picture's own edges: each pixel of the band where the two differ goes
    to the one closer to the image. A blurred mask's edge cuts straight
    through shapes, a black part over a white notch, an outline ending in
    a step; this one passes between them."""
    from scipy import ndimage
    if not keep.any():
        return keep
    differ = np.abs(over - below).mean(axis=2) > SNAP_AGREE
    gain = np.abs(below - wanted).mean(axis=2) - np.abs(over - wanted).mean(axis=2)
    inside = ndimage.binary_erosion(keep, iterations=SNAP_BAND)
    outside = ~ndimage.binary_dilation(keep, iterations=SNAP_BAND)
    band = region & ~inside & ~outside
    # Each stretch where the two differ goes whole to the closer one: picked
    # pixel by pixel, a strip where both have the same outline a little
    # apart is cut in a zigzag.
    pieces, count = ndimage.label(band & differ, structure=np.ones((3, 3), bool))
    closer = np.zeros(differ.shape, bool)
    if count:
        totals = ndimage.sum(gain, pieces, index=np.arange(1, count + 1))
        closer = np.concatenate(([False], totals > 0))[pieces]
    result = inside | (band & differ & closer) | (band & ~differ & keep)
    result &= region
    # No specks or pinholes.
    labels, count = ndimage.label(result)
    if count:
        sizes = ndimage.sum(result, labels, index=np.arange(1, count + 1))
        result[np.isin(labels, np.flatnonzero(sizes < SNAP_SPECK) + 1)] = False
    holes, count = ndimage.label(~result & region)
    if count:
        sizes = ndimage.sum(~result & region, holes, index=np.arange(1, count + 1))
        result[np.isin(holes, np.flatnonzero(sizes < SNAP_SPECK) + 1)] = True
    return result


def helped(before, after, region):
    """Where in `region` the error map `after` is lower than `before`,
    blurred and cleaned into solid pieces (a bool mask at DETAIL)."""
    from scipy import ndimage
    change = before - after
    # Better up close and around: a narrow band next to a line that a dark
    # blot happens to match is still a blot.
    keep = region & (ndimage.gaussian_filter(change, GAIN_BLUR) > 0) & \
        (ndimage.gaussian_filter(change, GAIN_BLUR * GAIN_AROUND) > 0)
    if not keep.any():
        return keep
    keep = ndimage.binary_closing(keep, structure=np.ones((GAIN_CLOSE, GAIN_CLOSE), bool)) & region
    labels, count = ndimage.label(keep)
    if count:
        sizes = ndimage.sum(keep, labels, index=np.arange(1, count + 1))
        least = max(GAIN_SPECK, GAIN_LEAST * region.sum())
        small = np.flatnonzero(sizes < least) + 1
        keep[np.isin(labels, small)] = False
    return keep


def _loops(mask):
    """The outlines of a mask as closed loops of pixel-corner points, the
    inside always on the same hand, so holes wind against their outsides."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), bool)
    padded[1:-1, 1:-1] = mask
    edges = {}
    # Horizontal pixel edges: between rows y-1 and y.
    top = padded[1:, 1:-1] & ~padded[:-1, 1:-1]   # inside below the edge
    bottom = padded[:-1, 1:-1] & ~padded[1:, 1:-1]  # inside above the edge
    left = padded[1:-1, 1:] & ~padded[1:-1, :-1]  # inside right of the edge
    right = padded[1:-1, :-1] & ~padded[1:-1, 1:]  # inside left of the edge
    for y, x in zip(*np.nonzero(top)):
        edges.setdefault((x + 1, y), []).append((x, y))
    for y, x in zip(*np.nonzero(bottom)):
        edges.setdefault((x, y), []).append((x + 1, y))
    for y, x in zip(*np.nonzero(left)):
        edges.setdefault((x, y), []).append((x, y + 1))
    for y, x in zip(*np.nonzero(right)):
        edges.setdefault((x, y + 1), []).append((x, y))
    loops = []
    while edges:
        start = next(iter(edges))
        loop = [start]
        point, heading = start, None
        while True:
            ends = edges.get(point)
            if not ends:
                break
            if len(ends) > 1 and heading is not None:
                # Where two outlines touch at a corner, keep turning one way.
                dx, dy = heading
                ends.sort(key=lambda e: -((e[0] - point[0]) * dy - (e[1] - point[1]) * dx))
            nxt = ends.pop(0)
            if not ends:
                del edges[point]
            heading = (nxt[0] - point[0], nxt[1] - point[1])
            point = nxt
            if point == start:
                break
            loop.append(point)
        if len(loop) >= 4:
            loops.append(np.array(loop, dtype=np.float64))
    return loops


def _simplified(points, tolerance):
    """A closed loop with points closer than `tolerance` to the straight
    line through their neighbours dropped (Douglas-Peucker), so the pixel
    steps of a sloping edge become one slope."""
    if len(points) < 4:
        return points
    # Split the loop at its two farthest-apart points and simplify each half.
    far = int(np.argmax(((points - points[0]) ** 2).sum(axis=1)))

    def run(chain):
        keep = np.zeros(len(chain), bool)
        keep[0] = keep[-1] = True
        stack = [(0, len(chain) - 1)]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            p, q = chain[a], chain[b]
            seg = q - p
            length = np.hypot(*seg)
            middle = chain[a + 1:b]
            if length < 1e-9:
                dist = np.hypot(*(middle - p).T)
            else:
                dist = np.abs(seg[0] * (middle[:, 1] - p[1]) - seg[1] * (middle[:, 0] - p[0])) / length
            i = int(np.argmax(dist))
            if dist[i] > tolerance:
                keep[a + 1 + i] = True
                stack += [(a, a + 1 + i), (a + 1 + i, b)]
        return chain[keep]

    first = run(np.vstack([points[:far + 1]]))
    second = run(np.vstack([points[far:], points[:1]]))
    return np.vstack([first[:-1], second[:-1]])


def clip_outline(svg_text, image, detail, mask):
    """Path data covering `mask` (at DETAIL) in the drawing's user units:
    its outlines traced and smoothed, so a cut runs as a clean slope or
    curve rather than in pixel steps, grown by CLIP_OVERLAP pixels so
    neighbouring clips overlap."""
    from scipy import ndimage
    if CLIP_OVERLAP > 0:
        mask = ndimage.binary_dilation(mask, iterations=int(round(CLIP_OVERLAP)))
    ux, uy, _ = pick.user_point(svg_text, image, 0.0, 0.0)
    _, _, unit = pick.user_point(svg_text, image, 1.0, 1.0)
    parts = []
    for loop in _loops(mask):
        points = _simplified(loop, CLIP_SMOOTH)
        if len(points) < 3:
            continue
        xs = ux + points[:, 0] / detail.scale * unit
        ys = uy + points[:, 1] / detail.scale * unit
        parts.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys)) + "Z")
    return "".join(parts)


def placed(svg_text, image, detail, patch, drawing, tag):
    """The patch's drawing as a group over svg_text, clipped to its region,
    without the close-up's paper; None if nothing is left."""
    drawing = re.sub(r'\bid="([^"]+)"', rf'id="{tag}-\1"', drawing)
    drawing = re.sub(r"url\(#([^)]+)\)", rf"url(#{tag}-\1)", drawing)
    drawing = re.sub(r'href="#([^"]+)"', rf'href="#{tag}-\1"', drawing)
    try:
        defs, shapes, _ = pick._drawing_parts(drawing)
    except Exception:
        return None
    head = re.search(r"<svg\b[^>]*>", drawing)
    if head is None:
        return None
    if patch.isolate:
        # A feature is clipped to the area around it: shapes that paint the
        # whole window, the close-up's paper, are dropped.
        shapes = [shape for shape in shapes
                  if pick._not_an_object(head.group(), defs, shape, patch.window, image.size) != "backdrop"]
    if not shapes:
        return None
    outline = clip_outline(svg_text, image, detail, region_mask(detail, patch))
    if not outline:
        return None
    transform = pick.placement(svg_text, image, patch.window, pick.view_box(drawing))
    return (f'<clipPath id="{tag}-clip"><path d="{outline}"/></clipPath>'
            f'<g id="{tag}" clip-path="url(#{tag}-clip)"><g transform="{transform}">{defs}{"".join(shapes)}</g></g>')


class Patcher:
    """Lay patches over a drawing body (the SVG text without </svg>)."""

    def __init__(self, image, body, draw, on_status=None, finish=None, log=print, on_piece=None):
        self.image, self.body, self.draw = image, body, draw
        self.on_piece = on_piece
        self.on_status, self.finish, self.log = on_status, finish, log
        self.detail = Detail(image)
        self.restyled = False
        self.count = 0
        self.kept = 0
        self.drawn = None
        self.error = None
        try:
            self.drawn = self.detail.drawn(self._complete(body))
            self.error = self.detail.target.error(self.drawn)
        except Exception:
            pass
        style = pick.line_style(image)
        self.ink = style.colour if style is not None else None

    @staticmethod
    def _complete(body):
        return (body + ("" if body.endswith("\n") else "\n") + "</svg>").encode("utf-8")

    def _finishing(self):
        return self.finish is not None and self.finish.is_set()

    def _status(self, message):
        if self.on_status is not None:
            self.on_status(message)

    def apply(self, patch):
        """Draw the patch and keep it if it helps; True when kept."""
        if self.error is None or self._finishing():
            return False
        mask = region_mask(self.detail, patch)
        if not mask.any():
            return False
        crop = self.image.crop(patch.window)
        before = float(self.error[mask].mean())
        best = None
        tag = f"usvg-patch{self.count}"
        self.count += 1
        for attempt in range(ATTEMPTS):
            if self._finishing():
                break
            drawing = self.draw(crop, attempt, patch)
            if drawing is None:
                continue
            # Gradient pass: the part's fills take the colours its crop shows,
            # so neighbouring parts of one fading letter fade alike.
            drawing, graded = gradient.fit(drawing, crop)
            fitted = self._fit(patch, drawing, f"{tag}-{attempt}", mask)
            if fitted is None:
                continue
            tried = self._tried(fitted[0])
            if tried is None:
                continue
            piece, error, drawn = tried
            note = fitted[1] + (f", {graded} fill(s) refitted" if graded else "")
            # Keep the drawing only where it helps.
            region = region_mask(self.detail, fitted[3])
            keep = helped(self.error, error, region)
            if not keep.any():
                continue
            # Its edge follows the picture: near the edge each pixel goes to
            # whichever layer shows the image better there.
            keep = snapped(keep, region, drawn, self.drawn, self.detail.target.colour)
            if not keep.any():
                continue
            if (region & ~keep).any():
                narrowed = placed(self.body, self.image, self.detail,
                                  Patch(patch.window, keep, isolate=patch.isolate), fitted[2], f"{tag}-{attempt}")
                tried = self._tried(narrowed) if narrowed is not None else None
                if tried is None:
                    continue
                piece, error, drawn = tried
                note += f", kept on {keep.sum() / max(1, region.sum()):.0%}"
            after = float(error[mask].mean())
            if best is None or after < best[0]:
                best = after, piece, error, drawn, note
            if after <= before * (1 - CLEAR_GAIN):
                break
        if best is None or best[0] > before * (1 - LEAST_GAIN):
            shown = f"{best[0]:.3f}" if best is not None else "nothing"
            self.log(f"  {patch.label}: kept the drawing ({before:.3f} -> {shown} where it paints)")
            return False
        after, piece, error, drawn, style = best
        self.log(f"  {patch.label}: patched ({before:.3f} -> {after:.3f} where it paints; {style})")
        self.body, self.error, self.drawn = self.body + piece, error, drawn
        self.kept += 1
        if self.on_piece is not None:
            self.on_piece(piece)
        return True

    def _tried(self, group):
        """The drawing with `group` laid on top: (piece, error, drawn) or None."""
        piece = ("" if self.body.endswith("\n") else "\n") + "  " + group + "\n"
        try:
            drawn = self.detail.drawn(self._complete(self.body + piece))
        except Exception:
            return None
        return piece, self.detail.target.error(drawn), drawn

    def _layer(self, group):
        """What `group` alone paints over the current drawing: RGB at DETAIL."""
        head = re.search(r"<svg\b[^>]*>", self.body).group()
        layer = np.asarray(pick.render(f"{head}{group}</svg>".encode("utf-8"), side=DETAIL, background=None)
                           .crop((self.detail.x, self.detail.y, self.detail.x + self.detail.w,
                                  self.detail.y + self.detail.h)), dtype=np.float32)
        alpha = layer[..., 3:4] / 255.0
        return self.drawn * (1.0 - alpha) + layer[..., :3] * alpha

    def _fit(self, patch, drawing, tag, mask):
        """The patch's group in the line style closest to the image where it
        paints, with tiles cut along their best seams: (group, a note) or None."""
        whole = Patch(patch.window, self.detail.box_mask(patch.window) if not patch.isolate else patch.region,
                      isolate=patch.isolate)
        options = [(factor, ink) for factor in STYLE_WIDTHS for ink in (None, self.ink)
                   if ink is None or self.ink is not None]
        chosen = None
        for factor, ink in options:
            styled = restyle(drawing, factor, ink)
            group = placed(self.body, self.image, self.detail, whole, styled, tag)
            if group is None:
                continue
            try:
                over = self._layer(group)
            except Exception:
                continue
            # Judge the style where the patch will paint: its cell or feature.
            trial = np.where(mask[..., None], over, self.drawn)
            score = float(self.detail.target.error(trial)[mask].mean())
            if chosen is None or score < chosen[0]:
                chosen = score, styled, over, factor, ink
        if chosen is None:
            return None
        _, styled, over, factor, ink = chosen
        region = patch
        if not patch.isolate and not isinstance(patch.region, np.ndarray):
            region = Patch(patch.window, seam_cut(self.detail, self.drawn, over, patch.region, patch.window))
        group = placed(self.body, self.image, self.detail, region, styled, tag)
        note = f"strokes x{factor:g}" + (", ink colour" if ink else "")
        return (group, note, styled, region) if group is not None else None

    def run_whole(self):
        """Match the line style of the whole drawing, with no grid: its stroke
        widths scaled and its dark colours set to the ink, kept when the
        drawing as a whole gets closer to the image. True when changed."""
        if self.error is None or self._finishing():
            return False
        self._status("Matching the whole drawing's line style to your image.")
        complete = self._complete(self.body).decode("utf-8")
        before = float(self.error.mean())
        best = None
        for factor in STYLE_WIDTHS:
            for ink in (None, self.ink):
                if (factor == 1.0 and ink is None) or (ink is not None and self.ink is None):
                    continue
                styled = restyle(complete, factor, ink)
                try:
                    drawn = self.detail.drawn(styled.encode("utf-8"))
                except Exception:
                    continue
                error = self.detail.target.error(drawn)
                if best is None or error.mean() < best[0]:
                    best = float(error.mean()), styled, error, drawn, factor, ink
        if best is None or best[0] > before * (1 - LEAST_GAIN):
            self.log(f"  whole drawing: kept its line style ({before:.3f})")
            return False
        after, styled, error, drawn, factor, ink = best
        self.log(f"  whole drawing: strokes x{factor:g}{', ink colour' if ink else ''} "
                 f"({before:.3f} -> {after:.3f})")
        self.body = styled[:styled.rindex("</svg>")]
        self.error, self.drawn = error, drawn
        self.restyled = True
        return True

    def run_tiles(self):
        """Tile the image, cutting cells that stay wrong into four."""
        queue = tiles(self.image)
        done = 0
        while queue and not self._finishing():
            patch = queue.pop(0)
            done += 1
            self._status(f"Drawing part {done} of {done + len(queue)} of your image on its own.")
            self.apply(patch)
            mask = region_mask(self.detail, patch)
            if self.error is None or not mask.any():
                continue
            window = patch.window
            if float(self.error[mask].mean()) > float(self.error.mean()) and \
                    min(window[2] - window[0], window[3] - window[1]) / 2 >= LEAST_WINDOW:
                queue.extend(tiles(self.image, patch.depth + 1, patch.region))

    def run_features(self):
        """Draw again each group of lines the drawing misses, until none is left
        or none of the remaining ones can be drawn."""
        tried = []
        while not self._finishing():
            found = [patch for patch in features(self.detail, self._complete(self.body))
                     if not any(pick_overlap(patch.window, old) > 0.8 for old in tried)]
            if not found:
                break
            patch = found[0]
            tried.append(patch.window)
            self._status(f"Drawing a missing part on its own ({len(found)} left).")
            self.apply(patch)


def pick_overlap(a, b):
    """Intersection over union of two boxes."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.0
