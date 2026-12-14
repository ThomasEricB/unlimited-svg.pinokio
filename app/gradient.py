"""Fit gradient fills to the image, shape by shape.

The model fills most shapes with one flat colour, and each part drawn on
its own picks its own: a letter that fades from pink to yellow comes out
as bands of flat pink, salmon and yellow, one per tile. Here every filled
shape gets the fill the image shows where the shape is seen: a linear
gradient with as many stops as the colour changes need, or a flat colour.

All shapes are found in one render: each shape's fill is set to a colour
of its own, every other paint to black, without anti-aliasing, so each
pixel names the shape seen there. The image's colours at those pixels are
fitted along the direction they change most; the fit replaces the fill
only when it is clearly closer to the image than what the shape paints
now, and the drawing as a whole is kept only if it gets closer too.
"""
import re
from xml.etree import ElementTree

import numpy as np
from PIL import Image

import pick

SIDE = 512
# Fewer seen pixels than this (at SIDE) are too few to fit.
LEAST_PIXELS = 48
# A change below this many colour levels (0-255) across the shape is flat.
LEAST_SPREAD = 12.0
# Colour samples along the gradient, and how far (in colour levels) a stop
# may be from the straight blend of its neighbours before it is kept.
STOP_BINS = 12
STOP_TOLERANCE = 6.0
# A new fill must cut the shape's colour error by this share and by at
# least LEAST_GAIN colour levels.
GAIN = 0.2
LEAST_GAIN = 2.0
# A fill must explain EXPLAINED of the shape's pixels within OUTLIER colour
# levels, EVEN levels off on average there; a gradient must beat one
# colour by GRADIENT_GAIN levels.
EXPLAINED = 0.8
# One colour may explain less of the shape: it cannot smear.
EXPLAINED_FLAT = 0.6
# The fastest a gradient's colour may change, in levels per pixel at SIDE.
STEEP = 3.0
OUTLIER = 30.0
EVEN = 10.0
GRADIENT_GAIN = 2.0
# Fine texture (circuitry, brickwork, grain) is no one colour pixel by
# pixel, yet even once softened by a blur of TEXTURE pixels (at SIDE): a
# shape over it takes its average colour, which a shape across an edge,
# still two colours after the blur, does not.
TEXTURE = 3.0

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
FILLED = {"path", "rect", "circle", "ellipse", "polygon"}
HIDDEN = {"defs", "clipPath", "mask", "pattern", "symbol", "marker", "linearGradient", "radialGradient", "filter"}
_TRANSFORM = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")
_URL = re.compile(r"url\(\s*#([^)\s]+)\s*\)")
_COLOUR = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _matrix(text):
    """The 3x3 matrix of an SVG transform attribute."""
    total = np.eye(3)
    for name, args in _TRANSFORM.findall(text or ""):
        v = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", args)]
        m = np.eye(3)
        if name == "matrix" and len(v) == 6:
            m = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate" and v:
            m[0, 2], m[1, 2] = v[0], v[1] if len(v) > 1 else 0.0
        elif name == "scale" and v:
            m[0, 0], m[1, 1] = v[0], v[1] if len(v) > 1 else v[0]
        elif name == "rotate" and v:
            a = np.radians(v[0])
            r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            if len(v) == 3:
                t, back = np.eye(3), np.eye(3)
                t[:2, 2], back[:2, 2] = v[1:], [-v[1], -v[2]]
                r = t @ r @ back
            m = r
        elif name == "skewX" and v:
            m[0, 1] = np.tan(np.radians(v[0]))
        elif name == "skewY" and v:
            m[1, 0] = np.tan(np.radians(v[0]))
        total = total @ m
    return total


def _root_matrix(root, side):
    """User units of the root to pixels of a side x side render."""
    numbers = [float(v) for v in re.split(r"[\s,]+", (root.get("viewBox") or "").strip()) if v]
    if len(numbers) != 4 or numbers[2] <= 0 or numbers[3] <= 0:
        numbers = [0.0, 0.0, float(side), float(side)]
    vx, vy, vw, vh = numbers
    scale = min(side / vw, side / vh)
    return np.array([[scale, 0, (side - vw * scale) / 2 - vx * scale],
                     [0, scale, (side - vh * scale) / 2 - vy * scale], [0, 0, 1]])


def _style(element):
    """The element's style attribute as a dict."""
    style = {}
    for part in (element.get("style") or "").split(";"):
        if ":" in part:
            key, value = part.split(":", 1)
            style[key.strip()] = value.strip()
    return style


def _set_style(element, style):
    if style:
        element.set("style", ";".join(f"{k}:{v}" for k, v in style.items()))
    elif "style" in element.attrib:
        del element.attrib["style"]


def _paint(element, parents, paint):
    """The fill or stroke the element paints with, inherited from its groups."""
    node = element
    while node is not None:
        value = _style(node).get(paint, node.get(paint))
        if value is not None and value != "inherit":
            return value.strip()
        node = parents.get(node)
    return "#000000" if paint == "fill" else "none"


def _hex(colour):
    r, g, b = (int(round(min(255.0, max(0.0, float(c))))) for c in colour)
    return f"#{r:02x}{g:02x}{b:02x}"


def _code(index):
    """A colour that names shape `index` (from 1); black names no shape."""
    return f"#{(index >> 16) & 255:02x}{(index >> 8) & 255:02x}{index & 255:02x}"


class _Document:
    def __init__(self, svg_text):
        ElementTree.register_namespace("", SVG_NS)
        ElementTree.register_namespace("xlink", XLINK_NS)
        self.root = ElementTree.fromstring(svg_text)
        self.parents = {child: parent for parent in self.root.iter() for child in parent}
        self.ids = {node.get("id"): node for node in self.root.iter() if node.get("id")}

    def text(self, root=None):
        return ElementTree.tostring(self.root if root is None else root, encoding="unicode")

    def hidden(self, element):
        node = self.parents.get(element)
        while node is not None:
            if _local(node.tag) in HIDDEN or (_local(node.tag) == "svg" and node is not self.root):
                return True
            node = self.parents.get(node)
        return False

    def matrix(self, element, side):
        """The element's own user units to render pixels."""
        chain = []
        node = element
        while node is not None and node is not self.root:
            chain.append(node)
            node = self.parents.get(node)
        total = _root_matrix(self.root, side)
        for node in reversed(chain):
            total = total @ _matrix(node.get("transform"))
        return total

    def see_through(self, element, paint, value):
        """True when what the element paints mixes with what lies beneath:
        shading and shadows drawn see-through, or blended or filtered. Its
        colour is not the image's colour there, and refitting it as if it
        were paints dark halos and smudges."""
        node = element
        while node is not None:
            style = _style(node)
            for key in ("opacity", f"{paint}-opacity"):
                value_here = style.get(key, node.get(key))
                try:
                    if value_here is not None and float(value_here.rstrip("%")) / (
                            100 if value_here.endswith("%") else 1) < 1:
                        return True
                except ValueError:
                    return True
            if any(style.get(key, node.get(key)) not in (None, "none", "normal")
                   for key in ("filter", "mask", "mix-blend-mode")):
                return True
            node = self.parents.get(node)
        reference = _URL.match(value)
        if reference:
            server = self.ids.get(reference.group(1))
            stops = list(server) if server is not None else []
            linked = self.ids.get((server.get("href") or server.get(f"{{{XLINK_NS}}}href") or "").lstrip("#")) \
                if server is not None else None
            stops += list(linked) if linked is not None else []
            for stop in stops:
                opacity = _style(stop).get("stop-opacity", stop.get("stop-opacity"))
                if opacity is not None and float(opacity.rstrip("%") or 1) < 1:
                    return True
        return False

    def shapes(self, paint="fill"):
        """Shapes whose fill (or stroke) can be refitted: a colour or a gradient."""
        found = []
        kinds = FILLED if paint == "fill" else FILLED | {"line", "polyline"}
        for element in self.root.iter():
            if _local(element.tag) not in kinds or self.hidden(element):
                continue
            fill = _paint(element, self.parents, paint)
            if fill == "none" or self.see_through(element, paint, fill):
                continue
            reference = _URL.match(fill)
            if reference:
                target = self.ids.get(reference.group(1))
                if target is None or _local(target.tag) not in ("linearGradient", "radialGradient"):
                    continue  # a pattern, such as hatching, stays as drawn
            found.append(element)
        return found


def _coded(svg_text, paint):
    """The drawing with the fill (or stroke) of shape i of doc.shapes(paint)
    set to _code(i + 1) and every other paint black, without anti-aliasing
    or see-through paint, so each pixel names the shape seen there."""
    doc = _Document(svg_text)
    index = {id(element): number for number, element in enumerate(doc.shapes(paint))}
    doc.root.set("shape-rendering", "crispEdges")
    for node in doc.root.iter():
        style = _style(node)
        own = {key: style.pop(key, node.get(key)) for key in ("fill", "stroke")}
        for key in ("opacity", "fill-opacity", "stroke-opacity", "filter", "mask"):
            style.pop(key, None)
            node.attrib.pop(key, None)
        for key, value in own.items():
            if key == paint and id(node) in index:
                node.set(key, _code(index[id(node)] + 1))
            elif value is not None and value.strip() not in ("none", "inherit"):
                node.set(key, "#000000")
            elif value is not None:
                node.set(key, value.strip())
        _set_style(node, style)
        if _local(node.tag) == "image":
            node.set("opacity", "0")
    return doc.text()


class _Target:
    """The image at SIDE, placed as the model's canvas places it."""

    def __init__(self, image):
        self.x, self.y, self.w, self.h = pick._image_box(*image.size, SIDE)
        self.colour = np.zeros((SIDE, SIDE, 3), np.float32)
        self.inside = np.zeros((SIDE, SIDE), bool)
        picture = image.convert("RGB").resize((self.w, self.h), Image.Resampling.LANCZOS)
        self.colour[self.y:self.y + self.h, self.x:self.x + self.w] = np.asarray(picture, np.float32)
        self.inside[self.y:self.y + self.h, self.x:self.x + self.w] = True
        from scipy import ndimage
        self.soft = ndimage.gaussian_filter(self.colour, (TEXTURE, TEXTURE, 0), mode="nearest")


def _stops(t, colours):
    """Gradient stops (offset 0-1, colour) for colours along t in 0-1."""
    edges = np.linspace(0.0, 1.0, STOP_BINS + 1)
    stops = []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (t >= low) & (t <= high)
        if inside.sum() >= 4:
            stops.append(((low + high) / 2, np.median(colours[inside], axis=0)))
    if len(stops) < 2:
        return None
    # The ends reach the whole range.
    stops[0] = (0.0, stops[0][1])
    stops[-1] = (1.0, stops[-1][1])
    # Drop stops the straight blend of their neighbours already gives.
    changed = True
    while changed and len(stops) > 2:
        changed = False
        best = None
        for i in range(1, len(stops) - 1):
            (a, ca), (o, co), (b, cb) = stops[i - 1], stops[i], stops[i + 1]
            blend = ca + (cb - ca) * (o - a) / (b - a)
            off = float(np.abs(blend - co).max())
            if off < STOP_TOLERANCE and (best is None or off < best[0]):
                best = off, i
        if best is not None:
            del stops[best[1]]
            changed = True
    return stops


def _blend(stops, t):
    offsets = np.array([o for o, _ in stops])
    colours = np.array([c for _, c in stops])
    return np.stack([np.interp(t, offsets, colours[:, c]) for c in range(3)], axis=1)


def _robust(points, wanted, model):
    """Fit `model` ("flat" or "linear") to the colours, then again to the
    pixels it explains (within OUTLIER levels), so a strip of another
    region the shape also covers, an outline or a neighbour, does not pull
    the fill towards it. (choice, error on all pixels, share explained,
    error on the explained ones) or None."""
    chosen = np.ones(len(points), bool)
    choice = None
    for _ in range(3):
        if chosen.sum() < LEAST_PIXELS:
            return None
        if model == "flat":
            colour = np.median(wanted[chosen], axis=0)
            choice, predicted = ("flat", colour), np.broadcast_to(colour, wanted.shape)
        else:
            fitted = _linear(points[chosen], wanted[chosen])
            if fitted is None:
                return None
            choice, predicted = fitted[0], fitted[1](points)
        residual = np.abs(predicted - wanted).mean(axis=1)
        explained = residual <= OUTLIER
        if (explained == chosen).all():
            break
        chosen = explained
    share = float(explained.mean())
    if not explained.any():
        return None
    return choice, float(residual.mean()), share, float(residual[explained].mean())


def _linear(points, wanted):
    """A linear gradient along the direction the colours change most:
    (("linear", p0, p1, stops), colours at any points) or None when they
    hardly change."""
    design = np.column_stack([np.ones(len(points)), points])
    coef, *_ = np.linalg.lstsq(design, wanted, rcond=None)
    u, s, _ = np.linalg.svd(coef[1:], full_matrices=False)
    direction = u[:, 0] / (np.linalg.norm(u[:, 0]) or 1.0)
    along = points @ direction
    low, high = np.percentile(along, 1), np.percentile(along, 99)
    if high - low <= 1 or s[0] * (high - low) < LEAST_SPREAD:
        return None
    stops = _stops(np.clip((along - low) / (high - low), 0.0, 1.0), wanted)
    if stops is None:
        return None
    # A gradient changes gently: a jump between two stops is an edge, and
    # drawn as a gradient it smears across it.
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if np.abs(cb - ca).max() / max((b - a) * (high - low), 1e-9) > STEEP:
            return None
    centre = points.mean(axis=0)
    base = centre - direction * (centre @ direction)
    p0, p1 = base + direction * low, base + direction * high
    return ("linear", p0, p1, stops), \
        (lambda at: _blend(stops, np.clip((at @ direction - low) / (high - low), 0.0, 1.0)))


def _choices(points, wanted):
    """(error, fill, share explained) options that explain the colours
    `wanted`, the flat one first."""
    options = []
    for model in ("flat", "linear"):
        result = _robust(points, wanted, model)
        if result is None:
            continue
        choice, error, share, even = result
        if share >= (EXPLAINED if model == "linear" else EXPLAINED_FLAT) and even <= EVEN:
            options.append((error, choice, share))
    return options


def _fit(points, wanted, current, soft=None):
    """The best fill for pixels at `points` that should show `wanted`:
    ("flat", colour) or ("linear", p0, p1, stops), with its error, or None
    when no fill clearly closer than `current` explains the shape.

    A fill must explain most of the shape (EXPLAINED of its pixels, EVEN
    levels on average): a shape across two regions, a white letter and its
    navy outline, is a shape in the wrong place, and a gradient from one to
    the other smears across the edge. A gradient must beat one colour by
    GRADIENT_GAIN levels, or the shape stays one colour.

    A shape over fine texture, which no fill explains pixel by pixel while
    `soft`, the image blurred, is mostly one colour, is fitted to `soft`:
    the texture as seen from afar, its average colour or how that fades."""
    options = _choices(points, wanted)
    clean = any(share >= EXPLAINED for _, _, share in options)
    if soft is not None and not clean:
        smooth = _choices(points, soft)
        if any(share >= EXPLAINED for _, _, share in smooth):
            options, wanted = smooth, soft
    if not options:
        return None
    now = float(np.abs(current - wanted).mean())
    error, choice, _ = options[0]
    if len(options) > 1 and options[1][0] < error - GRADIENT_GAIN:
        error, choice, _ = options[1]
    if error > now * (1 - GAIN) or now - error < LEAST_GAIN:
        return None
    return error, now, choice


def fit(svg_text, image, log=None, tag="usvg-grad"):
    """The drawing with each shape's fill, then stroke, fitted to the image
    where it is seen; (svg_text, number of paints changed). Unchanged when
    the drawing cannot be read or rendered, or gets no closer."""
    try:
        doc = _Document(svg_text)
    except Exception:
        return svg_text, 0
    target = _Target(image)
    state = {"defs": None, "changed": 0}
    for paint in ("fill", "stroke"):
        try:
            _fit_paint(doc, paint, target, tag, state)
        except Exception:
            # A drawing the renderer refuses keeps the paints fitted so far.
            break
    changed = state["changed"]
    if not changed:
        return svg_text, 0
    fitted = doc.text()
    before_error = _error(image, svg_text)
    after_error = _error(image, fitted)
    if after_error is None or before_error is None or after_error >= before_error:
        if log is not None:
            log(f"  gradients: left out, the drawing got no closer ({before_error} -> {after_error}).")
        return svg_text, 0
    if log is not None:
        log(f"  gradients: refitted {changed} fill(s) and stroke(s) ({before_error:.4f} -> {after_error:.4f}).")
    return fitted, changed


def _fit_paint(doc, paint, target, tag, state):
    """Fit the fills (or strokes) of the document's shapes in place."""
    from scipy import ndimage
    shapes = doc.shapes(paint)
    if not shapes:
        return
    text = doc.text()
    coded = np.asarray(pick.render(_coded(text, paint).encode("utf-8"), side=SIDE, background="#000000"), np.int64)
    current = np.asarray(pick.render(text.encode("utf-8"), side=SIDE), np.float32)
    names = (coded[..., 0] << 16) | (coded[..., 1] << 8) | coded[..., 2]
    # Pixels at a shape's border mix with its neighbours: fit its inside.
    border = ndimage.morphological_gradient(names, size=3) > 0
    usable = target.inside & ~border & (names <= len(shapes))
    counts = np.bincount(names[usable].ravel(), minlength=len(shapes) + 1)
    ys, xs = np.nonzero(usable)
    order = np.argsort(names[usable], kind="stable")
    starts = np.concatenate(([0], np.cumsum(counts)))
    pixel_ys, pixel_xs = ys[order], xs[order]
    for number, element in enumerate(shapes, start=1):
        if counts[number] < LEAST_PIXELS:
            continue
        py, px = pixel_ys[starts[number]:starts[number + 1]], pixel_xs[starts[number]:starts[number + 1]]
        points = np.column_stack([px + 0.5, py + 0.5]).astype(np.float64)
        result = _fit(points, target.colour[py, px].astype(np.float64), current[py, px].astype(np.float64),
                      target.soft[py, px].astype(np.float64))
        if result is None:
            continue
        choice = result[2]
        if choice[0] == "flat":
            value = _hex(choice[1])
        else:
            _, p0, p1, stops = choice
            try:
                back = np.linalg.inv(doc.matrix(element, SIDE))
            except np.linalg.LinAlgError:
                continue
            u0 = back @ np.array([p0[0], p0[1], 1.0])
            u1 = back @ np.array([p1[0], p1[1], 1.0])
            if state["defs"] is None:
                state["defs"] = ElementTree.Element(f"{{{SVG_NS}}}defs")
                doc.root.insert(0, state["defs"])
            value = f"{tag}{state['changed']}"
            gradient = ElementTree.SubElement(state["defs"], f"{{{SVG_NS}}}linearGradient", {
                "id": value, "gradientUnits": "userSpaceOnUse",
                "x1": f"{u0[0]:.2f}", "y1": f"{u0[1]:.2f}", "x2": f"{u1[0]:.2f}", "y2": f"{u1[1]:.2f}"})
            for offset, colour in stops:
                ElementTree.SubElement(gradient, f"{{{SVG_NS}}}stop",
                                       {"offset": f"{offset:.3f}", "stop-color": _hex(colour)})
            doc.ids[value] = gradient
            value = f"url(#{value})"
        style = _style(element)
        style.pop(paint, None)
        _set_style(element, style)
        element.set(paint, value)
        state["changed"] += 1


def _error(image, svg_text):
    try:
        return pick.score(image, svg_text.encode("utf-8"))
    except Exception:
        return None
