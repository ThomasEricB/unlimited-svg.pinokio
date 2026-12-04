"""Fit the colours and positions of the drawing's own shapes to the image.

The model often draws the right shape in a slightly wrong colour, or a part
a few pixels off or a few percent too big. Both passes keep the drawing's
shapes and only change attributes: fills, gradient stops and group
transforms. They are ported from refine.py in
filliptm/ComfyUI-FL-UnlimitedSVG (MIT, Fillip / Machine Delusions), and work
on the drawing's text in place, so the repair can stream each change: an
edit is a (start, end, replacement) span of the text.
"""
import re

import numpy as np
from PIL import Image

import pick

_TAG = re.compile(r"""<!--.*?-->|<(/?)([A-Za-z][\w:.-]*)((?:[^"'>]|"[^"]*"|'[^']*')*?)(/?)>""", re.DOTALL)
_SKIP = {"defs", "clipPath", "mask", "pattern", "marker", "symbol", "linearGradient", "radialGradient",
         "filter", "style", "title", "desc", "metadata", "font", "text"}
_DRAWABLE = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "use"}
_HEX = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")

# Colour pass: a flat fill moves STRENGTH of the way to the image's median
# colour where its shape shows, when they differ by at least FILL_DIFFERENCE
# (0-255, RGB distance) over at least MIN_PIXELS. Shapes fainter than
# SOLID_FILL are light or shade overlays and keep their colour.
STRENGTH = 0.85
FILL_DIFFERENCE = 10.0
STOP_DIFFERENCE = 8.0
MIN_PIXELS = 20
SOLID_FILL = 0.72
COLOUR_SIDE = 384
# Stroke weights tried for the whole drawing.
STROKE_FACTORS = (1.5, 2.0, 0.7)
# Geometry pass: groups owning between GROUP_LEAST pixels and GROUP_MOST of
# the image, the GROUPS most wrong of them, are shifted by up to SHIFT units
# (halving each round) and scaled by the factors in SCALES.
GROUP_LEAST = 40
GROUP_MOST = 0.65
GROUPS = 12
SHIFT = 12.0
SCALES = ((1.04, 1.04), (0.96, 0.96), (1.03, 1.0), (0.97, 1.0), (1.0, 1.03), (1.0, 0.97))


def _hex(value):
    match = _HEX.match((value or "").strip())
    if not match:
        return None
    digits = match.group(1)
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    return np.array([int(digits[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _to_hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(min(255, max(0, c)))) for c in rgb)


def _number(value, default):
    try:
        text = str(value).strip()
        return float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except (TypeError, ValueError):
        return default


def _attributes(tag_text):
    return dict(re.findall(r'([\w:-]+)\s*=\s*"([^"]*)"', tag_text))


def _elements(svg_text):
    """The drawn leaves and groups in text order, with what they inherit:
    dicts with kind ("leaf" or "group"), name, start and end of the opening
    tag, the element's end, attributes, effective fill and opacity."""
    stack = [{"fill": "#000000", "stroke": "none", "opacity": 1.0, "hidden": False}]
    found, open_items = [], []
    for match in _TAG.finditer(svg_text):
        if match.group(2) is None:
            continue
        name = match.group(2).rsplit(":", 1)[-1]
        if match.group(1):
            if len(stack) > 1:
                stack.pop()
                item = open_items.pop()
                if item is not None:
                    item["end"] = match.end()
            continue
        parent = stack[-1]
        attributes = _attributes(match.group(3))
        hidden = parent["hidden"] or name in _SKIP
        state = {"fill": attributes.get("fill", parent["fill"]),
                 "stroke": attributes.get("stroke", parent["stroke"]),
                 "opacity": parent["opacity"] * _number(attributes.get("opacity"), 1.0),
                 "hidden": hidden}
        item = None
        if not hidden and name in _DRAWABLE | {"g"} and name != "svg":
            item = {"kind": "group" if name == "g" else "leaf", "name": name, "start": match.start(),
                    "open_end": match.end(), "end": match.end(), "attributes": attributes,
                    "fill": state["fill"], "stroke": state["stroke"], "opacity": state["opacity"]}
            found.append(item)
        if not match.group(4):
            stack.append(state)
            open_items.append(item)
    return found


def _render(svg_text, size, background="#ffffff"):
    try:
        return np.asarray(pick.render((svg_text + "</svg>").encode("utf-8"), side=size, background=background)
                          .convert("RGB"), dtype=np.float32)
    except Exception:
        return None


def _owners(svg_text, leaves, size):
    """Which leaf (1-based) shows at each pixel of the square canvas render,
    0 for none: every leaf painted in its own flat colour, without opacity."""
    edits = []
    for number, leaf in enumerate(leaves, 1):
        code = f"#{number:06x}"
        tag = svg_text[leaf["start"]:leaf["open_end"]]
        tag = re.sub(r'\s(?:fill|stroke|opacity|fill-opacity|stroke-opacity|filter|style)="[^"]*"', "", tag)
        paint = (f' fill="none" stroke="{code}"' if leaf["fill"].strip() == "none"
                 else f' fill="{code}" stroke="none"')
        close = tag.rfind("/>") if tag.endswith("/>") else len(tag) - 1
        edits.append((leaf["start"], leaf["open_end"], tag[:close].rstrip() + paint + ' shape-rendering="crispEdges"'
                       + tag[close:]))
    text = apply(svg_text, edits)
    # Groups' opacity and the drawing's own backgrounds must not blend the codes.
    text = re.sub(r'\s(?:opacity|filter)="[^"]*"', "", text)
    rendered = _render(text, size, background="#000000")
    if rendered is None:
        return None
    codes = rendered.astype(np.int32)
    return (codes[..., 0] << 16) | (codes[..., 1] << 8) | codes[..., 2]


def apply(svg_text, edits):
    """svg_text with (start, end, replacement) edits applied; they must not overlap."""
    for start, end, replacement in sorted(edits, reverse=True):
        svg_text = svg_text[:start] + replacement + svg_text[end:]
    return svg_text


def _set_attribute(tag, name, value):
    if re.search(rf'\s{name}="[^"]*"', tag):
        return re.sub(rf'(\s{name}=")[^"]*(")', rf"\g<1>{value}\g<2>", tag, count=1)
    close = tag.rfind("/>") if tag.endswith("/>") else len(tag) - 1
    return tag[:close].rstrip() + f' {name}="{value}"' + tag[close:]


def colour_edits(image, svg_text, strength=STRENGTH):
    """Edits that move the drawing's flat fills and gradient stops toward the
    image's colours where each shape shows."""
    leaves = [item for item in _elements(svg_text) if item["kind"] == "leaf"]
    if not leaves:
        return []
    side = COLOUR_SIDE
    owners = _owners(svg_text, leaves, side)
    drawn = _render(svg_text, side)
    if owners is None or drawn is None:
        return []
    x, y, w, h = pick._image_box(*image.size, side)
    target = np.zeros((side, side, 3), np.float32)
    target[y:y + h, x:x + w] = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS),
                                          dtype=np.float32)
    inside = np.zeros((side, side), bool)
    inside[y:y + h, x:x + w] = True
    counts = np.bincount(owners[inside].ravel(), minlength=len(leaves) + 1)
    gradients = {match.group(2): match for match in re.finditer(
        r'<(linearGradient|radialGradient)\b[^>]*\bid="([^"]+)"[^>]*>.*?</\1\s*>', svg_text, re.DOTALL)}
    edits, gradient_users = [], {}
    for number, leaf in enumerate(leaves, 1):
        if counts[number] < MIN_PIXELS:
            continue
        opacity = leaf["opacity"] * _number(leaf["attributes"].get("fill-opacity"), 1.0)
        if opacity < SOLID_FILL:
            continue
        mask = (owners == number) & inside
        wanted = np.median(target[mask], axis=0)
        fill = leaf["fill"].strip()
        if fill == "none":
            # A line: its stroke takes the image's ink colour where it runs.
            current = _hex(leaf["stroke"])
            if current is not None and np.linalg.norm(wanted - np.median(drawn[mask], axis=0)) >= FILL_DIFFERENCE:
                tag = svg_text[leaf["start"]:leaf["open_end"]]
                edits.append((leaf["start"], leaf["open_end"],
                              _set_attribute(tag, "stroke", _to_hex(current + strength * (wanted - current)))))
            continue
        url = re.match(r"url\(#([^)]+)\)", fill)
        if url and url.group(1) in gradients:
            gradient_users.setdefault(url.group(1), []).append(mask)
            continue
        current = _hex(fill)
        if current is None or np.linalg.norm(wanted - np.median(drawn[mask], axis=0)) < FILL_DIFFERENCE:
            continue
        tag = svg_text[leaf["start"]:leaf["open_end"]]
        edits.append((leaf["start"], leaf["open_end"],
                      _set_attribute(tag, "fill", _to_hex(current + strength * (wanted - current)))))
    for name, masks in gradient_users.items():
        mask = np.logical_or.reduce(masks)
        if mask.sum() < 30:
            continue
        fitted = _fit_stops(gradients[name].group(), mask, target,
                            strength if len(masks) == 1 else strength * 0.7)
        if fitted is not None:
            edits.append((gradients[name].start(), gradients[name].end(), fitted))
    return edits


def stroke_weight_edits(svg_text, factor):
    """Edits scaling every stroke width the drawing writes by `factor`, and
    giving lines that rely on the default width of 1 that width scaled.
    The model often draws a sketch's lines right but thinner and paler."""
    edits = []
    for item in _elements(svg_text):
        tag = svg_text[item["start"]:item["open_end"]]
        width = re.search(r'\sstroke-width="([0-9.]+)"', tag)
        if width:
            edits.append((item["start"], item["open_end"],
                          _set_attribute(tag, "stroke-width", f"{float(width.group(1)) * factor:.3g}")))
        elif item["kind"] == "leaf" and item["fill"].strip() == "none" and item["stroke"].strip() != "none":
            edits.append((item["start"], item["open_end"], _set_attribute(tag, "stroke-width", f"{factor:.3g}")))
    return edits


def _fit_stops(gradient, mask, target, strength):
    """The gradient's text with its stop colours fitted to the image along
    its axis (kernel regression), or None. Gradients that fade out are
    light and shade and are left alone."""
    stops = list(re.finditer(r"<stop\b[^>]*>", gradient))
    if not stops or any(_number(_attributes(s.group()).get("stop-opacity"), 1.0) < 0.65 for s in stops):
        return None
    head = _attributes(re.match(r"<\w+\b[^>]*>", gradient).group())
    ys, xs = np.nonzero(mask)
    u = (xs - xs.min()) / max(xs.max() - xs.min(), 1.0)
    v = (ys - ys.min()) / max(ys.max() - ys.min(), 1.0)
    if gradient.startswith("<linearGradient"):
        x1, y1 = _number(head.get("x1"), 0.0), _number(head.get("y1"), 0.0)
        x2, y2 = _number(head.get("x2"), 1.0), _number(head.get("y2"), 0.0)
        dx, dy = x2 - x1, y2 - y1
        denominator = dx * dx + dy * dy
        t = np.full(u.shape, 0.5) if denominator < 1e-6 else np.clip(((u - x1) * dx + (v - y1) * dy) / denominator, 0, 1)
    else:
        cx, cy, r = _number(head.get("cx"), 0.5), _number(head.get("cy"), 0.5), max(_number(head.get("r"), 0.5), 0.1)
        t = np.clip(np.hypot(u - cx, v - cy) / r, 0, 1)
    pixels = target[ys, xs]
    sigma = max(0.14, 0.65 / max(len(stops), 2))
    edits = []
    for index, stop in enumerate(stops):
        attributes = _attributes(stop.group())
        current = _hex(attributes.get("stop-color"))
        if current is None:
            continue
        offset = _number(attributes.get("offset"), index / max(len(stops) - 1, 1))
        weights = np.exp(-0.5 * ((t - offset) / sigma) ** 2)
        if weights.sum() < 4:
            continue
        wanted = (pixels * weights[:, None]).sum(axis=0) / weights.sum()
        new = current + strength * (wanted - current)
        if np.linalg.norm(new - current) >= STOP_DIFFERENCE:
            edits.append((stop.start(), stop.end(), _set_attribute(stop.group(), "stop-color", _to_hex(new))))
    return apply(gradient, edits) if edits else None


def group_moves(image, svg_text, judge, needed):
    """Edits that shift or scale whole groups onto the image, each kept only
    if the drawing improves by `needed` without making what it moves
    clearly worse. `judge` is a pick.Removal for svg_text + "</svg>"."""
    groups = [item for item in _elements(svg_text) if item["kind"] == "group" and item["end"] > item["open_end"]]
    if not groups:
        return []
    vx, vy, vw, vh = pick.view_box(svg_text)
    current = float(judge.base_error.mean())
    edits = []
    ranked = []
    side = pick.SIDE
    for group in groups:
        mask = _group_mask(svg_text, group, side)
        if mask is None:
            continue
        area = int(mask.sum())
        if area < GROUP_LEAST or area > GROUP_MOST * mask.size:
            continue
        ys, xs = np.nonzero(mask)
        centre = (vx + (xs.mean() + 0.5) / side * vw, vy + (ys.mean() + 0.5) / side * vh)
        ranked.append((area, group, centre))
    ranked.sort(key=lambda item: item[0], reverse=True)
    taken = []
    for _, group, (cx, cy) in ranked[:GROUPS]:
        if any(a <= group["start"] < b for a, b in taken):
            continue  # inside a group already moved
        tag = svg_text[group["start"]:group["open_end"]]
        original = re.search(r'\stransform="([^"]*)"', tag)
        base = original.group(1) if original else ""

        def moved(dx, dy, sx, sy):
            transform = (f"translate({dx:g} {dy:g}) translate({cx:g} {cy:g}) scale({sx:g} {sy:g}) "
                         f"translate({-cx:g} {-cy:g}) {base}").strip()
            return (group["start"], group["open_end"], _set_attribute(tag, "transform", transform))

        best, best_score = (0.0, 0.0, 1.0, 1.0), current
        step = SHIFT
        while step >= SHIFT / 4:
            improved = False
            for ddx, ddy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                dx, dy, sx, sy = best
                score, harm, _ = judge.judge(apply(svg_text, edits + [moved(dx + ddx, dy + ddy, sx, sy)]) + "</svg>")
                if harm <= pick.HARM_LIMIT and score < best_score - needed / 4:
                    best, best_score, improved = (dx + ddx, dy + ddy, sx, sy), score, True
            if not improved:
                step /= 2
        for fx, fy in SCALES:
            dx, dy, sx, sy = best
            score, harm, _ = judge.judge(apply(svg_text, edits + [moved(dx, dy, sx * fx, sy * fy)]) + "</svg>")
            if harm <= pick.HARM_LIMIT and score < best_score - needed / 4:
                best, best_score = (dx, dy, sx * fx, sy * fy), score
        if best != (0.0, 0.0, 1.0, 1.0) and best_score < current - needed:
            edits.append(moved(*best))
            taken.append((group["start"], group["end"]))
            current = best_score
    return edits


def _defs(svg_text):
    return "".join(re.findall(r"<defs\b.*?</defs\s*>", svg_text, re.DOTALL))


def _group_mask(svg_text, group, side):
    """Where a group paints on the square canvas, drawn alone with the drawing's definitions."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    if head is None:
        return None
    try:
        alpha = np.asarray(pick.render(f"{head.group()}{_defs(svg_text)}{svg_text[group['start']:group['end']]}</svg>"
                                       .encode("utf-8"), side=side, background=None))[..., 3]
    except Exception:
        return None
    return alpha > pick.VISIBLE
