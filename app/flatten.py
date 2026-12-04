"""Cut clipped shapes to their clip paths, for viewers without clip-path support.

Qt's SVG renderer, which KDE's image viewers use, ignores clip-path, so a
hatch clipped to a skirt's shadow is drawn as a full rectangle there. Every
element with a clip-path has each of its shapes intersected with the clip
outline and the clip-path removed; a clipped stroke becomes a filled
outline of the same colour, since a stroke cannot be cut partway. Browsers
draw the result the same as before.

Anything this cannot convert faithfully, such as text, images, a <use> of
a group, or a clip in objectBoundingBox units, keeps its clip-path. Needs
skia-pathops; without it the SVG is returned unchanged.
"""
import math
import re
from xml.etree import ElementTree

SVG_NS = "http://www.w3.org/2000/svg"
XLINK = "{http://www.w3.org/1999/xlink}href"
_LEAVES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "use"}
_CONTAINERS = {"g", "a", "svg", "switch"}
_UNSUPPORTED = {"text", "image", "foreignObject", "svg"}
_NUMBER = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


class _Unsupported(Exception):
    pass


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _float(value, default=0.0):
    try:
        return float(str(value).strip().rstrip("px"))
    except (TypeError, ValueError):
        return default


# ---- transforms: (a, b, c, d, e, f) maps (x, y) to (a x + c y + e, b x + d y + f)

IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _multiply(m, n):
    """The transform applying n first, then m."""
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (a * a2 + c * b2, b * a2 + d * b2, a * c2 + c * d2, b * c2 + d * d2,
            a * e2 + c * f2 + e, b * e2 + d * f2 + f)


def _invert(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) < 1e-12:
        raise _Unsupported("singular transform")
    return (d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det)


def _transform(text):
    matrix = IDENTITY
    for name, args in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", text or ""):
        v = [float(n) for n in _NUMBER.findall(args)]
        if name == "matrix" and len(v) == 6:
            step = tuple(v)
        elif name == "translate":
            step = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale":
            step = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            r = math.radians(v[0])
            step = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0)
            if len(v) == 3:
                step = _multiply(_multiply((1, 0, 0, 1, v[1], v[2]), step), (1, 0, 0, 1, -v[1], -v[2]))
        elif name == "skewX":
            step = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewY":
            step = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        else:
            raise _Unsupported(name)
        matrix = _multiply(matrix, step)
    return matrix


# ---- geometry

def _path_from_d(d):
    import pathops
    path = pathops.Path()
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|" + _NUMBER.pattern, d or "")
    i, command = 0, None
    x = y = start_x = start_y = 0.0
    last_control = None

    def numbers(count):
        nonlocal i
        values = [float(t) for t in tokens[i:i + count]]
        if len(values) < count or any(re.match(r"[A-Za-z]", t) for t in tokens[i:i + count]):
            raise _Unsupported("bad path data")
        i += count
        return values

    while i < len(tokens):
        if re.match(r"[A-Za-z]", tokens[i]):
            command = tokens[i]
            i += 1
            if command in "Zz":
                path.close()
                x, y, last_control = start_x, start_y, None
                continue
        if command is None:
            raise _Unsupported("path data without a command")
        relative = command.islower()
        kind = command.upper()
        ox, oy = (x, y) if relative else (0.0, 0.0)
        if kind == "M":
            nx, ny = numbers(2)
            x, y = ox + nx, oy + ny
            path.moveTo(x, y)
            start_x, start_y = x, y
            command = "l" if relative else "L"
            last_control = None
        elif kind == "L":
            nx, ny = numbers(2)
            x, y = ox + nx, oy + ny
            path.lineTo(x, y)
            last_control = None
        elif kind == "H":
            (nx,) = numbers(1)
            x = (x if relative else 0.0) + nx
            path.lineTo(x, y)
            last_control = None
        elif kind == "V":
            (ny,) = numbers(1)
            y = (y if relative else 0.0) + ny
            path.lineTo(x, y)
            last_control = None
        elif kind == "C":
            x1, y1, x2, y2, nx, ny = numbers(6)
            path.cubicTo(ox + x1, oy + y1, ox + x2, oy + y2, ox + nx, oy + ny)
            last_control = ("C", ox + x2, oy + y2)
            x, y = ox + nx, oy + ny
        elif kind == "S":
            x2, y2, nx, ny = numbers(4)
            x1, y1 = (2 * x - last_control[1], 2 * y - last_control[2]) if last_control and last_control[0] == "C" else (x, y)
            path.cubicTo(x1, y1, ox + x2, oy + y2, ox + nx, oy + ny)
            last_control = ("C", ox + x2, oy + y2)
            x, y = ox + nx, oy + ny
        elif kind == "Q":
            x1, y1, nx, ny = numbers(4)
            path.quadTo(ox + x1, oy + y1, ox + nx, oy + ny)
            last_control = ("Q", ox + x1, oy + y1)
            x, y = ox + nx, oy + ny
        elif kind == "T":
            nx, ny = numbers(2)
            x1, y1 = (2 * x - last_control[1], 2 * y - last_control[2]) if last_control and last_control[0] == "Q" else (x, y)
            path.quadTo(x1, y1, ox + nx, oy + ny)
            last_control = ("Q", x1, y1)
            x, y = ox + nx, oy + ny
        elif kind == "A":
            rx, ry, rotation, large, sweep, nx, ny = numbers(7)
            nx, ny = ox + nx, oy + ny
            if rx == 0 or ry == 0:
                path.lineTo(nx, ny)
            else:
                path.arcTo(abs(rx), abs(ry), rotation, pathops.ArcSize.LARGE if large else pathops.ArcSize.SMALL,
                           pathops.Direction.CW if sweep else pathops.Direction.CCW, nx, ny)
            x, y, last_control = nx, ny, None
        else:
            raise _Unsupported(f"path command {command}")
    path.convertConicsToQuads()
    return path


def _ellipse(cx, cy, rx, ry):
    k = 0.5522847498
    return (f"M{cx + rx} {cy}C{cx + rx} {cy + k * ry} {cx + k * rx} {cy + ry} {cx} {cy + ry}"
            f"C{cx - k * rx} {cy + ry} {cx - rx} {cy + k * ry} {cx - rx} {cy}"
            f"C{cx - rx} {cy - k * ry} {cx - k * rx} {cy - ry} {cx} {cy - ry}"
            f"C{cx + k * rx} {cy - ry} {cx + rx} {cy - k * ry} {cx + rx} {cy}Z")


def _shape_d(node, ids, depth=0):
    """Path data for a leaf in its own coordinates, and the extra transform
    a <use> adds."""
    tag = _local(node.tag)
    get = node.get
    if tag == "path":
        return get("d", ""), IDENTITY
    if tag == "rect":
        x, y, w, h = (_float(get(k)) for k in ("x", "y", "width", "height"))
        rx, ry = get("rx"), get("ry")
        rx = _float(rx if rx is not None else ry)
        ry = _float(ry if ry is not None else get("rx"))
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx <= 0 or ry <= 0:
            return f"M{x} {y}H{x + w}V{y + h}H{x}Z", IDENTITY
        return (f"M{x + rx} {y}H{x + w - rx}A{rx} {ry} 0 0 1 {x + w} {y + ry}V{y + h - ry}"
                f"A{rx} {ry} 0 0 1 {x + w - rx} {y + h}H{x + rx}A{rx} {ry} 0 0 1 {x} {y + h - ry}"
                f"V{y + ry}A{rx} {ry} 0 0 1 {x + rx} {y}Z"), IDENTITY
    if tag == "circle":
        r = _float(get("r"))
        return _ellipse(_float(get("cx")), _float(get("cy")), r, r), IDENTITY
    if tag == "ellipse":
        return _ellipse(_float(get("cx")), _float(get("cy")), _float(get("rx")), _float(get("ry"))), IDENTITY
    if tag == "line":
        return f"M{_float(get('x1'))} {_float(get('y1'))}L{_float(get('x2'))} {_float(get('y2'))}", IDENTITY
    if tag in ("polyline", "polygon"):
        values = _NUMBER.findall(get("points", ""))
        pairs = [f"{values[i]} {values[i + 1]}" for i in range(0, len(values) - 1, 2)]
        if not pairs:
            raise _Unsupported("empty points")
        return "M" + "L".join(pairs) + ("Z" if tag == "polygon" else ""), IDENTITY
    if tag == "use":
        target = ids.get((get("href") or get(XLINK) or "").lstrip("#"))
        if target is None or _local(target.tag) not in _LEAVES - {"use"} or depth > 3:
            raise _Unsupported("use of something other than a simple shape")
        d, inner = _shape_d(target, ids, depth + 1)
        offset = (1, 0, 0, 1, _float(get("x")), _float(get("y")))
        return d, _multiply(_multiply(offset, _transform(target.get("transform"))), inner)
    raise _Unsupported(tag)


def _d_from_path(path):
    import pathops
    parts = []

    def fmt(value):
        text = f"{value:.2f}".rstrip("0").rstrip(".")
        return "0" if text in ("-0", "") else text

    for verb, points in path:
        if verb == pathops.PathVerb.MOVE:
            parts.append("M" + " ".join(fmt(v) for v in points[0]))
        elif verb == pathops.PathVerb.LINE:
            parts.append("L" + " ".join(fmt(v) for v in points[0]))
        elif verb == pathops.PathVerb.QUAD:
            parts.append("Q" + " ".join(fmt(v) for p in points for v in p))
        elif verb == pathops.PathVerb.CUBIC:
            parts.append("C" + " ".join(fmt(v) for p in points for v in p))
        elif verb == pathops.PathVerb.CLOSE:
            parts.append("Z")
        else:
            raise _Unsupported(f"verb {verb}")
    return "".join(parts)


# ---- the tree

def _style(node, name, inherited):
    """A presentation property from the attribute or the style attribute."""
    style = dict(part.split(":", 1) for part in (node.get("style") or "").split(";") if ":" in part)
    style = {k.strip(): v.strip() for k, v in style.items()}
    if name in style:
        return style[name]
    return node.get(name, inherited)


def _clip_path(clip, ids):
    """The union of a clipPath's shapes in the referencing element's user space."""
    import pathops
    if (clip.get("clipPathUnits") or "userSpaceOnUse") != "userSpaceOnUse":
        raise _Unsupported("objectBoundingBox clip")
    base = _transform(clip.get("transform"))
    builder = pathops.OpBuilder(fix_winding=True)
    count = 0
    for child in clip.iter():
        if child is clip or _local(child.tag) not in _LEAVES:
            continue
        if child.get("clip-path"):
            raise _Unsupported("clipped clip shape")
        d, extra = _shape_d(child, ids)
        path = _path_from_d(d)
        if _style(child, "clip-rule", "nonzero") == "evenodd":
            path.fillType = pathops.FillType.EVEN_ODD
        a, b, c, d2, e, f = _multiply(_multiply(base, _transform(child.get("transform"))), extra)
        builder.add(path.transform(a, b, c, d2, e, f), pathops.PathOp.UNION)
        count += 1
    if not count:
        raise _Unsupported("empty clip")
    return builder.resolve()


_PAINT = ("fill", "stroke", "stroke-width", "fill-rule", "stroke-linecap", "stroke-linejoin",
          "stroke-miterlimit", "stroke-dasharray", "fill-opacity", "stroke-opacity")


def _leaves(node, matrix, inherited):
    """Drawn leaves under `node` (node included), each with the transform
    from its coordinates to node's user space and its effective paint."""
    tag = _local(node.tag)
    if tag in _UNSUPPORTED or node.get("style"):
        raise _Unsupported(tag)
    paint = {key: _style(node, key, inherited.get(key)) for key in _PAINT}
    if tag in _LEAVES:
        yield node, matrix, paint
    elif tag in _CONTAINERS:
        for child in list(node):
            if _local(child.tag) in {"defs", "title", "desc", "metadata", "style"}:
                continue
            yield from _leaves(child, _multiply(matrix, _transform(child.get("transform"))), paint)
    else:
        raise _Unsupported(tag)


def _plan(element, clip, ids, ancestors):
    """For each leaf under `element`, its parts inside `clip`: a list of
    (leaf, transform for the new paths, [(kind, geometry, paint)]), all in
    element's user space. Raises _Unsupported before anything changes if
    any leaf cannot be cut."""
    import pathops
    inherited = {}
    for ancestor in ancestors:
        inherited = {key: _style(ancestor, key, inherited.get(key)) for key in _PAINT}
    plans = []
    for leaf, matrix, paint in _leaves(element, IDENTITY, inherited):
        if paint.get("stroke-dasharray") not in (None, "none", ""):
            raise _Unsupported("dashed stroke")
        d, extra = _shape_d(leaf, ids)
        to_element = _multiply(matrix, extra)
        geometry = _path_from_d(d)
        if paint.get("fill-rule") == "evenodd":
            geometry.fillType = pathops.FillType.EVEN_ODD
        parts = []
        if (paint.get("fill") or "#000000").strip() != "none" and _local(leaf.tag) not in ("line", "polyline"):
            parts.append(("fill", pathops.op(geometry.transform(*to_element), clip, pathops.PathOp.INTERSECTION)))
        width = _float(paint.get("stroke-width"), 1.0)
        if (paint.get("stroke") or "none").strip() != "none" and width > 0:
            outline = pathops.Path()
            outline.addPath(geometry)
            caps = {"round": pathops.LineCap.ROUND_CAP, "square": pathops.LineCap.SQUARE_CAP}
            joins = {"round": pathops.LineJoin.ROUND_JOIN, "bevel": pathops.LineJoin.BEVEL_JOIN}
            outline.stroke(width, caps.get(paint.get("stroke-linecap"), pathops.LineCap.BUTT_CAP),
                           joins.get(paint.get("stroke-linejoin"), pathops.LineJoin.MITER_JOIN),
                           _float(paint.get("stroke-miterlimit"), 4.0))
            parts.append(("stroke", pathops.op(outline.transform(*to_element), clip, pathops.PathOp.INTERSECTION)))
        if leaf is element:
            # A clipped leaf: its parent maps element space by its own transform.
            placement = _transform(leaf.get("transform"))
        else:
            # From the leaf's parent to element space is matrix without the
            # leaf's own transform; new paths there undo that.
            placement = _invert(_multiply(matrix, _invert(_transform(leaf.get("transform")))))
        plans.append((leaf, placement, [(kind, geometry_part, paint) for kind, geometry_part in parts]))
    return plans


_SHAPE_ATTRIBUTES = {"d", "x", "y", "width", "height", "r", "rx", "ry", "cx", "cy", "points", "x1", "y1", "x2",
                     "y2", "href", "clip-path", "transform", "id"}


def _parts(leaf, placement, parts):
    elements = []
    for kind, geometry, paint in parts:
        d = _d_from_path(geometry)
        if not d:
            continue
        new = ElementTree.Element(f"{{{SVG_NS}}}path")
        for key, value in leaf.attrib.items():
            if _local(key) not in _SHAPE_ATTRIBUTES:
                new.set(key, value)
        if kind == "stroke":
            # The outline of a stroke is filled with the stroke's paint.
            for key in ("stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-miterlimit",
                        "stroke-opacity", "fill-opacity", "fill-rule"):
                new.attrib.pop(key, None)
            new.set("fill", paint.get("stroke") or "#000000")
            if paint.get("stroke-opacity") is not None:
                new.set("fill-opacity", paint["stroke-opacity"])
        new.set("stroke", "none")
        new.set("d", d)
        if placement != IDENTITY:
            new.set("transform", "matrix(%s)" % " ".join(f"{v:.6g}" for v in placement))
        elements.append(new)
    return elements


def flatten(svg_bytes):
    """svg_bytes with clip paths applied to the geometry where possible."""
    try:
        import pathops  # noqa: F401
    except ImportError:
        return svg_bytes
    ElementTree.register_namespace("", SVG_NS)
    ElementTree.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    try:
        root = ElementTree.fromstring(svg_bytes)
    except ElementTree.ParseError:
        return svg_bytes
    ids = {node.get("id"): node for node in root.iter() if node.get("id")}
    clip_ids = {i for i, node in ids.items() if _local(node.tag) == "clipPath"}
    clipped = [node for node in root.iter() if node.get("clip-path")]
    changed = False
    # Innermost first, so an outer clip cuts what an inner one already cut.
    for element in reversed(clipped):
        parent = {child: node for node in root.iter() for child in node}
        if element not in parent or any(_local(a.tag) in ("defs", "clipPath", "mask", "pattern", "symbol")
                                         for a in _ancestors(element, parent)):
            continue
        reference = re.match(r"url\(\s*#([^)\s]+)\s*\)", element.get("clip-path", ""))
        if not reference or reference.group(1) not in clip_ids:
            continue
        try:
            clip = _clip_path(ids[reference.group(1)], ids)
            plans = _plan(element, clip, ids, list(reversed(_ancestors(element, parent))))
        except Exception:
            continue  # left clipped: correct in browsers, as before
        for leaf, placement, parts in plans:
            holder = parent[leaf]
            index = list(holder).index(leaf)
            holder.remove(leaf)
            for offset, new in enumerate(_parts(leaf, placement, parts)):
                holder.insert(index + offset, new)
        if element in parent and element.get("clip-path"):
            element.attrib.pop("clip-path")
        changed = True
    if not changed:
        return svg_bytes
    return ElementTree.tostring(root, encoding="unicode").encode("utf-8")


def _ancestors(node, parent):
    chain = []
    while node in parent:
        node = parent[node]
        chain.append(node)
    return chain
