"""An image's transparent parts stay transparent in its drawing.

The model sees a transparent image composited on white, so it draws the
transparent parts as white paper, and the repairs, which compare with
the same white, keep and even add white there. Once the drawing is
done, it is clipped to the image's opaque parts: the outline of its
alpha, traced and smoothed so the cut runs as clean slopes rather than
pixel steps. Flattening then cuts the shapes themselves to it.
"""

import re

import numpy as np
from PIL import Image

import patch
import pick

# Alpha (0-255) from which a pixel is part of the picture.
OPAQUE = 128
# The alpha is traced at this many times the image's size (up to SIDE
# pixels), then its outline is smoothed by SMOOTH source pixels.
SCALE = 4
SIDE = 2048
SMOOTH = 0.35
ID = "usvg-alpha"


def outline(channel, view):
    """Path data covering the opaque part of `channel` in the user units
    of a drawing whose viewBox `view` shows the image fitted and centred."""
    from scipy import ndimage
    w, h = channel.size
    scale = max(1, min(SCALE, SIDE // max(w, h)))
    values = np.asarray(channel.resize((w * scale, h * scale), Image.Resampling.BILINEAR), dtype=np.float32)
    values = ndimage.gaussian_filter(values, scale / 2)
    mask = values >= OPAQUE
    vx, vy, vw, vh = view
    unit = min(vw / w, vh / h)
    ox, oy = vx + (vw - w * unit) / 2, vy + (vh - h * unit) / 2
    parts = []
    for loop in patch._loops(mask):
        points = patch._simplified(loop, SMOOTH * scale)
        if len(points) < 3:
            continue
        xs = ox + points[:, 0] / scale * unit
        ys = oy + points[:, 1] / scale * unit
        parts.append("M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in zip(xs, ys)) + "Z")
    return "".join(parts)


def cut(svg, channel):
    """The SVG bytes clipped to the opaque part of `channel`; unchanged
    when nothing is transparent or nothing is opaque."""
    if channel is None:
        return svg
    low, high = channel.getextrema()
    if low >= OPAQUE or high < OPAQUE:
        return svg
    text = svg.decode("utf-8")
    opening = re.search(r"<svg\b[^>]*>", text)
    close = text.rfind("</svg>")
    if opening is None or close < opening.end():
        return svg
    data = outline(channel, pick.view_box(text))
    if not data:
        return svg
    clip = (f'<defs><clipPath id="{ID}" clipPathUnits="userSpaceOnUse">'
            f'<path clip-rule="evenodd" d="{data}"/></clipPath></defs>'
            f'<g clip-path="url(#{ID})">')
    return (text[:opening.end()] + clip + text[opening.end():close] + "</g>" + text[close:]).encode("utf-8")
