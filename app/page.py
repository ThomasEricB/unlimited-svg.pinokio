"""Clean a photographed or scanned page of ink before it is drawn.

A drawing on paper reaches the converter with the paper in it: a tint, a
grain, and often a shadow across a corner. The model then spends its
drawing on the paper, a gradient and a texture, and leaves out the ink, so
clouds, ears and whole limbs go missing. A page is flattened the way a
scanner app does it: each pixel is divided by the brightness of the paper
around it, which takes out shadows and tints, and tones near the paper's
are set to white, which takes out the grain. The ink, its grey shades and
any colour in it stay.

Only pages are cleaned. A photo or a coloured illustration has no paper
behind it, and dividing it by its own brightest tones would bleach it.
"""
import numpy as np
from PIL import Image

# Size the paper's brightness is estimated at, and the neighbourhood, as a
# share of that size, in which some paper shows between strokes.
SIDE = 512
PAPER_REACH = 0.04
# A page: after flattening, at least this share is paper (near white) and
# what is not paper is mostly dark ink: little colour, and not mid-grey fills.
PAPER_SHARE = 0.45
PAPER_TONE = 0.82
MAX_CHROMA = 0.12
# Tones from INK (and darker) to PAPER_TONE (and lighter) map to black to white.
INK = 0.12
# Ink is strokes: eroded by STROKE (a share of the longer side, at SIDE),
# at most SOLID_SHARE of what is not paper is left. A photo's dark coat or a
# logo's solid banner is left whole.
STROKE = 0.006
SOLID_SHARE = 0.35
# A shadow falling over the page from its edge is wider than the paper's
# reach, so flattening leaves it dark: a dark area touching the edge that is
# mostly solid (SHADOW_SOLID of it survives the erosion) is paper in shadow,
# with SHADOW_FRINGE of its surroundings, where its dithered rim lies.
SHADOW_FRINGE = 0.02
# Specks smaller than this share of the longer side (squared) are grain.
SPECK = 0.002


def _paper(image):
    """The paper's brightness around each pixel, 0-1, at the image's size."""
    from scipy import ndimage
    w, h = image.size
    scale = SIDE / max(w, h)
    small = image.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                        Image.Resampling.BOX)
    bright = np.asarray(small, dtype=np.float32).max(axis=2) / 255.0
    reach = max(3, int(PAPER_REACH * SIDE))
    paper = ndimage.grey_closing(bright, size=(reach, reach), mode="nearest")
    paper = ndimage.gaussian_filter(paper, reach / 2, mode="nearest")
    return np.asarray(Image.fromarray(paper).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)


def _solid_share(ink):
    """Share of `ink` left after eroding away strokes, at SIDE."""
    from scipy import ndimage
    h, w = ink.shape
    scale = SIDE / max(w, h)
    small = np.asarray(Image.fromarray(ink).resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                                   Image.Resampling.BOX)) > 0
    if not small.any():
        return 0.0
    solid = ndimage.binary_erosion(small, iterations=max(1, round(STROKE * SIDE)))
    return float(solid.sum() / small.sum())


def _edge_shadow(ink):
    """Where a shadow over the page's edge lies (with its rim), at full size; None if nowhere.

    Opening the ink removes strokes and keeps solid areas; the solid areas
    that touch the edge are shadow. Small specks around them are its dither."""
    from scipy import ndimage
    h, w = ink.shape
    scale = SIDE / max(w, h)
    small = np.asarray(Image.fromarray(ink).resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                                   Image.Resampling.BOX)) > 0
    solid = ndimage.binary_opening(small, iterations=max(1, round(STROKE * SIDE)))
    labels, count = ndimage.label(solid)
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    if not border:
        return None
    shadow = np.isin(labels, list(border))
    reach = max(1, round(SHADOW_FRINGE * SIDE))
    rim = ndimage.binary_dilation(shadow, iterations=reach)
    specks, number = ndimage.label(small & ~shadow)
    sizes = ndimage.sum(np.ones_like(small), specks, index=np.arange(number + 1))
    shadow |= rim & small & (sizes < reach * reach)[specks] & (specks > 0)
    shadow = ndimage.binary_dilation(shadow, iterations=1)
    return np.asarray(Image.fromarray(shadow).resize((w, h), Image.Resampling.NEAREST)) > 0


def _specks(dark):
    """Isolated dark specks of paper grain: components smaller than SPECK of
    the longer side squared."""
    from scipy import ndimage
    labels, count = ndimage.label(dark)
    if not count:
        return np.zeros_like(dark)
    least = (SPECK * max(dark.shape)) ** 2
    sizes = ndimage.sum(np.ones(dark.shape, np.uint8), labels, index=np.arange(count + 1))
    return (sizes < least)[labels] & (labels > 0)


def clean(image):
    """The page with its paper made white, or None when `image` is not a page."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    flat = np.clip(rgb / np.maximum(_paper(image), 0.05)[..., None], 0.0, 1.0)
    tone = flat.mean(axis=2)
    paper = tone >= PAPER_TONE
    chroma = flat.max(axis=2) - flat.min(axis=2)
    if paper.mean() < PAPER_SHARE or float(chroma[~paper].mean() if (~paper).any() else 0.0) > MAX_CHROMA:
        return None
    if _solid_share(~paper) > SOLID_SHARE:
        return None
    shadow = _edge_shadow(~paper)
    if shadow is not None:
        tone = np.where(shadow, 1.0, tone)
        flat[shadow] = 1.0
    grain = _specks(tone < PAPER_TONE)
    tone = np.where(grain, 1.0, tone)
    flat[grain] = 1.0
    # Stretch the tones so paper grain is white and ink keeps its shades;
    # the colour of each pixel is scaled with its tone.
    wanted = np.clip((tone - INK) / (PAPER_TONE - INK), 0.0, 1.0)
    flat = np.clip(flat * (wanted / np.maximum(tone, 1e-3))[..., None], 0.0, 1.0)
    flat[wanted >= 1.0] = 1.0
    return Image.fromarray((flat * 255.0).round().astype(np.uint8))
