"""Check that cutting shapes to their clip paths leaves the drawing unchanged."""
import sys
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import flatten

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">'


def pixels(svg):
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_string=svg if isinstance(svg, str) else svg.decode(), width=200,
                                background="#ffffff")
    return np.asarray(Image.open(BytesIO(bytes(png))).convert("RGB"), dtype=np.float32)


class FlattenTests(unittest.TestCase):
    def assertSameDrawing(self, svg):
        flat = flatten.flatten(svg.encode())
        self.assertNotIn(b"clip-path", flat)
        difference = np.abs(pixels(svg) - pixels(flat)).max(axis=2)
        # Anti-aliased edges may differ by a little.
        self.assertLess((difference > 60).mean(), 0.003, flat.decode())
        return flat.decode()

    def test_a_clipped_group_of_fills_and_strokes(self):
        self.assertSameDrawing(
            f'{HEAD}<defs><clipPath id="c"><circle cx="100" cy="100" r="60"/></clipPath></defs>'
            '<g clip-path="url(#c)" fill="#36c" stroke="#900" stroke-width="6">'
            '<rect x="20" y="20" width="120" height="120"/>'
            '<path d="M20 180L180 20" fill="none"/></g></svg>')

    def test_transforms_inside_and_on_the_clipped_group(self):
        self.assertSameDrawing(
            f'{HEAD}<defs><clipPath id="c"><rect x="0" y="0" width="80" height="80"/></clipPath></defs>'
            '<g transform="translate(30 30) scale(1.5)"><g clip-path="url(#c)">'
            '<g transform="rotate(20 40 40)"><rect x="10" y="10" width="90" height="40" fill="#0a0"/></g>'
            '<ellipse cx="60" cy="60" rx="40" ry="20" fill="#f80" transform="translate(5 0)"/></g></g></svg>')

    def test_a_clipped_leaf_with_its_own_transform(self):
        self.assertSameDrawing(
            f'{HEAD}<defs><clipPath id="c"><rect x="0" y="0" width="50" height="100"/></clipPath></defs>'
            '<rect x="0" y="0" width="100" height="100" fill="#c0c" clip-path="url(#c)" '
            'transform="translate(50 50)"/></svg>')

    def test_use_of_a_defined_shape(self):
        self.assertSameDrawing(
            f'{HEAD}<defs><path id="s" d="M0 0H120V120H0Z"/>'
            '<clipPath id="c"><path d="M100 10L190 190H10Z"/></clipPath></defs>'
            '<g clip-path="url(#c)"><use href="#s" x="40" y="40" fill="#123"/></g></svg>')

    def test_nested_clips(self):
        self.assertSameDrawing(
            f'{HEAD}<defs><clipPath id="a"><rect width="120" height="200"/></clipPath>'
            '<clipPath id="b"><rect y="60" width="200" height="140"/></clipPath></defs>'
            '<g clip-path="url(#a)"><g clip-path="url(#b)"><circle cx="100" cy="100" r="90" fill="#555"/></g>'
            '<rect x="10" y="10" width="40" height="40" fill="#e00"/></g></svg>')

    def test_a_gradient_in_user_units_stays_in_place(self):
        # The letter fades top to bottom inside a scaled group; cut, its
        # paths are written in the clipped group's units.
        self.assertSameDrawing(
            f'{HEAD}<defs><clipPath id="c"><rect x="0" y="0" width="200" height="120"/></clipPath>'
            '<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="100">'
            '<stop offset="0" stop-color="#f08"/><stop offset="1" stop-color="#fd0"/></linearGradient></defs>'
            '<g clip-path="url(#c)"><g transform="translate(20 10) scale(1.6)">'
            '<rect width="100" height="100" fill="url(#g)"/></g></g></svg>')

    def test_a_gradient_on_the_shape_box_stays_in_place(self):
        self.assertSameDrawing(
            f'{HEAD}<defs><clipPath id="c"><circle cx="100" cy="100" r="70"/></clipPath>'
            '<linearGradient id="g" x2="0%" y2="100%"><stop offset="0" stop-color="#f08"/>'
            '<stop offset="1" stop-color="#fd0"/></linearGradient>'
            '<radialGradient id="r"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#05a"/>'
            '</radialGradient></defs>'
            '<g clip-path="url(#c)" stroke="url(#g)" stroke-width="8">'
            '<rect x="20" y="40" width="160" height="80" fill="url(#g)"/>'
            '<circle cx="120" cy="130" r="40" fill="url(#r)" transform="translate(-10 0)"/></g></svg>')

    def test_no_seam_where_shapes_share_the_clip_edge(self):
        # Coloured letters on a black backdrop, both cut along the same
        # edge: no dark line may show along it.
        svg = (f'{HEAD}<defs><clipPath id="c"><rect x="0" y="0" width="100.4" height="200"/></clipPath></defs>'
               '<rect width="200" height="200" fill="#f80"/>'
               '<g clip-path="url(#c)"><rect width="200" height="200" fill="#000"/>'
               '<rect x="10" y="10" width="180" height="180" fill="#f80"/></g></svg>')
        flat = flatten.flatten(svg.encode())
        self.assertNotIn(b"clip-path", flat)
        column = pixels(flat)[20:180, 100]
        self.assertGreater(column.mean(axis=1).min(), pixels(svg)[20:180, 100].mean(axis=1).min() - 3)

    def test_what_cannot_be_cut_keeps_its_clip(self):
        svg = (f'{HEAD}<defs><clipPath id="c"><rect width="100" height="100"/></clipPath></defs>'
               '<g clip-path="url(#c)"><text x="10" y="50">Hi</text></g></svg>')
        self.assertIn(b'clip-path="url(#c)"', flatten.flatten(svg.encode()))


if __name__ == "__main__":
    unittest.main()
