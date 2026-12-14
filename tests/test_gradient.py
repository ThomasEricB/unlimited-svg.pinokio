"""Check the gradient pass and repair without a GPU."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import gradient
import pick

NS = 'xmlns="http://www.w3.org/2000/svg"'
PINK, YELLOW = np.array([255, 40, 140]), np.array([255, 210, 0])


def fading_letter():
    """A 600 x 400 image: a block fading from pink at its top to yellow at
    its bottom, on white."""
    pixels = np.full((400, 600, 3), 255.0)
    t = np.linspace(0, 1, 300)[:, None, None]
    pixels[50:350, 100:500] = PINK * (1 - t) + YELLOW * t
    return Image.fromarray(pixels.astype(np.uint8))


def block(paint):
    """The block as one shape in a transformed group, on the square canvas
    (the image sits 170.7 units down, 1.7067 units a pixel)."""
    unit, top = 1024 / 600, (1024 - 400 * 1024 / 600) / 2
    x, y, w, h = 100 * unit, top + 50 * unit, 400 * unit, 300 * unit
    # translate(10 0) scale(0.5): the path is written in doubled units.
    return (f'<svg {NS} viewBox="0 0 1024 1024"><rect width="1024" height="1024" fill="#fff"/>'
            f'<g transform="translate(10 0) scale(0.5)"><path d="M{(x - 10) * 2} {y * 2}h{w * 2}v{h * 2}'
            f'h{-w * 2}z" {paint}/></g></svg>')


class GradientTests(unittest.TestCase):
    def test_a_flat_fill_becomes_the_gradient_the_image_shows(self):
        image = fading_letter()
        svg = block('fill="#ff7070"')
        fitted, changed = gradient.fit(svg, image)
        self.assertEqual(changed, 1)
        self.assertIn("linearGradient", fitted)
        self.assertLess(pick.score(image, fitted.encode()), pick.score(image, svg.encode()) * 0.5)
        drawn = np.asarray(pick.render(fitted.encode(), side=600), np.float32)
        # 600 px render: the image's 400 rows sit 100 px down.
        top, bottom = drawn[100 + 60, 300], drawn[100 + 340, 300]
        self.assertLess(np.abs(top - PINK).max(), 40)
        self.assertLess(np.abs(bottom - YELLOW).max(), 40)

    def test_a_right_fill_is_left_alone(self):
        image = Image.new("RGB", (600, 400), (255, 255, 255))
        image.paste((40, 90, 200), (100, 50, 500, 350))
        svg = block('fill="#285ac8"')
        self.assertEqual(gradient.fit(svg, image), (svg, 0))

    def test_a_pattern_fill_such_as_hatching_stays(self):
        svg = block('fill="url(#hatch)"').replace(
            "<rect", '<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse">'
                     '<path d="M0 0L8 8" stroke="#000"/></pattern></defs><rect')
        self.assertEqual(gradient.fit(svg, fading_letter())[1], 0)

    def test_a_stroke_is_fitted_too(self):
        # The image fades everywhere, under the whole stroke.
        t = np.linspace(0, 1, 400)[:, None, None]
        image = Image.fromarray((PINK * (1 - t) + YELLOW * t + np.zeros((1, 600, 1))).astype(np.uint8))
        svg = block('fill="none" stroke="#ff7070" stroke-width="60"')
        fitted, changed = gradient.fit(svg, image)
        # The white backdrop seen inside the outline is fitted as well.
        self.assertGreaterEqual(changed, 1)
        self.assertRegex(fitted, r'stroke="url\(#')

    def test_no_gradient_across_an_edge(self):
        # The shape covers a white letter and the navy outline beside it:
        # it takes the letter's white, not a white-to-navy smear.
        pixels = np.full((400, 600, 3), 255.0)
        pixels[50:350, 100:500] = (250, 252, 255)
        pixels[50:350, 400:500] = (10, 20, 50)
        image = Image.fromarray(pixels.astype(np.uint8))
        fitted, _ = gradient.fit(block('fill="#c0c0c0"'), image)
        self.assertNotIn("linearGradient", fitted)
        drawn = np.asarray(pick.render(fitted.encode(), side=600), np.float32)
        self.assertGreater(drawn[100 + 150, 200].min(), 235)

    def test_a_shape_over_fine_texture_takes_its_average_colour(self):
        # Dark slate circuitry: thin light lines on near black, which no
        # fill matches pixel by pixel; black reads as a hole, the average
        # as the texture seen from afar.
        pixels = np.full((400, 600, 3), 255.0)
        lines = np.zeros((300, 400), bool)
        # Two-pixel lines every eight: most pixels are dark, so one colour
        # "explains" most of them, but the dark is not what is seen.
        for offset in (0, 1):
            lines[offset::8, :] = lines[:, offset::8] = True
        pixels[50:350, 100:500] = np.where(lines[..., None], (120, 150, 170), (25, 35, 45))
        image = Image.fromarray(pixels.astype(np.uint8))
        svg = block('fill="#000000"')
        fitted, changed = gradient.fit(svg, image)
        self.assertEqual(changed, 1)
        self.assertNotIn("linearGradient", fitted)
        drawn = np.asarray(pick.render(fitted.encode(), side=600), np.float32)
        average = pixels[50:350, 100:500].reshape(-1, 3).mean(axis=0)
        self.assertLess(np.abs(drawn[100 + 150, 300] - average).max(), 12)

    def test_a_shape_across_two_regions_is_not_averaged(self):
        # Half white letter, half navy outline: an edge, not a texture.
        pixels = np.full((400, 600, 3), 255.0)
        pixels[50:350, 300:500] = (10, 20, 50)
        image = Image.fromarray(pixels.astype(np.uint8))
        self.assertEqual(gradient.fit(block('fill="#000000"'), image)[1], 0)

    def test_see_through_shading_is_left_alone(self):
        svg = block('fill="#ff7070" fill-opacity="0.5"')
        self.assertEqual(gradient.fit(svg, fading_letter())[1], 0)

    def test_unreadable_svg_is_returned_as_it_is(self):
        self.assertEqual(gradient.fit("<svg><path", fading_letter()), ("<svg><path", 0))


if __name__ == "__main__":
    unittest.main()
