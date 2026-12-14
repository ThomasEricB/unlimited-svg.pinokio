"""Check how images are read and model SVG text is cleaned up."""
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from PIL import Image

import convert

NS = 'xmlns="http://www.w3.org/2000/svg"'


class InputOutputTests(unittest.TestCase):
    def test_sixteen_bit_grayscale_keeps_its_tones(self):
        source = Image.new("I;16", (5, 1))
        source.putdata([0, 255, 16384, 32768, 65535])
        data = io.BytesIO()
        source.save(data, "PNG", transparency=32768)
        image = convert.read_image(data.getvalue())
        self.assertEqual([pixel[0] for pixel in image.get_flattened_data()], [0, 1, 64, 255, 255])

    def test_transparent_parts_stay_transparent(self):
        # A 200 x 100 image: an opaque disc on a transparent background.
        # The model sees white around it; the drawing is cut to the disc.
        import numpy as np
        import cutout
        import flatten
        import pick
        source = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
        from PIL import ImageDraw
        ImageDraw.Draw(source).ellipse((60, 10, 140, 90), fill=(200, 30, 30, 255))
        data = io.BytesIO()
        source.save(data, "PNG")
        image = convert.read_image(data.getvalue())
        self.assertEqual(image.getpixel((5, 5)), (255, 255, 255))
        drawn = pick.crop_to_aspect(f'<svg {NS} viewBox="0 0 1024 1024"><rect width="1024" height="1024" '
                                    'fill="#fff"/></svg>'.encode(), *image.size)
        svg = flatten.flatten(cutout.cut(drawn, image.info["alpha"]))
        alpha = np.asarray(pick.render(svg, 200, background=None))[:100, :, 3]
        wanted = np.asarray(source)[..., 3]
        self.assertLess(((alpha > 127) != (wanted > 127)).mean(), 0.01)
        # An opaque image is left as it is.
        opaque = io.BytesIO()
        Image.new("RGB", (4, 4)).save(opaque, "PNG")
        self.assertNotIn("alpha", convert.read_image(opaque.getvalue()).info)

    def test_repeated_ids_are_renamed_after_the_first(self):
        svg = (f'<svg {NS} viewBox="0 0 10 10"><defs><radialGradient id="plate"/></defs>'
               '<g id="plate" data-id="x"><rect id="plate-2" fill="url(#plate)"/></g></svg>')
        out = convert.extract_svg(svg).decode()
        self.assertIn('<radialGradient id="plate"/>', out)
        self.assertIn('<g id="plate-3" data-id="x">', out)
        self.assertIn('id="plate-2" fill="url(#plate)"', out)



class RepairTests(unittest.TestCase):
    def svg(self, inner):
        return convert.extract_svg(f'<svg {NS} viewBox="0 0 10 10">{inner}</svg>').decode()

    def test_leaked_control_markers_are_removed(self):
        self.assertIn('<rect width="1" height="1"', self.svg('<|ref|><rect width="1" height="1"/><|/ref|>'))

    def test_a_duplicate_attribute_keeps_the_first(self):
        result = self.svg('<rect width="1" width="2" height="1"/>')
        self.assertIn('width="1"', result)
        self.assertNotIn('width="2"', result)

    def test_a_bare_ampersand_is_escaped(self):
        self.assertIn("A &amp; B", self.svg("<text>A & B</text>"))

    def test_a_broken_tag_mid_file_keeps_what_follows(self):
        result = self.svg('<rect width="1" height="1"/><path d="M0 0" fill="#f00" fill="#0f0" x=1/>'
                          '<circle r="2"/>')
        self.assertIn("<rect", result)
        self.assertIn("<circle", result)

    def test_a_repair_that_leaves_nothing_drawn_fails(self):
        # An unclosed <defs> swallows the drawing; balancing the tags would
        # return a blank SVG.
        with self.assertRaises(convert.ConversionError):
            convert.extract_svg(f'<svg {NS} viewBox="0 0 10 10"><defs><rect width="1" height="1"/>'
                                '<path d="M0 0" fill="#f00" fill="#0f0"/></svg>')

    def test_a_dangling_paint_reference_finds_its_gradient(self):
        result = self.svg('<defs><linearGradient id="skinGradient"/><linearGradient id="hair"/></defs>'
                          '<rect fill="url(#skinGrad)"/><rect fill="url(#hairShine)"/><rect fill="url(#zz)"/>')
        self.assertIn('fill="url(#skinGradient)"', result)
        self.assertIn('fill="url(#hair)"', result)
        self.assertIn('fill="url(#zz)"', result)  # nothing shares it: left alone

if __name__ == "__main__":
    unittest.main()
