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

    def test_repeated_ids_are_renamed_after_the_first(self):
        svg = (f'<svg {NS} viewBox="0 0 10 10"><defs><radialGradient id="plate"/></defs>'
               '<g id="plate" data-id="x"><rect id="plate-2" fill="url(#plate)"/></g></svg>')
        out = convert.extract_svg(svg).decode()
        self.assertIn('<radialGradient id="plate"/>', out)
        self.assertIn('<g id="plate-3" data-id="x">', out)
        self.assertIn('id="plate-2" fill="url(#plate)"', out)


if __name__ == "__main__":
    unittest.main()
