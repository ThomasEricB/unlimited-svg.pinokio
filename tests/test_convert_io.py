"""Check how images are read."""
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from PIL import Image

import convert


class InputOutputTests(unittest.TestCase):
    def test_sixteen_bit_grayscale_keeps_its_tones(self):
        source = Image.new("I;16", (5, 1))
        source.putdata([0, 255, 16384, 32768, 65535])
        data = io.BytesIO()
        source.save(data, "PNG", transparency=32768)
        image = convert.read_image(data.getvalue())
        self.assertEqual([pixel[0] for pixel in image.get_flattened_data()], [0, 1, 64, 255, 255])


if __name__ == "__main__":
    unittest.main()
