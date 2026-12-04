"""Check fitting the drawing's colours and group positions to the image."""
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pick
import polish

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">\n'


def blue_square_image(left=312):
    image = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(image).rectangle((left, 200, left + 149, 349), fill="#1040c0")
    return image


class ColourTests(unittest.TestCase):
    def test_a_wrong_flat_fill_moves_toward_the_image(self):
        image = blue_square_image()
        body = f'{HEAD}<g fill="#30a030"><rect x="624" y="400" width="300" height="300"/></g>\n'
        fitted = polish.apply(body, polish.colour_edits(image, body))
        self.assertIn('fill="#', fitted[fitted.index("<rect"):])
        self.assertLess(pick.score(image, (fitted + "</svg>").encode()), pick.score(image, (body + "</svg>").encode()))

    def test_a_right_fill_is_left_alone(self):
        image = blue_square_image()
        body = f'{HEAD}<rect x="624" y="400" width="300" height="300" fill="#1040c0"/>\n'
        self.assertEqual(polish.colour_edits(image, body), [])

    def test_gradient_stops_are_fitted(self):
        image = blue_square_image()
        body = (f'{HEAD}<defs><linearGradient id="g"><stop offset="0" stop-color="#ff0000"/>'
                '<stop offset="1" stop-color="#ff8800"/></linearGradient></defs>\n'
                '<rect x="624" y="400" width="300" height="300" fill="url(#g)"/>\n')
        fitted = polish.apply(body, polish.colour_edits(image, body))
        self.assertNotIn('stop-color="#ff0000"', fitted)
        self.assertLess(pick.score(image, (fitted + "</svg>").encode()), pick.score(image, (body + "</svg>").encode()))


class LineTests(unittest.TestCase):
    def test_a_pale_line_takes_the_ink_colour(self):
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).line((150, 100, 150, 400), fill="#202020", width=6)
        body = f'{HEAD}<path d="M300 200V800" fill="none" stroke="#c0c0c0" stroke-width="12"/>\n'
        fitted = polish.apply(body, polish.colour_edits(image, body))
        self.assertNotIn('stroke="#c0c0c0"', fitted)
        self.assertLess(pick.score(image, (fitted + "</svg>").encode()), pick.score(image, (body + "</svg>").encode()))

    def test_stroke_widths_scale_and_default_widths_are_set(self):
        body = (f'{HEAD}<g stroke-width="2"><path d="M0 0L9 9" fill="none" stroke="#000"/></g>\n'
                '<path d="M5 5L9 9" fill="none" stroke="#000"/>\n<rect width="4" height="4"/>\n')
        scaled = polish.apply(body, polish.stroke_weight_edits(body, 1.5))
        self.assertIn('<g stroke-width="3">', scaled)
        self.assertIn('<path d="M5 5L9 9" fill="none" stroke="#000" stroke-width="1.5"/>', scaled)
        self.assertIn('<rect width="4" height="4"/>', scaled)


class GeometryTests(unittest.TestCase):
    def test_an_offset_group_is_moved_onto_the_image(self):
        image = blue_square_image()
        # The group is drawn 16 units (8 px) right of the image's square.
        body = f'{HEAD}<g id="square"><rect x="640" y="400" width="300" height="300" fill="#1040c0"/></g>\n'
        judge = pick.Removal(image, body + "</svg>")
        moves = polish.group_moves(image, body, judge, 0.0003)
        self.assertEqual(len(moves), 1)
        moved = polish.apply(body, moves)
        self.assertIn('transform="translate(-', moved)
        self.assertLess(pick.score(image, (moved + "</svg>").encode()), pick.score(image, (body + "</svg>").encode()))

    def test_a_group_in_place_stays(self):
        image = blue_square_image()
        body = f'{HEAD}<g><rect x="624" y="400" width="300" height="300" fill="#1040c0"/></g>\n'
        self.assertEqual(polish.group_moves(image, body, pick.Removal(image, body + "</svg>"), 0.0003), [])


if __name__ == "__main__":
    unittest.main()
