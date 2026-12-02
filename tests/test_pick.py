"""Check scoring, cropping and the in-generation repair."""
import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import comfy_runner
import pick

NS = 'xmlns="http://www.w3.org/2000/svg"'
HEAD = f'<svg {NS} viewBox="0 0 1024 1024">\n'
RED_DISC = f'{HEAD}<circle cx="512" cy="512" r="300" fill="#f00"/></svg>'
BLUE_DISC = RED_DISC.replace("#f00", "#00f")
EMPTY = f'{HEAD}</svg>'
# A red square on the left and a blue one on the right, on the 1024 canvas.
RED_SQUARE = '<rect x="100" y="400" width="300" height="300" fill="#f00"/>'
BLUE_SQUARE = 'x="624" y="400" width="300" height="300"'


def red_disc_image():
    image = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(image).ellipse((106, 106, 406, 406), fill="red")
    return image


def two_squares_image():
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 200, 199, 349), fill="red")
    draw.rectangle((312, 200, 461, 349), fill="blue")
    return image


class ScoreTests(unittest.TestCase):
    def test_faithful_drawing_scores_best(self):
        image = red_disc_image()
        scores = [pick.score(image, svg.encode()) for svg in (RED_DISC, BLUE_DISC, EMPTY)]
        self.assertLess(scores[0], 0.03)
        self.assertGreater(min(scores[1:]), 0.1)

    def test_unrenderable_svg_scores_as_failed(self):
        self.assertEqual(pick.score(red_disc_image(), b"<svg"), pick.FAILED)

    def test_wide_image_is_compared_only_inside_its_letterbox(self):
        wide = Image.new("RGB", (400, 100), "red")
        band = f'{HEAD}<rect y="384" width="1024" height="256" fill="#f00"/></svg>'
        self.assertLess(pick.score(wide, band.encode()), 0.03)


class CropTests(unittest.TestCase):
    def test_wide_and_tall_sources_trim_the_square_canvas(self):
        svg = f'<svg {NS} width="1024" height="1024" viewBox="0 0 1024 1024"><path d="M0 0H9"/></svg>'.encode()
        wide = ElementTree.fromstring(pick.crop_to_aspect(svg, 400, 100))
        self.assertEqual(wide.get("viewBox"), "0 384 1024 256")
        self.assertEqual((wide.get("width"), wide.get("height")), ("1024", "256"))
        tall = ElementTree.fromstring(pick.crop_to_aspect(svg, 100, 200))
        self.assertEqual(tall.get("viewBox"), "256 0 512 1024")
        self.assertEqual(len(tall), 1)

    def test_square_or_unusual_canvases_are_unchanged(self):
        square = RED_DISC.encode()
        self.assertEqual(pick.crop_to_aspect(square, 300, 300), square)
        odd = f'<svg {NS} viewBox="0 0 800 600"/>'.encode()
        self.assertEqual(pick.crop_to_aspect(odd, 400, 100), odd)


class RegionTests(unittest.TestCase):
    def test_missing_square_is_found_with_its_colour_and_corner(self):
        svg = f"{HEAD}{RED_SQUARE}\n</svg>"
        regions = pick.problem_regions(two_squares_image(), svg.encode())
        self.assertEqual(len(regions), 1)
        region = regions[0]
        self.assertEqual(region.colour, "#0000ff")
        x, y = pick.canvas_point(svg, *region.anchors[0])
        self.assertLess(abs(x - 624), 16)
        self.assertLess(abs(y - 400), 16)
        self.assertGreater(region.potential, 0.05)

    def test_complete_drawing_has_no_regions(self):
        svg = f'{HEAD}{RED_SQUARE}<rect {BLUE_SQUARE} fill="#00f"/>\n</svg>'
        self.assertEqual(pick.problem_regions(two_squares_image(), svg.encode()), [])

    def test_fill_options_and_defined_shapes_come_from_the_drawing(self):
        svg = (f'{HEAD}<defs><linearGradient id="glow"/><rect id="b" {BLUE_SQUARE}/>'
               f'<g id="group"/></defs>{RED_SQUARE}<path fill="#123" d="M0 0"/></svg>')
        region = pick.problem_regions(two_squares_image(), svg.encode())[0]
        options = pick.fill_options(svg, None, region)
        self.assertEqual(options[0], "#0000ff")
        self.assertIn("url(#glow)", options)
        self.assertIn("#123", options)
        self.assertEqual(pick.defined_shapes(svg), ["b", "group"])
        self.assertGreater(pick.shape_overlap(two_squares_image(), svg, "b", region), 0.8)
        self.assertEqual(pick.shape_overlap(two_squares_image(), svg, "missing", region), 0.0)


class ZoomTests(unittest.TestCase):
    def test_overlay_scores_like_a_full_render(self):
        body = f'{HEAD}<defs><linearGradient id="g"><stop stop-color="#00f"/></linearGradient></defs>{RED_SQUARE}\n'
        piece = f'<rect {BLUE_SQUARE} fill="url(#g)"/>'
        overlay = pick.Overlay(two_squares_image(), body)
        full = pick.score(two_squares_image(), (body + piece + "</svg>").encode())
        self.assertAlmostEqual(overlay.score(piece), full, places=3)
        self.assertLess(overlay.score(piece), 0.01)

    def test_small_regions_and_sources_do_not_zoom(self):
        svg = f"{HEAD}{RED_SQUARE}\n</svg>"
        region = pick.problem_regions(two_squares_image(), svg.encode())[0]
        window = pick.zoom_window(two_squares_image(), region)
        self.assertIsNotNone(window)
        x0, y0, x1, y1 = window
        self.assertTrue(x0 < 312 and y0 < 200 and x1 > 461 and y1 > 349)
        tiny = two_squares_image().resize((64, 64))
        region = pick.problem_regions(tiny, svg.encode())[0]
        self.assertIsNone(pick.zoom_window(tiny, region))

    def test_zoomed_drawing_lands_on_its_window(self):
        image = two_squares_image()
        window = (262, 150, 512, 400)
        # What the model would draw for that crop: the blue square on white,
        # on the crop's own 1024 canvas (crop px x 1024 / 250).
        crop_svg = (f'{HEAD}<defs><linearGradient id="g"><stop stop-color="#00f"/></linearGradient></defs>'
                    '<rect width="1024" height="1024" fill="#fff"/>'
                    '<rect x="205" y="205" width="614" height="614" fill="url(#g)"/></svg>')
        body = f"{HEAD}<defs><linearGradient id=\"g\"><stop stop-color=\"#f00\"/></linearGradient></defs>{RED_SQUARE}\n"
        piece = pick.place_drawing(body, image, window, crop_svg, "z0")
        self.assertIn('url(#z0-g)', piece)
        self.assertLess(pick.score(image, (body + piece + "</svg>").encode()), 0.01)


class PathEndTests(unittest.TestCase):
    def test_path_end(self):
        self.assertIsNone(comfy_runner._path_end("H9V8"))
        self.assertTrue(comfy_runner._path_end('H9Z"/>'))
        self.assertFalse(comfy_runner._path_end('Z">'))

    def test_repair_is_skipped_without_the_renderer(self):
        from unittest.mock import patch
        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(comfy_runner._can_render())
        self.assertTrue(comfy_runner._can_render())


class ShapeSelectionTests(unittest.TestCase):
    def test_only_helpful_shapes_inside_the_focus_are_taken(self):
        image = two_squares_image()
        body = f"{HEAD}{RED_SQUARE}\n"
        window = (262, 150, 512, 400)
        # On the crop's own canvas (crop px x 1024 / 250): the missing blue
        # square, a wrong green dot inside the focus, and a blue bar reaching
        # far outside it.
        crop_svg = (f'{HEAD}<g fill="#00f"><rect x="205" y="205" width="614" height="614"/></g>'
                    '<circle cx="512" cy="100" r="40" fill="#0f0"/>'
                    '<rect x="0" y="980" width="1024" height="44" fill="#00f"/></svg>')
        piece = pick.place_drawing(body, image, window, crop_svg, "z0", focus=(300, 190, 475, 360))
        self.assertIn('<g fill="#00f"><rect', piece)
        self.assertNotIn("<circle", piece)
        self.assertEqual(piece.count("<rect"), 1)
        self.assertLess(pick.score(image, (body + piece + "</svg>").encode()), 0.01)

    def test_nothing_is_placed_when_no_shape_helps(self):
        image = two_squares_image()
        body = f'{HEAD}{RED_SQUARE}<rect {BLUE_SQUARE} fill="#00f"/>\n'
        crop_svg = f'{HEAD}<circle cx="512" cy="512" r="300" fill="#0f0"/></svg>'
        self.assertIsNone(pick.place_drawing(body, image, (262, 150, 512, 400), crop_svg, "z0"))


class FakeSession:
    """Stands in for the model: scripted answers to continue_until()."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.fed = []

    def mark(self):
        return len(self.fed)

    def rewind(self, mark):
        del self.fed[mark:]

    def feed_text(self, text):
        self.fed.append(text)

    def continue_until(self, done, limit):
        text = self.answers.pop(0) if self.answers else None
        if text is None:
            return None
        return text if done(text) else None


class RepairTests(unittest.TestCase):
    def repair(self, body, answers, zoom=None):
        streamed = []
        session = FakeSession(answers)
        result = comfy_runner._Repair(session, two_squares_image(), body, streamed.append, zoom).run()
        return result, session, streamed

    def test_zoomed_drawing_repairs_a_large_missing_area(self):
        body = f"{HEAD}{RED_SQUARE}\n"
        crops = []
        region = pick.problem_regions(two_squares_image(), (body + "</svg>").encode())[0]
        window = pick.zoom_window(two_squares_image(), region)

        def draw_crop(crop):
            crops.append(crop.size)
            w, h = crop.size
            side = max(w, h)
            unit = 1024 / side
            x = (312 - window[0] + (side - w) / 2) * unit
            y = (200 - window[1] + (side - h) / 2) * unit
            return (f'{HEAD}<rect width="1024" height="1024" fill="#fff"/>'
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{150 * unit:.1f}" height="{150 * unit:.1f}" fill="#00f"/></svg>')

        result, session, _ = self.repair(body, [None] * 40, draw_crop)
        self.assertEqual(crops, [(window[2] - window[0], window[3] - window[1])])
        self.assertIn('<g id="usvg-zoom0"', result)
        self.assertLess(pick.score(two_squares_image(), (result + "</svg>").encode()), 0.02)

    def test_unused_defined_shape_is_drawn_with_the_image_colour(self):
        body = f'{HEAD}<defs><rect id="b" {BLUE_SQUARE}/></defs>\n{RED_SQUARE}\n'
        result, session, streamed = self.repair(body, [])
        self.assertTrue(result.endswith('  <use href="#b" fill="#0000ff"/>\n'))
        self.assertEqual(session.fed, [result[len(body):]])
        self.assertEqual("".join(streamed), result[len(body):])

    def test_model_traces_a_missing_shape_from_its_corner(self):
        body = f"{HEAD}{RED_SQUARE}\n"
        answers = ['#00f"', 'H924V700H624Z"/>'] + [None] * 40
        result, session, _ = self.repair(body, answers)
        added = result[len(body):]
        self.assertRegex(added, r'^  <path fill="#[0-9a-f]+" d="M6\d\d [34]\d\dH924V700H624Z"/>\n$')
        self.assertEqual(session.fed, [added])
        self.assertLess(pick.score(two_squares_image(), (result + "</svg>").encode()), 0.02)

    def test_a_shape_that_does_not_help_is_taken_back(self):
        body = f"{HEAD}{RED_SQUARE}\n"
        # The model traces a speck far from the missing square.
        answers = ['#00f"', 'H11V11H10Z"/>'] * 4 + [None] * 40
        result, session, streamed = self.repair(body, answers)
        self.assertEqual(result, body)
        self.assertEqual(session.fed, [])
        self.assertEqual(streamed, [])


if __name__ == "__main__":
    unittest.main()
