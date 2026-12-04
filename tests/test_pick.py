"""Check scoring, cropping and the in-generation repair."""
import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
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


class LineDistanceTests(unittest.TestCase):
    def test_a_near_line_beats_a_far_one_and_both_beat_none(self):
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).line((150, 100, 150, 400), fill="black", width=4)

        def line_at(x):
            return f'{HEAD}<path d="M{x} 200V800" stroke="#000" stroke-width="8"/></svg>'.encode()

        # Offsets of 0, 6, 20 and 40 px.
        exact, near, far, farther = (pick.score(image, line_at(x)) for x in (300, 312, 340, 380))
        none = pick.score(image, f"{HEAD}</svg>".encode())
        self.assertLess(exact, near)
        # A line a few pixels off is clearly better than none, and the
        # further off, the worse; blurred colour and edge maps alone barely
        # tell either apart.
        self.assertLess(near, 0.75 * none)
        self.assertLess(far, farther - 0.002)


class LineArtTests(unittest.TestCase):
    def test_a_sketch_is_line_art_and_a_logo_is_not(self):
        sketch = Image.new("RGB", (500, 400), "white")
        draw = ImageDraw.Draw(sketch)
        for i in range(10):
            draw.line((30 + i * 45, 40, 90 + i * 35, 360), fill="#333333", width=3)
        style = pick.line_style(sketch)
        self.assertIsNotNone(style)
        self.assertTrue(style.colour.startswith("#3"), style.colour)
        self.assertAlmostEqual(style.width * 500, 3, delta=1.5)
        logo = Image.new("RGB", (500, 400), "white")
        ImageDraw.Draw(logo).ellipse((100, 60, 400, 340), fill="#d02020")
        self.assertIsNone(pick.line_style(logo))


class FillTests(unittest.TestCase):
    def test_a_fading_gradient_is_not_offered_as_a_fill(self):
        svg = (f'{HEAD}<defs><linearGradient id="light"><stop stop-color="#fff" stop-opacity=".5"/>'
               '</linearGradient><linearGradient id="skin"><stop stop-color="#fc9"/></linearGradient></defs>')
        region = pick.problem_regions(two_squares_image(), (f"{HEAD}{RED_SQUARE}</svg>").encode())[0]
        options = pick.fill_options(svg, "#123456", region)
        self.assertIn("url(#skin)", options)
        self.assertNotIn("url(#light)", options)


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

    def test_the_close_ups_paper_is_not_taken(self):
        image = two_squares_image()
        # A grey drawing; a light wash over the whole crop, as the model
        # draws for paper, lowers the difference but leaves a visible patch.
        body = f'{HEAD}<rect width="1024" height="1024" fill="#999"/>{RED_SQUARE}\n'
        window = (262, 150, 512, 400)
        crop_svg = (f'{HEAD}<rect width="1024" height="1024" fill="#fff" opacity=".6"/>'
                    '<rect x="205" y="205" width="614" height="614" fill="#00f"/></svg>')
        piece = pick.place_drawing(body, image, window, crop_svg, "z0")
        self.assertNotIn('opacity', piece)
        self.assertEqual(piece.count("<rect"), 1)

    def test_thin_hatching_counts_as_inside(self):
        image = two_squares_image()
        body = f"{HEAD}{RED_SQUARE}\n"
        lines = "".join(f'<path d="M{x} 205V819" stroke="#00f" stroke-width="2"/>' for x in range(205, 820, 6))
        # Two-unit strokes are far thinner than a pixel once placed.
        share, _ = pick.share_inside(image, body, f'<g transform="{pick.placement(body, image, (262, 150, 512, 400))}">'
                                      f'{lines}</g>', (262, 150, 512, 400))
        self.assertGreater(share, 0.9)

    def test_a_sparse_hatch_pattern_gets_the_images_tone_underneath(self):
        # A dark shadow in the image; the model draws it as thin lines far apart.
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).rectangle((312, 200, 461, 349), fill="#404040")
        body = f"{HEAD}{RED_SQUARE}\n"
        window = (262, 150, 512, 400)
        crop_svg = (f'{HEAD}<defs><pattern id="h" width="40" height="40" patternUnits="userSpaceOnUse">'
                    '<path d="M0 0V40" stroke="#000" stroke-width="4"/></pattern></defs>'
                    '<rect x="205" y="205" width="614" height="614" fill="url(#h)"/></svg>')
        piece = pick.place_drawing(body, image, window, crop_svg, "z0")
        self.assertIn('data-usvg-tone=""', piece)
        self.assertIn('fill="url(#z0-h)"', piece)
        plain = f'<g transform="{pick.placement(body, image, window)}">' + crop_svg[len(HEAD):-len("</svg>")] + "</g>"
        self.assertLess(pick.score(image, (body + piece + "</svg>").encode()),
                        pick.score(image, (body + plain + "</svg>").encode()))

    def test_shading_that_darkens_across_a_shape_gets_a_gradient(self):
        # A shadow light at the top and dark at the bottom, drawn as one
        # sparse hatch pattern.
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        for row in range(150):
            grey = 230 - row * 200 // 150
            draw.line((312, 200 + row, 461, 200 + row), fill=(grey, grey, grey))
        body = f"{HEAD}{RED_SQUARE}\n"
        window = (262, 150, 512, 400)
        crop_svg = (f'{HEAD}<defs><pattern id="h" width="40" height="40" patternUnits="userSpaceOnUse">'
                    '<path d="M0 0V40" stroke="#000" stroke-width="4"/></pattern></defs>'
                    '<rect x="205" y="205" width="614" height="614" fill="url(#h)"/></svg>')
        piece = pick.place_drawing(body, image, window, crop_svg, "z0")
        self.assertIn('<linearGradient id="z0-s0-t-v"', piece)
        self.assertIn('fill="url(#z0-s0-t-v)"', piece)

    def test_a_see_through_wash_is_not_taken_but_a_blush_is(self):
        image = Image.new("RGB", (512, 512), "#999999")
        draw = ImageDraw.Draw(image)
        draw.rectangle((312, 200, 461, 349), fill="blue")
        draw.ellipse((364, 160, 402, 198), fill="#cc6666")
        body = f'{HEAD}<rect width="1024" height="1024" fill="#999"/>{RED_SQUARE}\n'
        window = (262, 150, 512, 400)
        # Crop canvas: 1024 units for 250 px. A light wash over the left half,
        # the square, and a small see-through blush.
        crop_svg = (f'{HEAD}<rect x="205" y="205" width="614" height="614" fill="#00f"/>'
                    '<ellipse cx="300" cy="500" rx="250" ry="400" fill="#fff" opacity=".4"/>'
                    '<circle cx="496" cy="120" r="80" fill="#c00" opacity=".6"/></svg>')
        piece = pick.place_drawing(body, image, window, crop_svg, "z0")
        self.assertIn('fill="#00f"', piece)
        self.assertNotIn("<ellipse", piece)
        self.assertIn("<circle", piece)

    def test_pale_hatching_is_darkened_with_more_lines_not_grey(self):
        # Ink hatching: dark lines 5 px apart. The model draws it with lines
        # 20 units (10 px) apart.
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        for x in range(312, 462, 5):
            draw.line((x, 200, x, 349), fill="black", width=2)
        body = f"{HEAD}{RED_SQUARE}\n"
        window = (262, 150, 512, 400)
        crop_svg = (f'{HEAD}<defs><pattern id="h" width="40" height="40" patternUnits="userSpaceOnUse">'
                    '<path d="M0 0V40" stroke="#000" stroke-width="8"/></pattern></defs>'
                    '<rect x="205" y="205" width="614" height="614" fill="url(#h)"/></svg>')
        piece = pick.place_drawing(body, image, window, crop_svg, "z0")
        # Extra hatching copies, and no grey underlay.
        self.assertRegex(piece, r'<pattern patternTransform="[^"]+" id="z0-s0-')
        self.assertNotRegex(piece, r'fill="(?:#[0-9a-f]{6}|url\(#z0-s0-t-[vh]\))"[^>]*data-usvg-tone')

    def test_a_shape_cut_off_by_the_crop_is_not_taken(self):
        # A wide blue band, which the crop cuts on its right side inside the
        # image: its straight cut edge would show as a seam.
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).rectangle((312, 200, 511, 349), fill="blue")
        body = f"{HEAD}{RED_SQUARE}\n"
        band = '<rect x="307" y="205" width="717" height="614" fill="#00f"/>'
        crop_svg = f"{HEAD}{band}</svg>"
        # 200 x 250 px crop: its 200 px sit at 102-922 units of the square
        # canvas, and the band runs on past 922.
        self.assertIsNone(pick.place_drawing(body, image, (262, 150, 462, 400), crop_svg, "z0"))
        # Where the crop ends at the image's own border, nothing continues.
        # (250 px crop: 1024 units for 250 px, so the band starts at 205.)
        crop_svg = f'{HEAD}<rect x="205" y="205" width="819" height="614" fill="#00f"/></svg>'
        self.assertIsNotNone(pick.place_drawing(body, image, (262, 150, 512, 400), crop_svg, "z0"))

    def test_a_smooth_tone_over_hatching_does_not_keep_its_texture(self):
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        for x in range(312, 462, 6):
            draw.line((x, 200, x, 349), fill="black", width=2)
        x, y, w, h = pick._image_box(*image.size, pick.SIDE)
        target = pick._Target(image, w, h)
        mask = np.zeros((h, w), bool)
        mask[100:174, 156:230] = True
        grey = np.full((h, w, 3), 170.0, np.float32)
        hatched = np.asarray(image.resize((w, h)), dtype=np.float32)
        self.assertFalse(pick._keeps_texture(grey, target, mask))
        self.assertTrue(pick._keeps_texture(hatched, target, mask))

    def test_a_flat_shape_over_hatching_is_refused_as_a_smear(self):
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        for x in range(312, 462, 6):
            draw.line((x, 200, x, 349), fill="black", width=2)
        overlay = pick.Overlay(image, f"{HEAD}{RED_SQUARE}\n")
        flat = f'<rect {BLUE_SQUARE} fill="#aaa"/>'
        lines = "".join(f'<path d="M{x} 400V700" stroke="#000" stroke-width="4"/>' for x in range(624, 924, 12))
        self.assertLess(overlay.score(flat), overlay.score(""))  # closer in colour...
        self.assertEqual(overlay.acceptable(flat), pick.FAILED)  # ...but a smear
        self.assertNotEqual(overlay.acceptable(lines), pick.FAILED)

    def test_a_small_grey_see_through_shape_is_not_taken(self):
        image = Image.new("RGB", (512, 512), "#999999")
        draw = ImageDraw.Draw(image)
        draw.ellipse((364, 160, 402, 198), fill="#666666")
        body = f'{HEAD}<rect width="1024" height="1024" fill="#999"/>\n'
        crop_svg = f'{HEAD}<circle cx="496" cy="120" r="80" fill="#000" opacity=".6"/></svg>'
        self.assertIsNone(pick.place_drawing(body, image, (262, 150, 512, 400), crop_svg, "z0"))

    def test_a_ghost_outline_beside_the_images_edge_is_refused(self):
        image = Image.new("RGB", (512, 512), "#dddddd")
        ImageDraw.Draw(image).rectangle((150, 150, 350, 350), fill="#555555")
        overlay = pick.Overlay(image, f'{HEAD}<rect width="1024" height="1024" fill="#ddd"/>\n')
        square = '<rect x="300" y="300" width="400" height="400" fill="#555"/>'
        # The same square with an outline drawn 10 px outside it.
        ghost = '<rect x="280" y="280" width="440" height="440" fill="none" stroke="#000" stroke-width="5"/>'
        self.assertNotEqual(overlay.acceptable(square), pick.FAILED)
        self.assertLess(overlay.score(f"<g>{square}{ghost}</g>"), overlay.score(""))  # still closer overall
        self.assertEqual(overlay.acceptable(f"<g>{square}{ghost}</g>"), pick.FAILED)

    def test_an_object_whose_outline_is_refused_leaves_no_fragments(self):
        image = two_squares_image()
        body = f"{HEAD}{RED_SQUARE}\n"
        window = (262, 150, 512, 400)
        # One object: its outline runs along the crop's left side, inside
        # the image, so it is cut off; its fill alone would match the image.
        cloud = ('<g><rect x="0" y="100" width="900" height="800" fill="none" stroke="#000" stroke-width="40"/>'
                 '<rect x="205" y="205" width="614" height="614" fill="#00f"/></g>')
        self.assertIsNone(pick.place_drawing(body, image, window, f"{HEAD}{cloud}</svg>", "z0"))
        # The same fill as an object of its own is taken.
        alone = '<rect x="205" y="205" width="614" height="614" fill="#00f"/>'
        self.assertIsNotNone(pick.place_drawing(body, image, window, f"{HEAD}{alone}</svg>", "z0"))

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


class TextureTests(unittest.TestCase):
    def test_a_hatched_object_is_found_as_one_area(self):
        # Pencil hatching: thin dark strokes on paper, missing from the drawing.
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        for x in range(150, 350, 6):
            draw.line((x, 200, x + 40, 330), fill="black", width=2)
        regions = pick.problem_regions(image, EMPTY.encode(), threshold=0.1, min_area=0.002)
        self.assertTrue(regions)
        x0, y0, x1, y1 = regions[0].box
        self.assertTrue(x0 < 0.33 and x1 > 0.7 and y0 < 0.42 and y1 > 0.62, regions[0].box)


class RemovalTests(unittest.TestCase):
    def test_drawn_elements_skip_definitions_and_open_groups(self):
        body = (f'{HEAD}<defs><path id="p" d="M0 0"/></defs>\n'
                '  <g fill="red">\n    <rect width="1" height="1"/>\n  </g>\n'
                '  <circle r="2"/>\n  <g>\n    <rect width="3" height="3"/>\n')
        spans = [body[start:end] for start, end in pick.drawn_elements(body)]
        self.assertEqual(spans, ['  <g fill="red">\n    <rect width="1" height="1"/>\n  </g>\n',
                                 '    <rect width="1" height="1"/>\n', '  <circle r="2"/>\n',
                                 '    <rect width="3" height="3"/>\n'])

    def test_hatching_and_its_tone_underlay_are_removed_together(self):
        shape = '<rect x="1" y="1" width="9" height="9" fill="url(#h)"/>'
        toned = ('<defs><linearGradient id="t-v"><stop stop-color="#444"/></linearGradient></defs>'
                 + pick.underlay(shape, "url(#t-v)") + shape)
        body = f'{HEAD}<defs><pattern id="h"/></defs>\n  {toned}\n  <circle r="2"/>\n'
        spans = [body[start:end] for start, end in pick.with_underlays(body, pick.drawn_elements(body))]
        self.assertEqual(spans, [toned, '  <circle r="2"/>\n'])

    def test_earlier_repairs_are_not_candidates_for_removal(self):
        body = (f'{HEAD}  <circle r="2"/>\n  <g id="usvg-zoom0" transform="scale(1)"><rect width="1" height="1"/></g>\n')
        spans = [body[start:end] for start, end in pick.with_underlays(body, pick.drawn_elements(body))]
        self.assertEqual(spans, ['  <circle r="2"/>\n'])

    def test_without_merges_nested_spans(self):
        self.assertEqual(pick.without("abcdefgh", [(1, 6), (2, 3), (7, 8)]), "ag")

    def test_repair_takes_out_a_wrong_shape_of_the_drawing(self):
        streamed = []

        def rewind(length):
            text = "".join(streamed)[:length]
            streamed[:] = [text]

        stray = '  <circle cx="512" cy="150" r="90" fill="#0a0"/>\n'
        body = f'{HEAD}{RED_SQUARE}\n{stray}<rect {BLUE_SQUARE} fill="#00f"/>\n'
        streamed.append(body)
        result = comfy_runner._Repair(FakeSession([None] * 40), two_squares_image(), body, streamed.append,
                                      on_rewind=rewind).run()
        self.assertEqual(result, body.replace(stray, ""))
        # The preview was rewound to the stray shape and rewritten without it.
        self.assertEqual("".join(streamed), result)

    def test_a_right_line_drawn_a_little_off_stays(self):
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        draw.line((150, 100, 150, 400), fill="black", width=4)
        # The drawing's line is 10 px (20 units) right of the image's; the
        # second line is stray.
        near = '  <path d="M320 200V800" stroke="#000" stroke-width="8"/>\n'
        stray = '  <path d="M800 200V800" stroke="#000" stroke-width="8"/>\n'
        body = f"{HEAD}{near}{stray}"
        result = comfy_runner._Repair(FakeSession([None] * 40), image, body, None).run()
        # The near line stays (its width may be fitted); the stray one goes.
        self.assertIn('<path d="M320 200V800"', result)
        self.assertNotIn('<path d="M800 200V800"', result)

    def test_the_drawings_own_pale_hatching_gets_the_images_tone(self):
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).rectangle((312, 200, 461, 349), fill="#404040")
        hatched = '  <rect x="624" y="400" width="300" height="300" fill="url(#h)"/>\n'
        body = (f'{HEAD}<defs><pattern id="h" width="40" height="40" patternUnits="userSpaceOnUse">'
                f'<path d="M0 0V40" stroke="#000" stroke-width="4"/></pattern></defs>\n{hatched}')
        result = comfy_runner._Repair(FakeSession([None] * 40), image, body, None).run()
        # The pale hatching gets the shadow's tone, by heavier hatching or
        # a tone under it.
        self.assertIn('data-usvg-tone=""', result)
        self.assertLess(pick.score(image, (result + "</svg>").encode()),
                        pick.score(image, (body + "</svg>").encode()) / 2)

    def test_a_right_shape_stays_even_where_it_is_half_wrong(self):
        # The red square is drawn twice as wide: removing it would uncover
        # white where red belongs, so it stays.
        body = f'{HEAD}<rect x="100" y="400" width="600" height="300" fill="#f00"/>\n<rect {BLUE_SQUARE} fill="#00f"/>\n'
        result = comfy_runner._Repair(FakeSession([None] * 40), two_squares_image(), body, None).run()
        self.assertIn('width="600"', result)


class SmallObjectTests(unittest.TestCase):
    def test_a_small_missing_object_is_repaired(self):
        # A small square is wrong by far less than a large one in all, but a
        # perfect repair of it must still be kept.
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).rectangle((300, 300, 315, 315), fill="blue")
        body = f'{HEAD}<defs><rect id="b" x="600" y="600" width="32" height="32"/></defs>\n'
        result = comfy_runner._Repair(FakeSession([None] * 40), image, body, None).run()
        self.assertIn('<use href="#b"', result)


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

        def draw_crop(crop, negative=None, on_text=None, on_rewind=None):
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

    def test_finish_ends_the_repair_with_the_drawing_so_far(self):
        import threading
        finish = threading.Event()
        finish.set()
        body = f"{HEAD}{RED_SQUARE}\n"
        result = comfy_runner._Repair(FakeSession([]), two_squares_image(), body, None, finish=finish).run()
        self.assertEqual(result, body)

    def test_an_error_in_the_repair_keeps_the_drawing_so_far(self):
        def broken_zoom(crop, negative=None, on_text=None, on_rewind=None):
            raise RuntimeError("boom")

        body = f"{HEAD}{RED_SQUARE}\n"
        result = comfy_runner._Repair(FakeSession([]), two_squares_image(), body, None, broken_zoom).run()
        self.assertEqual(result, body)

    def test_finer_levels_repair_what_the_coarse_level_cannot_see(self):
        # A pale square differs from white by less than the coarse threshold.
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).rectangle((312, 200, 461, 349), fill="#c8c8ff")
        body = f'{HEAD}<defs><rect id="b" {BLUE_SQUARE}/></defs>\n'
        self.assertEqual(pick.problem_regions(image, (body + "</svg>").encode()), [])
        result = comfy_runner._Repair(FakeSession([]), image, body, None).run()
        self.assertIn('<use href="#b" fill="#c8c8ff"/>', result)

    def test_close_up_streams_into_the_preview_and_is_taken_back(self):
        streamed = []

        def rewind(length):
            text = "".join(streamed)[:length]
            streamed[:] = [text]

        body = f"{HEAD}{RED_SQUARE}\n"
        repair = comfy_runner._Repair(FakeSession([]), two_squares_image(), body, streamed.append,
                                      on_rewind=rewind)
        streamed.append(body)
        show, take_back, end = repair._zoom_preview("scale(0.5)")
        for fragment in ('<svg viewBox="0 0 1024 1024">', "<path d='M0 0'/>", "<path d='M9 9'/>"):
            show(fragment)
        self.assertEqual("".join(streamed), body + "  <g transform=\"scale(0.5)\"><path d='M0 0'/><path d='M9 9'/>")
        take_back(len('<svg viewBox="0 0 1024 1024">') + len("<path d='M0 0'/>"))
        show("</svg>")
        self.assertEqual("".join(streamed), body + "  <g transform=\"scale(0.5)\"><path d='M0 0'/>")
        end()
        self.assertEqual("".join(streamed), body)

    def test_close_up_preview_is_cut_to_the_repaired_area(self):
        streamed = []
        body = f"{HEAD}{RED_SQUARE}\n"
        repair = comfy_runner._Repair(FakeSession([]), two_squares_image(), body, streamed.append,
                                      on_rewind=lambda length: None)
        show, _, _ = repair._zoom_preview("scale(0.5)", (10, 20, 110, 220))
        show('<svg viewBox="0 0 1024 1024"><path d="M0 0"/>')
        self.assertEqual("".join(streamed),
                         '  <clipPath id="usvg-close-up"><rect x="10.0" y="20.0" width="100.0" height="200.0"/>'
                         '</clipPath><g clip-path="url(#usvg-close-up)"><g transform="scale(0.5)"><path d="M0 0"/>')

    def test_no_close_up_where_only_the_tone_differs(self):
        image = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(image).rectangle((150, 150, 350, 350), fill="#555555")
        body = f'{HEAD}<rect x="300" y="300" width="400" height="400" fill="#999"/>\n'
        crops = []
        comfy_runner._Repair(FakeSession([None] * 40), image, body, None,
                             lambda crop, *args, **kwargs: crops.append(crop)).run()
        self.assertEqual(crops, [])

    def test_regions_know_what_the_drawing_misses(self):
        missing = pick.problem_regions(two_squares_image(), (f"{HEAD}{RED_SQUARE}</svg>").encode())[0]
        self.assertGreater(missing.missing, 0.05)

    def test_a_candidate_that_needs_xml_repair_is_refused(self):
        body = f"{HEAD}{RED_SQUARE}\n"
        repair = comfy_runner._Repair(FakeSession([]), two_squares_image(), body, None)
        self.assertIsNone(repair._render(body + f'<rect {BLUE_SQUARE} fill="#00f" fill="#00f"/>\n')[0])
        self.assertIsNotNone(repair._render(body + f'<rect {BLUE_SQUARE} fill="#00f"/>\n')[0])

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
