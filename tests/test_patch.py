"""Check page cleaning, patches, loop handling and continuation without a GPU."""
import base64
import sys
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import comfy_runner
import page
import patch
import pick

NS = 'xmlns="http://www.w3.org/2000/svg"'
BODY = f'<svg {NS} viewBox="0 0 1024 1024">\n<rect width="1024" height="1024" fill="#fff"/>\n'


def sketch(size=(480, 540), shadow=False):
    """Ink outlines on paper: a figure, two clouds and a small doodle."""
    image = Image.new("RGB", size, (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.ellipse((150, 140, 330, 330), outline=(20, 20, 20), width=5)
    draw.rectangle((180, 330, 300, 500), outline=(20, 20, 20), width=5)
    for x in range(190, 300, 9):
        draw.line((x, 340, x + 8, 490), fill=(40, 40, 40), width=2)
    draw.ellipse((30, 40, 120, 100), outline=(20, 20, 20), width=4)
    draw.ellipse((360, 60, 450, 120), outline=(20, 20, 20), width=4)
    draw.line((400, 420, 420, 440), fill=(20, 20, 20), width=4)
    if shadow:
        dark = Image.new("L", size, 0)
        ImageDraw.Draw(dark).ellipse((-200, -300, 300, 120), fill=170)
        image = Image.composite(Image.new("RGB", size, (30, 30, 30)), image, dark.filter(ImageFilter.GaussianBlur(40)))
    return image


def photo(size=(400, 300)):
    """A smooth coloured gradient with a large dark object, as photos have."""
    x = np.linspace(0, 1, size[0])[None, :, None]
    y = np.linspace(0, 1, size[1])[:, None, None]
    pixels = np.concatenate([0.3 + 0.5 * x + 0 * y, 0.5 + 0.3 * y + 0 * x, 0.8 - 0.4 * x + 0 * y], axis=2)
    image = Image.fromarray((pixels * 255).astype(np.uint8))
    ImageDraw.Draw(image).rectangle((100, 80, 260, 280), fill=(30, 20, 25))
    return image


def exact(crop, attempt=0, part=None):
    """A stand-in model that draws a crop exactly, as an embedded picture."""
    side = max(crop.size)
    buffer = BytesIO()
    crop.save(buffer, "PNG")
    x, y = (side - crop.width) / 2 * 1024 / side, (side - crop.height) / 2 * 1024 / side
    w, h = crop.width * 1024 / side, crop.height * 1024 / side
    data = base64.b64encode(buffer.getvalue()).decode()
    return (f'<svg {NS} viewBox="0 0 1024 1024"><rect width="1024" height="1024" fill="#fff"/>'
            f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="data:image/png;base64,{data}"/></svg>')


class PageTests(unittest.TestCase):
    def test_a_page_loses_its_paper_and_shadow_but_keeps_its_ink(self):
        cleaned = page.clean(sketch(shadow=True))
        self.assertIsNotNone(cleaned)
        pixels = np.asarray(cleaned.convert("L"))
        self.assertGreater(pixels[5, 5], 240)  # under the shadow
        self.assertGreater(pixels[270, 440], 240)  # plain paper
        self.assertLess(pixels[235, 152], 80)  # the figure's outline

    def test_a_photo_is_not_a_page(self):
        self.assertIsNone(page.clean(photo()))


class ClipTests(unittest.TestCase):
    def test_neighbouring_clips_overlap_so_no_seam_shows_through(self):
        # Black beneath, two white halves clipped to cells that meet: no
        # dark line may show where they meet.
        image = Image.new("RGB", (512, 512), "white")
        detail = patch.Detail(image)
        body = f'<svg {NS} viewBox="0 0 1024 1024">\n<rect width="1024" height="1024" fill="#000"/>\n'
        groups = []
        for n, box in enumerate(((0, 0, 256, 512), (256, 0, 512, 512))):
            outline = patch.clip_outline(body, image, detail, detail.box_mask(box))
            groups.append(f'<clipPath id="c{n}"><path d="{outline}"/></clipPath>'
                          f'<rect width="1024" height="1024" fill="#fff" clip-path="url(#c{n})"/>')
        for side in (300, 777, 1000):
            drawn = np.asarray(pick.render((body + "".join(groups) + "</svg>").encode(), side=side).convert("L"))
            self.assertGreater(drawn[side // 2, 5:-5].min(), 250, side)


class OutlineTests(unittest.TestCase):
    def test_a_clip_is_its_mask_with_holes_and_no_pixel_steps(self):
        image = Image.new("RGB", (512, 512), "white")
        detail = patch.Detail(image)
        ys, xs = np.mgrid[:1024, :1024]
        radius = np.hypot(xs - 512, ys - 512)
        mask = (radius < 300) & (radius > 150)
        mask[500:520, 500:520] = True  # an island in the hole
        body = f'<svg {NS} viewBox="0 0 1024 1024">'
        outline = patch.clip_outline(body, image, detail, mask)
        self.assertEqual(outline.count("M"), 3)
        # A smooth circle needs far fewer points than its pixel steps.
        self.assertLess(outline.count("L"), 900)
        svg = (f'{body}<rect width="1024" height="1024" fill="#fff"/><clipPath id="c"><path d="{outline}"/>'
               '</clipPath><rect width="1024" height="1024" fill="#000" clip-path="url(#c)"/></svg>')
        drawn = np.asarray(pick.render(svg.encode(), side=1024).convert("L")) < 128
        self.assertTrue(drawn[510, 510])  # the island
        self.assertFalse(drawn[512, 380])  # the hole
        self.assertTrue(drawn[512, 280])  # the ring
        from scipy import ndimage
        self.assertLess((drawn != ndimage.binary_dilation(mask)).mean(), 0.002)


class SnapTests(unittest.TestCase):
    def test_a_kept_edge_moves_off_what_the_layer_below_shows_better(self):
        # Below shows the image's white notch; the part paints it black.
        # The blurred keep mask ends partway into the notch: the notch
        # goes back to the drawing below, whole, not cut in a step.
        wanted = np.zeros((64, 64, 3), np.float32)
        wanted[20:30, 30:40] = 255
        below = wanted.copy()
        over = np.zeros_like(wanted)
        region = np.ones((64, 64), bool)
        keep = np.zeros((64, 64), bool)
        keep[:, :35] = True
        snapped = patch.snapped(keep, region, over, below, wanted)
        self.assertFalse(snapped[20:30, 30:40].any())
        self.assertTrue(snapped[:, :28].all())


class PatchTests(unittest.TestCase):
    def test_tiles_drawn_exactly_bring_the_drawing_to_the_image(self):
        image = page.clean(sketch())
        patcher = patch.Patcher(image, BODY, exact, log=lambda message: None)
        before = float(patcher.error.mean())
        patcher.run_tiles()
        self.assertGreater(patcher.kept, 0)
        self.assertLess(float(patcher.error.mean()), before * 0.3)

    def test_each_missing_feature_is_drawn_on_its_own(self):
        image = page.clean(sketch())
        seen = []

        def draw(crop, attempt, part):
            seen.append((crop, part.window))
            return exact(crop)
        patcher = patch.Patcher(image, BODY, draw, log=lambda message: None)
        before = float(patcher.error.mean())
        patcher.run_features()
        self.assertLess(float(patcher.error.mean()), before * 0.3)
        # The model sees plain crops of the image, never masked ones.
        self.assertTrue(seen)
        for crop, window in seen:
            self.assertTrue(np.array_equal(np.asarray(crop), np.asarray(image.crop(window))))

    def test_a_patch_is_kept_only_where_it_helps(self):
        # The drawing has the cloud but not the hatching; the new drawing has
        # the hatching but lost the cloud: both stay.
        image = page.clean(sketch())
        paper = image.getpixel((5, 5))
        no_hatching, no_cloud = image.copy(), image.copy()
        ImageDraw.Draw(no_hatching).rectangle((186, 336, 296, 494), fill=paper)
        ImageDraw.Draw(no_cloud).rectangle((24, 34, 126, 106), fill=paper)
        body = exact(no_hatching)
        body = body[:body.rindex("</svg>")] + "\n"
        patcher = patch.Patcher(image, body, lambda crop, attempt, part: exact(
            no_cloud.crop(part.window)), log=lambda message: None)
        cloud = patcher.detail.box_mask((24, 34, 126, 106))
        hatching = patcher.detail.box_mask((186, 336, 296, 494))
        cloud_before = float(patcher.error[cloud].mean())
        hatching_before = float(patcher.error[hatching].mean())
        window = (0, 0, *image.size)
        self.assertTrue(patcher.apply(patch.Patch(window, patcher.detail.box_mask(window), label="all")))
        self.assertLessEqual(float(patcher.error[cloud].mean()), cloud_before + 0.01)
        self.assertLess(float(patcher.error[hatching].mean()), hatching_before * 0.5)

    def test_a_patch_that_makes_its_region_worse_is_refused(self):
        image = page.clean(sketch())
        attempts = []
        patcher = patch.Patcher(image, BODY, lambda crop, attempt, part: attempts.append(attempt) or exact(
                                    Image.new("RGB", crop.size, "black")),
                                log=lambda message: None)
        body = patcher.body
        patcher.run_tiles()
        self.assertEqual(patcher.kept, 0)
        self.assertEqual(patcher.body, body)
        # Every part was tried greedily and then sampled before giving up.
        self.assertEqual(attempts[:patch.ATTEMPTS], list(range(patch.ATTEMPTS)))


class RepairTests(unittest.TestCase):
    def test_restyle_scales_strokes_and_sets_dark_colours_to_the_ink(self):
        drawing = (f'<svg {NS} viewBox="0 0 10 10"><path d="M0 0L9 9" stroke="#333" stroke-width="2"/>'
                   '<path d="M1 1L2 2" style="stroke:#fff;stroke-width:3"/><rect fill="#eeeeee"/></svg>')
        styled = patch.restyle(drawing, 1.5, "#101010")
        self.assertIn('stroke-width="3"', styled)
        self.assertIn("stroke-width:4.5", styled)
        self.assertIn('stroke="#101010"', styled)
        self.assertIn("stroke:#fff", styled)  # light colours stay
        self.assertIn('fill="#eeeeee"', styled)
        self.assertIn('<g stroke-width="1.5">', styled)  # for shapes without a width

    def test_the_seam_runs_where_both_drawings_agree(self):
        detail = patch.Detail(Image.new("RGB", (400, 400), "white"))
        below = np.zeros((detail.h, detail.w, 3), np.float32)
        above = np.full_like(below, 255.0)
        # Both drawings are white along one column inside the left margin
        # (75 source pixels, between the window at 50 and the cell at 100).
        column = round(75 * detail.scale)
        below[:, column - 1:column + 2] = 255.0
        cell, window = (100, 100, 300, 300), (50, 50, 350, 350)
        mask = patch.seam_cut(detail, below, above, cell, window)
        scale = detail.scale
        row = int(200 * scale)
        first = int(np.argmax(mask[row]))
        self.assertLessEqual(abs(first - column), 2)
        # The other sides stay near the cell, inside the window.
        self.assertFalse(mask[row, int(355 * scale):].any())


class LoopTests(unittest.TestCase):
    def test_loop_start_finds_where_the_repetition_began(self):
        history = list(range(1000, 1100)) + [7, 8, 9] * 300
        self.assertEqual(comfy_runner.loop_start(history), (100, 3))
        self.assertIsNone(comfy_runner.loop_start(list(range(2000))))

    def test_hatching_is_not_drift_but_a_stripe_off_the_canvas_is(self):
        hatching = "".join(f'<path d="M{100 + (i * 7) % 300} 200L{150 + (i * 7) % 300} 400"/>' for i in range(2000))
        self.assertFalse(comfy_runner.drifting(hatching))
        stripes = "".join(f'<path d="M{x} 10L{x + 5} 20"/>' for x in range(0, 60000, 5))
        self.assertTrue(comfy_runner.drifting(stripes))

    def test_a_rule_steers_greedy_decoding_off_a_token(self):
        import torch
        session = comfy_runner._Session.__new__(comfy_runner._Session)
        session.tokens, session.temperature, session.rules = [5, 6], 0.0, {}
        session._ahead, session.limit, session.state = None, 100, {"pos": 2, "layers": []}
        session._logits = torch.tensor([0.0, 0.0, 0.0, 9.0, 8.0])
        session.fast = None
        fed = []
        session.feed = lambda ids: (fed.extend(ids), session.tokens.extend(ids))
        session.forbid([5, 6], 3)
        self.assertEqual(session.step(), 4)
        self.assertEqual(fed, [4])


PLAN = (f'<svg {NS} viewBox="0 0 1024 1024">\n<defs><path id="hair" d="M0 0"/><path id="scarf" d="M1 1"/>'
        '<path id="face" d="M2 2"/><pattern id="hatch"/></defs>\n'
        '<g id="hair-part"><use href="#hair" fill="#000"/><use href="#hair" fill="url(#hatch)"/></g>\n')


class PlanTests(unittest.TestCase):
    def test_undrawn_planned_shapes_are_listed_without_paints(self):
        self.assertEqual(comfy_runner._undrawn(PLAN), ["scarf", "face"])
        self.assertEqual(comfy_runner._undrawn(PLAN, {"face"}), ["scarf"])

    def test_the_group_a_position_is_in(self):
        text = '<svg><g id="a"><path/><g id="b"></g>X</g><g id="c">Y'
        self.assertEqual(comfy_runner._group_at(text, text.index("X")), text.index('<g id="a"'))
        self.assertEqual(comfy_runner._group_at(text, text.index("Y")), text.index('<g id="c"'))

    def test_a_shape_drawn_again_in_another_part_is_steered_to_the_plan(self):
        guard = comfy_runner._DefsGuard()
        text = PLAN + '<g id="scarf-part"><use href="#hair"'
        found = guard._wrong(text)
        self.assertIsNotNone(found)
        match, undrawn, stale = found
        self.assertTrue(stale)
        self.assertEqual(match.group(2), "hair")
        self.assertEqual(undrawn, ["scarf", "face"])

    def test_layering_one_shape_in_its_own_group_is_left_alone(self):
        self.assertIsNone(comfy_runner._DefsGuard()._wrong(PLAN))

    def test_once_every_planned_shape_is_drawn_reuse_is_free(self):
        text = PLAN + '<use href="#scarf"/><use href="#face"/>\n<g><use href="#hair"'
        self.assertIsNone(comfy_runner._DefsGuard()._wrong(text))


class ContinuationTests(unittest.TestCase):
    def test_a_fresh_context_gets_the_head_the_defs_and_the_last_shapes(self):
        body = (f'<svg {NS} viewBox="0 0 1024 1024">\n<defs><linearGradient id="g"/></defs>\n'
                + "".join(f'<path d="M{i} {i}L{i + 1} {i + 2}"/>\n' for i in range(3000)))
        prefix = comfy_runner._continuation_prefix(body)
        self.assertTrue(prefix.startswith("<svg"))
        self.assertIn('<linearGradient id="g"/>', prefix)
        self.assertTrue(prefix.rstrip().endswith('<path d="M2999 2999L3000 3001"/>'))
        self.assertNotIn('<path d="M0 0L1 2"/>', prefix)
        self.assertLessEqual(len(prefix), comfy_runner.CONTINUE_TAIL + 200)


if __name__ == "__main__":
    unittest.main()
