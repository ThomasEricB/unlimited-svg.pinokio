"""Check repetition detection and SVG nesting tracking during decoding."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import comfy_runner

NS = 'xmlns="http://www.w3.org/2000/svg"'


class LoopTests(unittest.TestCase):
    def test_periodic_tail_is_a_loop(self):
        self.assertTrue(comfy_runner.repeating(list(range(50)) + [7, 8, 9] * 300))

    def test_varied_or_short_output_is_not_a_loop(self):
        self.assertFalse(comfy_runner.repeating(list(range(2000))))
        self.assertFalse(comfy_runner.repeating([1, 2] * 100))

    def test_stepped_coordinates_repeating_one_shape_is_a_loop(self):
        stripes = "".join(f"M{x} {x + 9} {x + 18} {x + 22}V{x + 40}L{x} {x + 31}Z" for x in range(0, 4000, 37))
        self.assertTrue(comfy_runner.repeating_shape('<path d="' + stripes))

    def test_ordinary_svg_markup_is_not_a_loop(self):
        parts = [f'<path fill="#{i * 7919 % 0xFFFFFF:06x}" d="M{i} {i * 3}C{i * 5} 1 {i} 9 4 {i}Q7 {i} {i} 2Z"/>'
                 if i % 3 else f'<circle cx="{i}" cy="{i * 2}" r="{i % 17}" opacity=".{i % 9}"/>'
                 for i in range(200)]
        self.assertFalse(comfy_runner.repeating_shape("\n".join(parts)))


class DepthTests(unittest.TestCase):
    def clean_points(self, chunks):
        depth = comfy_runner._Depth()
        return [chunk for chunk in chunks if depth.feed(chunk)]

    def test_marks_points_after_top_level_elements_only(self):
        chunks = [f"<svg {NS}>", "\n", "<g>", "<path d='M0 0'/>", "</g>", "\n",
                  '<rect title="a>b"/>', "<defs><path/></defs>", "</svg"]
        self.assertEqual(self.clean_points(chunks),
                         [f"<svg {NS}>", "\n", "</g>", "\n", '<rect title="a>b"/>', "<defs><path/></defs>"])

    def test_only_the_root_closing_tag_ends_the_drawing(self):
        depth = comfy_runner._Depth()
        for chunk in (f"<svg {NS}>", "<svg viewBox='0 0 9 9'>", "<rect/>", "</sv", "g>"):
            depth.feed(chunk)
            self.assertFalse(depth.closing_root, chunk)
        depth.feed("\n</sv")
        self.assertTrue(depth.closing_root)
        whole = comfy_runner._Depth()
        whole.feed(f"<svg {NS}><g></g></svg>")
        self.assertTrue(whole.closing_root)


if __name__ == "__main__":
    unittest.main()
