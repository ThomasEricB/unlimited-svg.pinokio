"""Convert a set of images with the ComfyUI backend and measure the results.

Not a unit test: it needs the GPU and the installed model. Run it from the
app's ComfyUI environment, for example on Linux:

    app/env/comfy-cu130/bin/python tests/benchmark.py IMAGE... --out DIR

Each image is drawn, repaired for at most --repair-seconds and scored. The
results go to DIR/results.json and DIR/sheet.png (image, plain drawing,
repaired drawing per row). With --compare OLD_DIR the table shows the change
from an earlier run, so a change to the repair can be judged on every kind
of image at once rather than on the one that prompted it.

Scores, lower is better. They are computed here, not with the app's own
measure, so a change to that measure cannot move them:
  difference  mean colour difference after a light blur plus half the
              difference of the edge maps (the app's measure before line
              distance was added)
  missing     mean distance in pixels from the image's clear lines to the
              drawing's nearest line, capped at 10 (lines it lacks)
  extra       the same from the drawing's lines to the image's (lines it
              invents)
"""
import argparse
import json
import sys
import threading
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pick  # noqa: E402

LINE_CAP = 10.0
SHEET_HEIGHT = 220


def drawn_pixels(image, svg):
    """The SVG, already cropped to the image's aspect ratio, rendered at
    the size the image is scored at."""
    import resvg_py
    from io import BytesIO
    _, _, w, h = pick._image_box(*image.size, pick.SIDE)
    png = resvg_py.svg_to_bytes(svg_string=svg.decode("utf-8"), width=w, height=h, background="#ffffff")
    with Image.open(BytesIO(bytes(png))) as picture:
        return np.asarray(picture.convert("RGB").resize((w, h)), dtype=np.float32)


def difference(image, svg):
    """The frozen difference measure: blurred colour plus edge maps."""
    from PIL import ImageFilter
    _, _, w, h = pick._image_box(*image.size, pick.SIDE)
    drawn = drawn_pixels(image, svg)
    wanted = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    blur = ImageFilter.GaussianBlur(1.5)
    colour = np.abs(np.asarray(Image.fromarray(drawn.astype(np.uint8)).filter(blur), dtype=np.float32)
                    - np.asarray(wanted.filter(blur), dtype=np.float32)).mean(axis=2) / 255.0
    edges = np.abs(pick._edges(drawn) - pick._edges(np.asarray(wanted, dtype=np.float32)))
    return float((colour + 0.5 * edges).mean())


def line_distances(image, svg):
    """(missing, extra) mean distances between clear lines, in score pixels."""
    from scipy import ndimage
    _, _, w, h = pick._image_box(*image.size, pick.SIDE)
    drawn = drawn_pixels(image, svg)
    wanted = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
    drawn_lines = pick._edges(drawn) > pick.STRONG_EDGE
    wanted_lines = pick._edges(wanted) > pick.STRONG_EDGE

    def mean_distance(source, target):
        if not source.any():
            return 0.0
        if not target.any():
            return LINE_CAP
        distance = ndimage.distance_transform_edt(~target)
        return float(np.minimum(distance[source], LINE_CAP).mean())

    return mean_distance(wanted_lines, drawn_lines), mean_distance(drawn_lines, wanted_lines)


def rendered(svg, height):
    import resvg_py
    from io import BytesIO
    png = resvg_py.svg_to_bytes(svg_string=svg.decode("utf-8"), height=height, background="#ffffff")
    with Image.open(BytesIO(bytes(png))) as picture:
        return picture.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repair-seconds", type=float, default=300.0)
    parser.add_argument("--compare", type=Path, help="an earlier --out folder to compare with")
    parser.add_argument("--rescore", action="store_true",
                        help="score the SVGs already in --out again instead of converting")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from convert import extract_svg, read_image
    if args.rescore:
        results = json.loads((args.out / "results.json").read_text())
        for path in args.images:
            name = path.stem[:40]
            image = read_image(path.read_bytes())
            svg = (args.out / f"{name}.svg").read_bytes()
            missing, extra = line_distances(image, svg)
            results[name].update(difference=round(difference(image, svg), 4), missing=round(missing, 3),
                                 extra=round(extra, 3), plain_difference=round(
                                     difference(image, (args.out / f"{name}.plain.svg").read_bytes()), 4))
        (args.out / "results.json").write_text(json.dumps(results, indent=1))
        report(results, json.loads((args.compare / "results.json").read_text()) if args.compare else {})
        return

    import comfy_runner

    runner = comfy_runner.ComfyRunner(Path(__file__).resolve().parents[1] / "app" / "models" / "comfy")
    original_run = comfy_runner._Repair.run
    plain = {}

    def run(self):
        plain["body"] = self.body
        return original_run(self)

    comfy_runner._Repair.run = run
    results = {}
    for path in args.images:
        image = read_image(path.read_bytes())
        finish = threading.Event()
        timer = threading.Timer(args.repair_seconds, finish.set)
        timer.daemon = True
        plain.clear()
        started = monotonic()
        timer.start()
        text = runner.generate(image, finish=finish)
        timer.cancel()
        seconds = monotonic() - started
        svg = pick.crop_to_aspect(extract_svg(text), *image.size)
        body = plain.get("body")
        plain_svg = pick.crop_to_aspect(extract_svg(body + "\n</svg>"), *image.size) if body else svg
        name = path.stem[:40]
        (args.out / f"{name}.svg").write_bytes(svg)
        (args.out / f"{name}.plain.svg").write_bytes(plain_svg)
        missing, extra = line_distances(image, svg)
        results[name] = {
            "difference": round(difference(image, svg), 4),
            "plain_difference": round(difference(image, plain_svg), 4),
            "missing": round(missing, 3), "extra": round(extra, 3), "seconds": round(seconds, 1),
        }
        print(name, results[name], flush=True)
        (args.out / "results.json").write_text(json.dumps(results, indent=1))

        row = [image.convert("RGB"), rendered(plain_svg, SHEET_HEIGHT), rendered(svg, SHEET_HEIGHT)]
        row = [picture.resize((max(1, round(picture.width * SHEET_HEIGHT / picture.height)), SHEET_HEIGHT))
               for picture in row]
        row_image = Image.new("RGB", (sum(p.width for p in row) + 20, SHEET_HEIGHT), "white")
        left = 0
        for picture in row:
            row_image.paste(picture, (left, 0))
            left += picture.width + 10
        row_image.save(args.out / f"{name}.row.png")

    rows = [Image.open(args.out / f"{name}.row.png") for name in results]
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height + 10 for r in rows)), "white")
    top = 0
    for row_image in rows:
        sheet.paste(row_image, (0, top))
        top += row_image.height + 10
    sheet.save(args.out / "sheet.png")

    report(results, json.loads((args.compare / "results.json").read_text()) if args.compare else {})


def report(results, old):
    print(f"\n{'image':40} {'difference':>18} {'missing':>14} {'extra':>14} {'seconds':>8}")
    totals = {"difference": [0.0, 0.0], "missing": [0.0, 0.0], "extra": [0.0, 0.0]}
    for name, result in results.items():
        cells = []
        for key in ("difference", "missing", "extra"):
            value, before = result[key], old.get(name, {}).get(key)
            cells.append(f"{value:.3f}" + (f" ({value - before:+.3f})" if before is not None else ""))
            if before is not None:
                totals[key][0] += value
                totals[key][1] += before
        print(f"{name:40} {cells[0]:>18} {cells[1]:>14} {cells[2]:>14} {result['seconds']:8.1f}")
    if old:
        print("change in totals: " + ", ".join(f"{key} {now - then:+.3f}" for key, (now, then) in totals.items()))


if __name__ == "__main__":
    main()
