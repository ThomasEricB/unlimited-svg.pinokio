# Unlimited SVG for Pinokio

[![Install with Pinokio](https://badges.pinokio.co/install.svg)](https://pinokio.co/resolve?url=https://github.com/cocktailpeanut/unlimited-svg.pinokio)

Turn a PNG, JPEG, or WebP into an editable SVG on your computer. Drop in one image, compare the original with the vector preview, and download the `.svg` file.

![The converter showing a photograph of a room beside its generated SVG](docs/conversion-preview.png)

This launcher adds a local browser interface to Baidu’s Unlimited-SVG model. Baidu also provides a hosted demo you can try without installing the model. [Hosted demo](https://huggingface.co/spaces/baidu/Unlimited-SVG) · [Baidu’s GitHub repository](https://github.com/baidu/Unlimited-SVG) · [Model weights](https://huggingface.co/baidu/Unlimited-SVG) · [Project page](https://unlimited-svg.github.io/)

## Will it run on my computer?

| System | Inference backend |
| --- | --- |
| Apple Silicon Mac | MLX with Metal: unquantized BF16 weights with 24 GB of memory or more, 8-bit below. |
| Windows x64 or Linux x86-64 with a native BF16 NVIDIA GPU | ComfyUI with the Nynxz Unlimited-SVG node. Includes RTX 30, 40 and 50 series, and Colab L4, A100 and H100 GPUs. |
| Compatible x86-64 Linux Turing GPU, including Colab T4 | Published CUDA GGUF command-line runner. Requires compute capability 7.5, glibc 2.38+ and NVIDIA driver 580.65.06+. |

**Modern NVIDIA GPUs** use one 6.21 GiB BF16 checkpoint with the tokenizer and vision encoder included. The launcher installs pinned ComfyUI and node code with prebuilt PyTorch wheels in an app-local environment. It uses ComfyUI's memory management and the node's chunked vision attention. Decoding runs fused Triton kernels in CUDA graphs, ported from [filliptm/ComfyUI-FL-UnlimitedSVG](https://github.com/filliptm/ComfyUI-FL-UnlimitedSVG) (MIT), which write about 800 tokens a second on an RTX 5090, three times the node's own decoder; without Triton or on a GPU before the RTX 30 series it falls back to the node's decoder. The browser receives text as the model decodes it and displays each completed shape. The model stays loaded between requests. The node author reports a 7.24 GB peak on an RTX 5090. RTX 5080 timing and the memory available to a physical 8 GB card have not been measured here. [ComfyUI node and benchmarks](https://github.com/Nynxz/ComfyUI-UnlimitedSVG) · [Checkpoint](https://huggingface.co/nynxz/Unlimited-SVG)

**On Colab**, select a GPU runtime before running Install. A compatible T4 uses Q5_K_M with at least 7 GiB of free VRAM, otherwise Q4_K_M. Install tests the selected weights and retries Q4 on a Q5 allocation failure. The T4 runner loads the model for each conversion. It converted a 165 × 370 illustration in 36 seconds on a Colab T4, including loading. Detailed images can take longer. [T4 binary](https://huggingface.co/faisalhr1997/Unlimited-SVG-GGUF-Colab/tree/7897280dfdb1a55a54de95558ceda3ff5692aea9)

**On a Mac** the converter uses [Xylolabs' MLX weights](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-bf16) and their runner, as proposed for Baidu's repository in [PR #27](https://github.com/baidu/Unlimited-SVG/pull/27): the vision encoder runs in float32 and the image reaches it as Baidu's code prepares it. Macs with 24 GB or more get the unquantized weights (6.7 GB), others the 8-bit ones (3.9 GB). This runner has not yet been tested on a Mac.

Fresh installs on other older NVIDIA configurations, AMD, Intel and CPU-only machines are unsupported. Previously installed FP8, FP16 or resident GGUF backends can still be started.

## Install and convert

1. Install [Pinokio Desktop](https://desktop.pinokio.co/), then select **Install with Pinokio** at the top of this README to open the launcher.
2. Open **Unlimited SVG** in Pinokio and select **Install**. Pinokio sets up Python and downloads the model for your machine.
3. Select **Start** and open **Open Web UI**. Drop an image onto **Original** or select **choose a file**, then **Convert**. On NVIDIA GPUs, **Drawings** draws up to four versions and keeps the one closest to your image: the first as the model finds most likely, the others sampled, as Baidu suggests for photos. It starts at three: on a detailed image one drawing can take a poor path from its first few hundred tokens, and the closest of three rarely does. Each extra drawing adds the time of one drawing. The model loads on the first conversion. Once it begins producing shapes, the preview draws them as they arrive and a pen marks the current point.
4. Compare both previews and select **Download SVG**. Select **Replace image** to convert another file.

Install uses Pinokio's selected GPU, CUDA visibility and the driver version. Modern NVIDIA installs download the matching PyTorch CUDA runtime, the ComfyUI dependencies, the checkpoint and the 17 MB Real-ESRGAN upscaler for small images. The T4 install reuses available runtime libraries and fetches missing libraries as wheels. Both NVIDIA paths run an image-generation probe before activating the backend.

### Drawing every part

The model draws a whole picture in one pass, from one view of it, and on a busy image it leaves parts out: it spends its drawing on what it sees first and never reaches the clouds, the ears or the hands. On NVIDIA GPUs with the ComfyUI backend the converter works around this in four ways.

- **Clean paper, if you ask for it.** By default the converter draws your image as it is, paper colour and shadows included. Select **Clean paper** for a drawing photographed or scanned on paper when you want only the ink: when the image is a page (mostly paper, with ink in strokes rather than large solid areas, and little colour), each pixel is divided by the brightness of the paper around it, a shadow falling over the page's edge and the paper's grain are made white, and the ink keeps its shades. Photos and coloured artwork are left as they are. This works on every backend.
- **No token limit.** A drawing runs until the model closes the SVG. The model's context holds about 32,000 tokens; when a drawing fills it, a fresh context receives the image again with the drawing's root tag, its `<defs>` and its last shapes, and the model goes on drawing. A continuation is kept only while it brings the drawing closer to your image. The Mac and T4 runners draw until the model ends or their context is full.
- **The model keeps to its plan.** The model plans a drawing as named shapes in its `<defs>`, such as `faceShape`, `scarfShape` and `leftHand`, and then draws them. On a drawing full of hatching it writes thousands of strokes for one part, such as the hair, and then loses its plan: it copies what it wrote last, so a group it names `scarf` gets the hair's shapes, and the rest of the picture turns to nonsense. Three steps keep it on course. When it draws a planned shape again in another part while other planned shapes are still undrawn, it chooses among the undrawn ones instead, so the scarf gets `scarfShape`; drawing one shape twice in one part, a fill and then a hatch, stays allowed. After 6,000 tokens in one context, while planned shapes are still undrawn, it goes on in a fresh context that holds its `<defs>` and only its last shapes, so the plan is close again and the strokes are out of view. And when it ends with planned shapes still undrawn, the app writes `<use href="#faceShape"` for each and lets the model finish it, kept on top only where it brings the drawing closer to your image.
- **The plan stays a plan.** The model's `<defs>` normally take 2,000 to 3,000 tokens. Sometimes it keeps defining shapes and patterns until the context is full and draws nothing; a plan still open after 4,000 tokens is closed and the model draws with it.
- **The same image gives the same drawing.** The fast decoder's kernels are tuned once and the choice is saved, so every start of the app adds numbers in the same order. Tuned anew each time, the last bits of the model's scores changed between runs, and where two choices were nearly tied that sent the drawing down another path.
- **Loops are cut, not drawing.** Greedy decoding sometimes repeats the same stretch of text exactly. Then one copy is kept, the rest is taken back, and the model may never again start another copy right after that stretch, so it moves on to the next part of the picture. A shape repeated with only its numbers changing is hatching, stripes or a row of dots and is left alone, unless its numbers run off the canvas.
- **Parts are drawn on their own.** The model draws far better when a part fills its canvas, and each part drawn on its own gets a context of its own. The image is cut into overlapping tiles about a third of its size; each is drawn and laid over the drawing, cut to its cell. A cell that is still worse than the drawing on average is cut into four and drawn again, down to windows of about 200 pixels. Then every group of lines the drawing has nowhere near, and every clearly wrong area, such as hatching drawn in the wrong texture or a seam between tiles, is drawn again from a plain crop of its window and clipped to the area around it; this repeats until no part is left that can be improved. Each part is drawn greedily first and, unless that clearly fixes it, twice more with sampling, and the closest drawing is kept only where it brings the drawing closer to your image: its clip is cut down to the places that improve, so a part drawn with better hair but without an eye keeps the eye already there, and a close-up's paper never shows as a lighter box. The crop is never masked: cut-off strokes on blurred paper are not a picture the model knows, and it drew them as black wedges and photo gradients. These comparisons are made at 1024 pixels, where an ear or a row of eyelashes is still a shape.

Three repairs keep the parts from showing as parts:

- **One line style.** Each drawing of a part comes in its own style: one tile's hatching thick and black, its neighbour's thin and grey. Before a part is judged, its drawing is tried with its stroke widths scaled from half to double and with its dark colours set to your image's ink colour, and the version closest to your image where it paints is used. Every part is matched to the same image, so neighbouring parts end up drawn alike.
- **Seams through the paper.** A tile is drawn with a margin beyond its cell. Within that margin its edge is not a straight cut but the path along which the tile and the drawing beneath it differ least, through paper and between strokes, as seam carving joins two pictures, so hatching is not sliced along a straight line. A part is kept only where it helps, and the edge of that area is then moved, within a few pixels, to run where the part and the drawing beneath show the same, or else along the picture's own edges: each stretch where the two differ goes whole to the one closer to your image. A clip is traced as a smooth outline, not in pixel steps, so a cut that still shows is a clean line rather than a staircase. Each part's clip also reaches a pixel past its cell into its neighbour's. Two clips that only meet edge to edge each soften that edge, and viewers then let what lies beneath show through the seam: on a logo whose coloured letters sit on a black shadow, that showed as thin black lines.
- **Gradients.** The model fills most shapes with one flat colour, and each part picks its own, so a letter that fades from pink to yellow came out as bands of flat pink, salmon and yellow, one per tile. The gradient pass fits the fills and strokes of each part's drawing to the colours of its crop before the part is judged: a linear gradient along the direction the colours change most, with as many stops as the change needs, or one flat colour. Every part is fitted to the same image, so neighbouring parts of one fading letter fade alike. The pass also runs on the whole drawing before the parts are drawn, and the gradient repair runs it once more over the whole finished drawing, with no grid, as the very last step. A fill changes only where it is clearly closer to your image than what the shape paints now, and the drawing is kept only if it gets closer as a whole. The fit is careful where a gradient would do harm: it is fitted to the region a shape mostly covers, ignoring a strip of outline or neighbour it also covers, and must explain most of the shape evenly; a gradient whose colour jumps is an edge, not a fade, and is refused, so a shape across a white letter and its navy outline never becomes a white-to-navy smear; and shapes drawn see-through, such as shading and shadows, or blended or filtered, keep their colours, since their colour is not the colour seen. Fine texture, such as circuitry or brickwork, matches no fill pixel by pixel; a shape over it is fitted to the texture as seen from afar (your image blurred a little), so it takes the texture's average colour, or how that fades, instead of keeping the model's black. A shape across an edge is still two colours after the blur and is left alone. Patterns such as hatching stay as drawn.

After the parts, the whole image is repaired as one, with no grid: the drawing's line style is matched to your image as a whole, whatever is still missing after that is drawn again, and then every repair below runs over the whole drawing. There, a part drawn on its own is taken out whole or not at all.

While parts are drawn, the preview shows each one at its place in the image, and the Pinokio terminal lists every step: each part kept or refused with the difference before and after, the line style chosen, and every repair.

Drawing parts on their own takes time: a detailed drawing can take 30 to 60 minutes on an RTX 5090. **Finish now** ends it at the next safe point with the drawing improved so far.

### Filling in what the model missed

On busy artwork the model often stops early: letters are outlined but never filled, or a shape is left black. On NVIDIA GPUs with the ComfyUI backend the converter repairs this inside the same generation. When the model is about to close the SVG, the app renders the drawing, compares it with your image and finds the areas that are clearly wrong.

First it takes out what the model drew wrong, such as hair drawn over a face or a long stray line: each of the drawing's own shapes and groups is left out in turn, and one is removed when the drawing then gets closer to your image without uncovering the wrong thing. Then it fits what the model drew right but slightly off: each shape's fill and gradient stops move toward your image's colour where the shape shows, lines take your image's ink colour and the stroke widths that match it, and each group is nudged and scaled onto your image. These two passes are ported from [filliptm/ComfyUI-FL-UnlimitedSVG](https://github.com/filliptm/ComfyUI-FL-UnlimitedSVG) (MIT). Then, for each area where your image has clear lines or edges the drawing lacks, largest first, it tries three kinds of shape:

- **Zoomed drawing.** The whole wrong object and its surroundings are cut out of your image, upscaled when small, and drawn again on their own. The model draws far better when an object fills its canvas; [hanxiao/unlimited-svg-mlx](https://github.com/hanxiao/unlimited-svg-mlx) measured that resolution is the one lever that improves its drawings. The crop is decoded with contrastive region guidance ([Wan et al., ECCV 2024](https://github.com/meetdavidwan/crg)): a second pass sees the crop with the object greyed out, and each step favours what the object shows over what the model would write anyway. The crop's shapes are then added one by one, and only those that lie at the repaired object and bring the drawing closer to your image are kept. Its paper, see-through light washes and shapes cut off by the crop's edge never are, and an object is taken whole or not at all. Whole shapes keep edges crisp and a word in one style.
- **Defined shape.** A shape the drawing already defines in `<defs>` but never drew, with a fill from the drawing or your image.
- **Traced path.** The model traces a new path starting at the area's corner. In a line drawing, such as a pencil sketch or storyboard, it is drawn as a line in your image's ink colour and stroke width rather than a filled shape.

The fills tried are the drawing's own gradients and colours, the model's choice and your image's colour there. A shape is kept only if the drawing clearly gets closer to your image and the shape does not make what it paints wrong; otherwise it is taken back. "Closer" compares colours, edges and lines: a line costs its distance to the nearest line in the other picture, so a line drawn in place is free, one a few pixels off costs a little, and a missing, stray or doubled one costs the most. A shape is also refused when it turns crisp hatching into a smooth fill or adds lines your image does not have. The model's hatching is usually thinner and sparser than ink, so its shadows come out pale. Each hatched shape is also tried with bolder, denser or crossed copies of its own hatching, and only where lines cannot reach your image's tone with a flat or gradient tone under it. Close-ups get the same treatment; their paper and see-through light washes are never taken. The repair goes from coarse to fine detail in rounds, each taking shapes out, shading, fitting and then adding them, and continues as long as a round still improves the drawing. Every change must lower the difference, so it always ends. The status line shows its progress, and **Finish now** ends it at the next safe point with the drawing improved so far. Drawings that already match are not changed.

Greedy decoding can also step one shape off the canvas forever on photos and pixel art. When that happens, the drawing is rewound to the last complete shape before the repetition and continues with sampling at temperature 0.6, as Baidu recommends for photos. The SVG canvas is finally trimmed to your image's aspect ratio.

Images under 512 pixels on their longer side are first upscaled 4× with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (anime 6B model, downloaded by Install). The model pads every image to 2048 pixels with plain resampling, so a small logo would otherwise reach it as a blur.

The input limit is **20 MiB and 24 megapixels**. The converter processes images locally, preserves their aspect ratio on a square working canvas, and composites transparency over white for the model. The transparent parts stay transparent: the finished drawing is clipped to the outline of your image's opaque parts, traced and smoothed, since the model and the repairs see those parts as white and draw them so. The preview is masked the same way while the drawing streams. 16-bit grayscale PNGs are scaled to 8 bits first, so they keep their tones instead of turning white. When the model gives two elements the same id, the later ones are renamed, so every renderer shows what browsers show. Small XML mistakes no longer fail the conversion: control markers the model leaks into its text are removed ([PR #14](https://github.com/baidu/Unlimited-SVG/pull/14)), a duplicate attribute or bare `&` is fixed, and each tag the parser rejects is dropped on its own, however many there are, keeping the rest. On NVIDIA GPUs this happens as soon as the model has drawn, so the repair works on valid SVG. A paint reference with a misspelt id, such as `#skinGrad` for `#skinGradient`, is pointed at the one id it matches, since renderers draw such a shape with no fill at all. On NVIDIA GPUs a reference to a name the drawing never defined is caught as the model writes it: the model chooses again among the gradients, patterns or filters its `<defs>` do define, whichever kind the attribute takes, following the live `<defs>` constraint of filliptm's node. The repair is ported from [NidAll/ComfyUI-Unlimited-SVG](https://github.com/NidAll/ComfyUI-Unlimited-SVG) (MIT); a repaired drawing that no longer draws anything is rejected, following [kiyohken2000/unlimited-svg-poc](https://github.com/kiyohken2000/unlimited-svg-poc).

Some viewers, including KDE's (Qt), ignore SVG clip paths and draw clipped shapes in full. The saved SVG has each clipped shape cut to its clip outline instead, with clipped strokes turned into filled outlines, so every viewer shows the drawing browsers show. Gradients and patterns are carried into the cut shapes' coordinates, so a fade stays where it was; left behind, a letter fading from pink to yellow came out in flat bands. A shape also loses what opaque shapes above it cover: cut along one clip edge, a black backdrop beneath coloured letters would otherwise show through as thin dark lines. Shapes that cannot be cut exactly, such as text, keep their clip path.

## Update or reset

Stop the app in Pinokio and select **Update** to pull the tracking branch and install the backend for the selected machine. On a Mac, Update replaces the earlier 8-bit weights with Xylolabs' weights. **Reset** removes the app's local environments, engines and models. SVGs saved in your Downloads folder stay there.

## Local API

Use the URL Pinokio shows under **Open Web UI**. Replace port `12345` in the examples with the port from your running app.

| Request | Response |
| --- | --- |
| `GET /api/status` | JSON with the active backend (`mlx`, `comfy`, `gguf`, or an earlier `fp8` / `fp16` installation), `variant` (`bf16` or `8bit` for MLX), a `busy` boolean and `max_candidates`, the most drawings one conversion may choose from (4 with `comfy`, otherwise 1). |
| `POST /api/convert` | Send the raw image bytes with a content length and a content type of `image/png`, `image/jpeg`, `image/webp`, or `application/octet-stream`. A successful response contains the SVG as `image/svg+xml`. Add `?candidates=3` to draw three and keep the closest, and `?clean=1` to clean a drawing on paper down to its ink. |
| `POST /api/finish` | Ends a running repair early; the conversion returns the drawing improved so far. JSON `{"finishing": true}` while a conversion runs. |

To follow a drawing as it is generated, add `Accept: application/x-ndjson` to the same POST. Each newline-delimited JSON record has a `text` field containing the next fragment of model output. A record with a `rewind` field (for example `{"rewind": 5314}`) means the app took back text: keep only the first `rewind` characters received so far, then append later `text` fragments. A record with a `status` field reports the repair's progress. The terminal record has either an `svg` field containing the complete validated drawing or an `error` field. Only the terminal SVG is ready to save.

Errors include a JSON `error` message. HTTP 400 means an unreadable image or a `candidates` value above `max_candidates`. HTTP 409 means another conversion is running. HTTP 422 means the model produced an incomplete or invalid drawing.

On the T4 GGUF path the Pinokio terminal prints the selected model, device and total request time.

### curl

```sh
curl --fail --header "Content-Type: image/png" --data-binary "@input.png" "http://127.0.0.1:12345/api/convert" --output drawing.svg
```

### Python

```python
from pathlib import Path
from urllib.request import Request, urlopen

request = Request(
    "http://127.0.0.1:12345/api/convert",
    data=Path("input.png").read_bytes(),
    headers={"Content-Type": "image/png"},
)
with urlopen(request, timeout=600) as response:
    Path("drawing.svg").write_bytes(response.read())
```

### JavaScript (Node.js)

```javascript
import { readFile, writeFile } from "node:fs/promises";

const response = await fetch("http://127.0.0.1:12345/api/convert", {
  method: "POST",
  headers: { "Content-Type": "image/png" },
  body: await readFile("input.png")
});
if (!response.ok) throw new Error((await response.json()).error);
await writeFile("drawing.svg", Buffer.from(await response.arrayBuffer()));
```

## Measuring repair changes

`tests/benchmark.py` converts a set of your images with the ComfyUI backend, repairs each for a set time and scores the results: the rendered difference and, for lines, how far the drawing's lines are from your image's (missing) and the other way round (extra). It writes the SVGs, a side-by-side sheet and `results.json`, and `--compare` shows the change from an earlier run, so a change can be judged on every kind of image at once. Run it with the app's ComfyUI environment, for example `app/env/comfy-cu130/bin/python tests/benchmark.py images/*.png --out run1 --repair-seconds 240`.

The model and community runners retain their upstream licenses. The bundled Geist font is distributed under its [SIL Open Font License](app/static/Geist-LICENSE.txt).
