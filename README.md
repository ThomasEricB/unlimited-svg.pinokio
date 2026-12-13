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
3. Select **Start** and open **Open Web UI**. Drop an image onto **Original** or select **choose a file**, then **Convert**. On NVIDIA GPUs, **Drawings** draws up to four versions and keeps the one closest to your image: the first as the model finds most likely, the others sampled, as Baidu suggests for photos. Each extra drawing adds the time of one drawing. The model loads on the first conversion. Once it begins producing shapes, the preview draws them as they arrive and a pen marks the current point.
4. Compare both previews and select **Download SVG**. Select **Replace image** to convert another file.

Install uses Pinokio's selected GPU, CUDA visibility and the driver version. Modern NVIDIA installs download the matching PyTorch CUDA runtime, the ComfyUI dependencies, the checkpoint and the 17 MB Real-ESRGAN upscaler for small images. The T4 install reuses available runtime libraries and fetches missing libraries as wheels. Both NVIDIA paths run an image-generation probe before activating the backend.

### Filling in what the model missed

On busy artwork the model often stops early: letters are outlined but never filled, or a shape is left black. On NVIDIA GPUs with the ComfyUI backend the converter repairs this inside the same generation. When the model is about to close the SVG, the app renders the drawing, compares it with your image and finds the areas that are clearly wrong.

First it takes out what the model drew wrong, such as hair drawn over a face or a long stray line: each of the drawing's own shapes and groups is left out in turn, and one is removed when the drawing then gets closer to your image without uncovering the wrong thing. Then it fits what the model drew right but slightly off: each shape's fill and gradient stops move toward your image's colour where the shape shows, lines take your image's ink colour and the stroke widths that match it, and each group is nudged and scaled onto your image. These two passes are ported from [filliptm/ComfyUI-FL-UnlimitedSVG](https://github.com/filliptm/ComfyUI-FL-UnlimitedSVG) (MIT). Then, for each area where your image has clear lines or edges the drawing lacks, largest first, it tries three kinds of shape:

- **Zoomed drawing.** The whole wrong object and its surroundings are cut out of your image, upscaled when small, and drawn again on their own. The model draws far better when an object fills its canvas; [hanxiao/unlimited-svg-mlx](https://github.com/hanxiao/unlimited-svg-mlx) measured that resolution is the one lever that improves its drawings. The crop is decoded with contrastive region guidance ([Wan et al., ECCV 2024](https://github.com/meetdavidwan/crg)): a second pass sees the crop with the object greyed out, and each step favours what the object shows over what the model would write anyway. The crop's shapes are then added one by one, and only those that lie at the repaired object and bring the drawing closer to your image are kept. Its paper, see-through light washes and shapes cut off by the crop's edge never are, and an object is taken whole or not at all. Whole shapes keep edges crisp and a word in one style.
- **Defined shape.** A shape the drawing already defines in `<defs>` but never drew, with a fill from the drawing or your image.
- **Traced path.** The model traces a new path starting at the area's corner. In a line drawing, such as a pencil sketch or storyboard, it is drawn as a line in your image's ink colour and stroke width rather than a filled shape.

The fills tried are the drawing's own gradients and colours, the model's choice and your image's colour there. A shape is kept only if the drawing clearly gets closer to your image and the shape does not make what it paints wrong; otherwise it is taken back. "Closer" compares colours, edges and lines: a line costs its distance to the nearest line in the other picture, so a line drawn in place is free, one a few pixels off costs a little, and a missing, stray or doubled one costs the most. A shape is also refused when it turns crisp hatching into a smooth fill or adds lines your image does not have. The model's hatching is usually thinner and sparser than ink, so its shadows come out pale. Each hatched shape is also tried with bolder, denser or crossed copies of its own hatching, and only where lines cannot reach your image's tone with a flat or gradient tone under it. Close-ups get the same treatment; their paper and see-through light washes are never taken. The repair goes from coarse to fine detail in rounds, each taking shapes out, shading, fitting and then adding them, and continues as long as a round still improves the drawing. Every change must lower the difference, so it always ends. The status line shows its progress, and **Finish now** ends it at the next safe point with the drawing improved so far. Drawings that already match are not changed.

Greedy decoding can repeat one shape forever on photos and pixel art. When that happens, the drawing is rewound to the last complete shape before the repetition and continues with sampling at temperature 0.6, as Baidu recommends for photos. The SVG canvas is finally trimmed to your image's aspect ratio.

Images under 512 pixels on their longer side are first upscaled 4× with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (anime 6B model, downloaded by Install). The model pads every image to 2048 pixels with plain resampling, so a small logo would otherwise reach it as a blur.

The input limit is **20 MiB and 24 megapixels**. The converter processes images locally, preserves their aspect ratio on a square working canvas, and composites transparency over white. 16-bit grayscale PNGs are scaled to 8 bits first, so they keep their tones instead of turning white. When the model gives two elements the same id, the later ones are renamed, so every renderer shows what browsers show. Small XML mistakes no longer fail the conversion: control markers the model leaks into its text are removed ([PR #14](https://github.com/baidu/Unlimited-SVG/pull/14)), a duplicate attribute or bare `&` is fixed, and a tag the parser rejects is dropped on its own, keeping the rest. A paint reference with a misspelt id, such as `#skinGrad` for `#skinGradient`, is pointed at the one id it matches, since renderers draw such a shape with no fill at all. On NVIDIA GPUs a reference to a name the drawing never defined is caught as the model writes it: the model chooses again among the gradients, patterns or filters its `<defs>` do define, whichever kind the attribute takes, following the live `<defs>` constraint of filliptm's node. The repair is ported from [NidAll/ComfyUI-Unlimited-SVG](https://github.com/NidAll/ComfyUI-Unlimited-SVG) (MIT); a repaired drawing that no longer draws anything is rejected, following [kiyohken2000/unlimited-svg-poc](https://github.com/kiyohken2000/unlimited-svg-poc).

Some viewers, including KDE's (Qt), ignore SVG clip paths and draw clipped shapes in full. The saved SVG has each clipped shape cut to its clip outline instead, with clipped strokes turned into filled outlines, so every viewer shows the drawing browsers show. Shapes that cannot be cut exactly, such as text, keep their clip path.

## Update or reset

Stop the app in Pinokio and select **Update** to pull the tracking branch and install the backend for the selected machine. On a Mac, Update replaces the earlier 8-bit weights with Xylolabs' weights. **Reset** removes the app's local environments, engines and models. SVGs saved in your Downloads folder stay there.

## Local API

Use the URL Pinokio shows under **Open Web UI**. Replace port `12345` in the examples with the port from your running app.

| Request | Response |
| --- | --- |
| `GET /api/status` | JSON with the active backend (`mlx`, `comfy`, `gguf`, or an earlier `fp8` / `fp16` installation), `variant` (`bf16` or `8bit` for MLX), a `busy` boolean and `max_candidates`, the most drawings one conversion may choose from (4 with `comfy`, otherwise 1). |
| `POST /api/convert` | Send the raw image bytes with a content length and a content type of `image/png`, `image/jpeg`, `image/webp`, or `application/octet-stream`. A successful response contains the SVG as `image/svg+xml`. Add `?candidates=3` to draw three and keep the closest. |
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
