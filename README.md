# Unlimited SVG for Pinokio

[![Install with Pinokio](https://badges.pinokio.co/install.svg)](https://pinokio.co/resolve?url=https://github.com/cocktailpeanut/unlimited-svg.pinokio)

Turn a PNG, JPEG, or WebP into an editable SVG on your computer. Drop in one image, compare the original with the vector preview, and download the `.svg` file.

![The converter showing a photograph of a room beside its generated SVG](docs/conversion-preview.png)

This launcher adds a local browser interface to Baidu’s Unlimited-SVG model. Baidu also provides a hosted demo you can try without installing the model. [Hosted demo](https://huggingface.co/spaces/baidu/Unlimited-SVG) · [Baidu’s GitHub repository](https://github.com/baidu/Unlimited-SVG) · [Model weights](https://huggingface.co/baidu/Unlimited-SVG) · [Project page](https://unlimited-svg.github.io/)

## Will it run on my computer?

| System | Inference backend |
| --- | --- |
| Apple Silicon Mac | 8-bit MLX with Metal. Tested on an M1 Max. |
| Windows x64 or Linux x86-64 with a native BF16 NVIDIA GPU | ComfyUI with the Nynxz Unlimited-SVG node. Includes RTX 30, 40 and 50 series, and Colab L4, A100 and H100 GPUs. |
| Compatible x86-64 Linux Turing GPU, including Colab T4 | Published CUDA GGUF command-line runner. Requires compute capability 7.5, glibc 2.38+ and NVIDIA driver 580.65.06+. |

**Modern NVIDIA GPUs** use one 6.21 GiB BF16 checkpoint with the tokenizer and vision encoder included. The launcher installs pinned ComfyUI and node code with prebuilt PyTorch wheels in an app-local environment. It uses ComfyUI's memory management and the node's chunked vision attention. The browser receives text as the model decodes it and displays each completed shape. The model stays loaded between requests. The node author reports a 7.24 GB peak on an RTX 5090. RTX 5080 timing and the memory available to a physical 8 GB card have not been measured here. [ComfyUI node and benchmarks](https://github.com/Nynxz/ComfyUI-UnlimitedSVG) · [Checkpoint](https://huggingface.co/nynxz/Unlimited-SVG)

**On Colab**, select a GPU runtime before running Install. A compatible T4 uses Q5_K_M with at least 7 GiB of free VRAM, otherwise Q4_K_M. Install tests the selected weights and retries Q4 on a Q5 allocation failure. The T4 runner loads the model for each conversion. It converted a 165 × 370 illustration in 36 seconds on a Colab T4, including loading. Detailed images can take longer. [T4 binary](https://huggingface.co/faisalhr1997/Unlimited-SVG-GGUF-Colab/tree/7897280dfdb1a55a54de95558ceda3ff5692aea9)

Fresh installs on other older NVIDIA configurations, AMD, Intel and CPU-only machines are unsupported. Previously installed FP8, FP16 or resident GGUF backends can still be started.

## Install and convert

1. Install [Pinokio Desktop](https://desktop.pinokio.co/), then select **Install with Pinokio** at the top of this README to open the launcher.
2. Open **Unlimited SVG** in Pinokio and select **Install**. Pinokio sets up Python and downloads the model for your machine.
3. Select **Start** and open **Open Web UI**. Drop an image onto **Original** or select **choose a file**, then **Convert**. The model loads on the first conversion. Once it begins producing shapes, the preview draws them as they arrive and a pen marks the current point.
4. Compare both previews and select **Download SVG**. Select **Replace image** to convert another file.

Install uses Pinokio's selected GPU, CUDA visibility and the driver version. Modern NVIDIA installs download the matching PyTorch CUDA runtime, the ComfyUI dependencies and the checkpoint. The T4 install reuses available runtime libraries and fetches missing libraries as wheels. Both NVIDIA paths run an image-generation probe before activating the backend.

### Filling in what the model missed

On busy artwork the model often stops early: letters are outlined but never filled, or a shape is left black. On NVIDIA GPUs with the ComfyUI backend the converter repairs this inside the same generation. When the model is about to close the SVG, the app renders the drawing, compares it with your image and finds the areas that are clearly wrong. For each one, largest first, it tries three kinds of shape:

- **Zoomed drawing.** The whole wrong object and its surroundings are cut out of your image and drawn again on their own. The model draws far better when an object fills its canvas; [hanxiao/unlimited-svg-mlx](https://github.com/hanxiao/unlimited-svg-mlx) measured that resolution is the one lever that improves its drawings. Its shapes are then added one by one, and only those that lie at the repaired object and bring the drawing closer to your image are kept. Whole shapes keep edges crisp and a word in one style. Used for large missing areas in images with enough pixels.
- **Defined shape.** A shape the drawing already defines in `<defs>` but never drew, with a fill from the drawing or your image.
- **Traced path.** The model traces a new path starting at the area's corner.

The fills tried are the drawing's own gradients and colours, the model's choice and your image's colour there. Each shape is rendered and kept only if the drawing clearly gets closer to your image; otherwise it is taken back. Drawings that already match are not changed. The repair stops after 60 seconds.

Greedy decoding can repeat one shape forever on photos and pixel art. When that happens, the drawing is rewound to the last complete shape before the repetition and continues with sampling at temperature 0.6, as Baidu recommends for photos. The SVG canvas is finally trimmed to your image's aspect ratio.

The input limit is **20 MiB and 24 megapixels**. The converter processes images locally, preserves their aspect ratio on a square working canvas, and composites transparency over white. 16-bit grayscale PNGs are scaled to 8 bits first, so they keep their tones instead of turning white. When the model gives two elements the same id, the later ones are renamed, so every renderer shows what browsers show.

## Update or reset

Stop the app in Pinokio and select **Update** to pull the tracking branch and install the backend for the selected machine. **Reset** removes the app's local environments, engines and models. SVGs saved in your Downloads folder stay there.

## Local API

Use the URL Pinokio shows under **Open Web UI**. Replace port `12345` in the examples with the port from your running app.

| Request | Response |
| --- | --- |
| `GET /api/status` | JSON with the active backend (`mlx`, `comfy`, `gguf`, or an earlier `fp8` / `fp16` installation) and a `busy` boolean. |
| `POST /api/convert` | Send the raw image bytes with a content length and a content type of `image/png`, `image/jpeg`, `image/webp`, or `application/octet-stream`. A successful response contains the SVG as `image/svg+xml`. |

To follow a drawing as it is generated, add `Accept: application/x-ndjson` to the same POST. Each newline-delimited JSON record has a `text` field containing the next fragment of model output. A record with a `rewind` field (for example `{"rewind": 5314}`) means the app took back text: keep only the first `rewind` characters received so far, then append later `text` fragments. The terminal record has either an `svg` field containing the complete validated drawing or an `error` field. Only the terminal SVG is ready to save.

Errors include a JSON `error` message. HTTP 400 means an unreadable image. HTTP 409 means another conversion is running. HTTP 422 means the model produced an incomplete or invalid drawing.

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

The model and community runners retain their upstream licenses. The bundled Geist font is distributed under its [SIL Open Font License](app/static/Geist-LICENSE.txt).
