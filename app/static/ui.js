"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("file");
const pick = byId("pick");
const replace = byId("replace");
const original = byId("original");
let preview = byId("vector");
const convert = byId("convert");
const download = byId("download");
const finish = byId("finish");
const statusLine = byId("status");
const tries = byId("tries");
const cleanPaper = byId("clean");
let sourceFile = null;
let sourceUrl = "";
let sourceAspect = 1;
let resultUrl = "";
let partialUrl = "";
let converting = false;
let selection = 0;
let pendingImage = false;

function status(message, error = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle("error", error);
}

function controls() {
  convert.disabled = !sourceFile || converting || pendingImage;
  download.disabled = !resultUrl || converting || pendingImage;
  pick.disabled = replace.disabled = tries.disabled = cleanPaper.disabled = converting;
}

function clearResult() {
  preview.hidden = true;
  preview.removeAttribute("src");
  URL.revokeObjectURL(resultUrl);
  URL.revokeObjectURL(partialUrl);
  resultUrl = "";
  partialUrl = "";
  byId("placeholder").hidden = false;
  byId("empty-label").textContent = "Your vector will appear here";
  byId("result-meta").textContent = "";
  byId("result-detail").textContent = "Editable SVG";
}

// The width-to-height ratio of an SVG's viewBox: the drawing is square
// while it streams and takes the image's shape when it is done.
function viewAspect(svg) {
  const box = /<svg\b[^>]*?\bviewBox\s*=\s*["']([^"']+)["']/.exec(svg);
  const [, , width, height] = box ? box[1].trim().split(/[\s,]+/).map(Number) : [];
  return width > 0 && height > 0 ? width / height : 1;
}

function fitted(aspect, width, height) {
  return aspect > width / height ? [width, width / aspect] : [height * aspect, height];
}

// Masks the preview with the original, so an image's transparent parts
// stay transparent while the drawing streams too (the model draws them white).
function maskPreview() {
  if (!sourceUrl || !preview.clientWidth) return;
  const [width, height] = fitted(+preview.dataset.aspect || 1, preview.clientWidth, preview.clientHeight);
  const [maskWidth, maskHeight] = fitted(sourceAspect, width, height);
  for (const prefix of ["", "-webkit-"]) {
    preview.style.setProperty(prefix + "mask-image", `url("${sourceUrl}")`);
    preview.style.setProperty(prefix + "mask-size", `${maskWidth}px ${maskHeight}px`);
    preview.style.setProperty(prefix + "mask-position", "center");
    preview.style.setProperty(prefix + "mask-repeat", "no-repeat");
  }
}
window.addEventListener("resize", maskPreview);

function showVector(image, aspect) {
  image.id = preview.id;
  image.className = preview.className;
  image.alt = preview.alt;
  image.dataset.aspect = aspect;
  preview.replaceWith(image);
  preview = image;
  byId("placeholder").hidden = true;
  maskPreview();
}

function size(bytes) {
  return bytes < 1024 * 1024
    ? (bytes / 1024).toFixed(1) + " KiB"
    : (bytes / (1024 * 1024)).toFixed(1) + " MiB";
}

async function choose(file) {
  if (!file || converting) return;
  const current = ++selection;
  pendingImage = true;
  controls();
  let url = "";
  try {
    if (
      !/\.(png|jpe?g|webp)$/i.test(file.name) &&
      !["image/png", "image/jpeg", "image/webp"].includes(file.type)
    ) {
      throw new Error("Choose a PNG, JPG or WebP image.");
    }
    if (file.size > 20 * 1024 * 1024) throw new Error("Choose an image smaller than 20 MiB.");
    url = URL.createObjectURL(file);
    const check = new Image();
    check.src = url;
    try {
      await check.decode();
    } catch {
      throw new Error("This image could not be opened. Try another file.");
    }
    if (current !== selection) return;
    if (check.naturalWidth * check.naturalHeight > 24000000)
      throw new Error("Use an image with at most 24 megapixels.");
    clearResult();
    URL.revokeObjectURL(sourceUrl);
    sourceUrl = url;
    sourceAspect = check.naturalWidth / check.naturalHeight;
    url = "";
    sourceFile = file;
    original.src = sourceUrl;
    original.hidden = false;
    pick.hidden = true;
    replace.hidden = false;
    byId("drop").classList.add("loaded");
    byId("source-meta").textContent = check.naturalWidth + " × " + check.naturalHeight;
    byId("file-detail").textContent = file.name + " · " + size(file.size);
    status("");
  } catch (error) {
    if (current === selection) status(error.message, true);
  } finally {
    if (url) URL.revokeObjectURL(url);
    if (current === selection) {
      pendingImage = false;
      controls();
    }
  }
}

pick.onclick = replace.onclick = () => fileInput.click();
fileInput.onchange = () => {
  choose(fileInput.files[0]);
  fileInput.value = "";
};
const drop = byId("drop");
for (const eventName of ["dragenter", "dragover", "dragleave", "drop"]) {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.toggle("drag", !converting && ["dragenter", "dragover"].includes(event.type));
    if (event.type === "drop") choose(event.dataTransfer.files[0]);
  });
}
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

async function readDrawing(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let text = "";
  let lastFrame = "";
  let timer = 0;
  let finished = false;

  function schedulePreview() {
    if (timer || finished) return;
    timer = setTimeout(async () => {
      const length = text.length;
      let url = "";
      try {
        const frame = livePreviewSVG(text);
        if (!frame || frame === lastFrame) return;
        lastFrame = frame;
        url = URL.createObjectURL(new Blob([frame], { type: "image/svg+xml" }));
        const image = new Image();
        image.src = url;
        await image.decode();
        if (finished) return;
        const previous = partialUrl;
        partialUrl = url;
        url = "";
        showVector(image, viewAspect(frame));
        if (!previous) byId("result-detail").textContent = "Drawing live…";
        URL.revokeObjectURL(previous);
      } catch {
        // Keep the previous drawing if the browser cannot paint this partial SVG.
      } finally {
        if (url) URL.revokeObjectURL(url);
        timer = 0;
        if (text.length !== length) schedulePreview();
      }
    }, 120);
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = done ? "" : lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        let event;
        try {
          event = JSON.parse(line);
        } catch {
          throw new Error("The app sent an incomplete drawing update. Try again.");
        }
        if (typeof event.error === "string") throw new Error(event.error);
        if (typeof event.svg === "string") return new Blob([event.svg], { type: "image/svg+xml" });
        if (Number.isInteger(event.rewind) && event.rewind >= 0) {
          // The app took back its closing tag to add the shapes the drawing
          // still misses. New text continues from this point.
          text = text.slice(0, event.rewind);
          lastFrame = "";
          byId("result-detail").textContent = "Filling in missed shapes…";
          status("Comparing the drawing with your image and adding what it missed.");
          finish.hidden = false;
          continue;
        }
        if (typeof event.status === "string") {
          if (!finish.disabled) status(event.status);
          continue;
        }
        if (typeof event.text === "string" && event.text.length) {
          text += event.text;
          schedulePreview();
        }
      }
      if (done) throw new Error("The connection ended before the SVG was complete. Try again.");
    }
  } finally {
    finished = true;
    clearTimeout(timer);
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

convert.onclick = async () => {
  if (convert.disabled) return;
  converting = true;
  clearResult();
  controls();
  const output = byId("output");
  output.classList.add("working");
  output.setAttribute("aria-busy", "true");
  convert.firstChild.textContent = "Converting ";
  byId("empty-label").textContent = "Drawing your vector…";
  status("Converting locally. Detailed images can take a few minutes.");
  const start = performance.now();
  try {
    const options = new URLSearchParams();
    if (tries.value > 1) options.set("candidates", tries.value);
    if (cleanPaper.checked) options.set("clean", "1");
    const query = options.size ? "?" + options : "";
    const response = await fetch("/api/convert" + query, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", Accept: "application/x-ndjson" },
      body: sourceFile,
    });
    if (!response.ok) {
      const reason = await response.json().catch(() => ({}));
      throw new Error(reason.error || "Conversion failed. Try again.");
    }
    const svg = response.headers.get("Content-Type")?.startsWith("image/svg+xml")
      ? await response.blob()
      : await readDrawing(response);
    resultUrl = URL.createObjectURL(svg);
    const image = new Image();
    image.src = resultUrl;
    await image.decode();
    showVector(image, viewAspect(await svg.text()));
    URL.revokeObjectURL(partialUrl);
    partialUrl = "";
    byId("result-meta").textContent = size(svg.size);
    byId("result-detail").textContent =
      "Converted in " + ((performance.now() - start) / 1000).toFixed(1) + " s";
    status("SVG ready to download.");
  } catch (error) {
    clearResult();
    status(
      error.message === "Failed to fetch"
        ? "Lost the connection. Check that the app is running, then try again."
        : error.message,
      true,
    );
  } finally {
    finish.hidden = true;
    finish.disabled = false;
    output.classList.remove("working");
    output.removeAttribute("aria-busy");
    convert.firstChild.textContent = "Convert ";
    converting = false;
    controls();
  }
};

finish.onclick = async () => {
  // The repair ends at its next safe point and the drawing so far is kept.
  finish.disabled = true;
  status("Finishing with the drawing so far…");
  await fetch("/api/finish", { method: "POST" }).catch(() => {});
};

download.onclick = () => {
  if (!resultUrl) return;
  const link = document.createElement("a");
  link.href = resultUrl;
  link.download = sourceFile.name.replace(/\.[^.]+$/, "") + ".svg";
  link.click();
};

fetch("/api/status")
  .then((r) => r.json())
  .then((info) => {
    byId("engine").textContent =
      info.backend === "mlx"
        ? `Apple MLX · ${info.variant === "bf16" ? "BF16" : "8-bit"}`
        : `NVIDIA CUDA · ${info.backend.toUpperCase()}`;
    // Several drawings, keeping the closest: only where the backend can.
    for (let count = 1; count <= (info.max_candidates || 1); count++) tries.add(new Option(count, count));
    // One drawing can take an unlucky path; the closest of three rarely does.
    tries.value = String(Math.min(3, info.max_candidates || 1));
    byId("tries-field").hidden = !(info.max_candidates > 1);
  })
  .catch(() => status("Could not reach the local app. Check the Pinokio terminal.", true));
