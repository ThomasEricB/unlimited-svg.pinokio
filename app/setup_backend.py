"""Install the platform's inference dependencies and pinned local model files."""
import ctypes
import os
import platform
import re
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import mkstemp

import t4_binary
from t4_binary import environment as gguf_environment, executable as gguf_executable

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
# Xylolabs' MLX conversions fix the CLIP layer-norm epsilon (1e-5, as in
# Baidu's deepencoder.py). Unquantized bf16 needs about 9 GB at its peak,
# so Macs with less memory than MLX_BF16_MEMORY get the 8-bit weights.
MLX_WEIGHTS = {
    "bf16": ("Xylolabs/Unlimited-SVG-MLX-bf16", "ca70bc4503bf8a301f44f6b0976e84edbaf4fdab"),
    "8bit": ("Xylolabs/Unlimited-SVG-MLX-8bit", "a922d780293583b7608ce5650cbe952f49227e61"),
}
MLX_BF16_MEMORY = 24 * 2**30
# Files of the earlier dennny123/Unlimited-SVG-mlx-8bit download, which
# lay directly in the MLX model folder.
MLX_OLD_FILES = ("model.safetensors", "model.safetensors.index.json", "config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "processor_config.json", "chat_template.jinja",
                 "sam_chunked_attention.py", "infer_mlx.py", "examples.png", "README.md", ".gitattributes")
GGUF_Q5_REPO = "Xylolabs/Unlimited-SVG-GGUF"
GGUF_Q5_REVISION = "aa0b9de041f76ef90ad6fb966c2be373fd0e8e49"
GGUF_Q5 = "Unlimited-SVG-Q5_K_M.gguf"
GGUF_Q8 = "Unlimited-SVG-Q8_0.gguf"
GGUF_Q4 = "Unlimited-SVG-Q4_K_M.gguf"
GGUF_PROJECTOR = "mmproj-Unlimited-SVG-BF16.gguf"
# The older T4 CLI uses a different projector with the same filename.
GGUF_SERVER_PROJECTOR = Path("vision-2048") / GGUF_PROJECTOR
GGUF_FULL_BATCH_MIB = 9 * 1024
MEMORY_ERROR = re.compile(r"out[ _]?of[ _]?(?:device[ _]?)?memory|failed to allocate|cudaMalloc failed", re.I)


def backend():
    ready = Path(sys.prefix) / "ready"
    if ready.is_file():
        kind = ready.read_text(encoding="utf-8", errors="replace").strip()
        if kind in {"comfy-cu126", "comfy-cu128", "comfy-cu130"}:
            return "comfy"
        if kind in {"mlx", "fp8", "fp16", "gguf", "comfy"}:
            return kind
    raise RuntimeError("Run Install in Pinokio to prepare the Unlimited SVG backend.")


def cuda_visible_targets():
    """Enumerate CUDA's own device ordinals, including any visibility mask."""
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError("Could not load the NVIDIA driver to identify the visible GPUs.") from exc

    def check(status):
        if status:
            raise RuntimeError(f"Could not enumerate CUDA devices (driver error {status}). Check CUDA_VISIBLE_DEVICES.")

    count = ctypes.c_int()
    check(cuda.cuInit(0))
    check(cuda.cuDeviceGetCount(ctypes.byref(count)))
    targets = []
    for ordinal in range(count.value):
        device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        check(cuda.cuDeviceGet(ctypes.byref(device), ordinal))
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR in cuda.h.
        check(cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device))
        check(cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device))
        sm = f"sm_{major.value}{minor.value}"
        targets.append(sm)
    if not targets:
        raise RuntimeError("No CUDA devices are visible. Check CUDA_VISIBLE_DEVICES.")
    return targets


def select_backend():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "mlx", None, None
    if sys.platform not in ("linux", "win32") or machine not in ("amd64", "x86_64"):
        raise RuntimeError("Use an Apple Silicon Mac or a Windows/Linux x64 NVIDIA machine.")
    if os.environ.get("SVG_GPU") not in (None, "", "nvidia"):
        raise RuntimeError("Select an NVIDIA GPU for the Windows/Linux backend.")
    target = os.environ.get("SVG_GPU_TARGET")
    driver = os.environ.get("SVG_GPU_DRIVER")
    query = ["nvidia-smi", "--query-gpu=compute_cap,driver_version", "--format=csv,noheader,nounits"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES hides all NVIDIA GPUs. Select a GPU before running Install.")
    single_uuid = re.fullmatch(r"GPU-[\da-fA-F-]+", visible or "")
    if single_uuid:
        query.extend(["--id", visible])
    try:
        listing = subprocess.check_output(query, text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        listing = ""
    # Some older Pinokio versions supplied a GPU family instead of the exact SM.
    # Keep Pinokio's selection on mixed machines. On a homogeneous machine the
    # physical capability is unambiguous and the engine needs its exact value.
    rows = re.findall(r"^(\d+)\.(\d+),\s*([\d.]+)\s*$", listing, re.MULTILINE)
    targets = list(dict.fromkeys(f"sm_{major}{minor}" for major, minor, _ in rows))
    drivers = {version for _, _, version in rows}
    if len(targets) > 1 or (visible is not None and not (single_uuid and targets)):
        # nvidia-smi enumerates physical GPUs even when CUDA filters or reorders them.
        targets = cuda_visible_targets()
    if targets and target not in targets:
        if target:
            print(f"Pinokio reported {target}. Using the visible NVIDIA target {targets[0]}.", flush=True)
        target = targets[0]
    if not driver and len(drivers) == 1:
        driver = drivers.pop()
    match = re.fullmatch(r"sm_(\d+)", target or "")
    if not match or not driver:
        raise RuntimeError("Could not determine the selected NVIDIA architecture and driver. "
                           "Check nvidia-smi and the GPU selected in Pinokio, then retry Install.")
    sm = int(match[1])
    if sm >= 80:
        return "comfy", sm, driver
    if t4_binary.eligible(sm, driver):
        return "gguf", sm, driver
    raise RuntimeError(f"No supported prebuilt installer for {sys.platform} sm_{sm} with driver {driver}. "
                       "The ComfyUI backend requires native BF16 (sm_80+). The Linux Turing runner "
                       "requires glibc 2.38+ and driver 580.65.06+. Existing installations can still use Start.")


PATHOPS = "skia-pathops==0.9.2"


def mlx_precision():
    """bf16 on Macs with enough unified memory, else 8bit."""
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return "bf16" if memory >= MLX_BF16_MEMORY else "8bit"


def mlx_weights(directory):
    """The installed MLX weights: (folder, precision). Installs from before
    Xylolabs' weights keep dennny123's 8-bit files in the folder itself."""
    marker = directory / "weights.txt"
    if marker.is_file():
        precision = marker.read_text(encoding="utf-8").strip()
        if precision in MLX_WEIGHTS:
            return directory / precision, precision
    return directory, "8bit"


def install(*packages):
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, "--only-binary", ":all:", *packages], check=True)


def download(repo, rev, target, *files):
    subprocess.run(["hf", "download", repo, *files, "--revision", rev, "--local-dir", str(target)], check=True)


def gguf_device(directory, *, legacy=False):
    if legacy:
        binary, environment = gguf_executable(directory), gguf_environment(directory)
        sm = 75
    else:
        from gguf_engine import server_environment, server_executable, server_sm
        binary, environment = server_executable(directory), server_environment(directory)
        sm = server_sm(directory)
    command = [str(binary), "--list-devices"]
    try:
        listing = subprocess.check_output(
            command, env=environment, encoding="utf-8", errors="replace",
            stderr=subprocess.STDOUT, timeout=30,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"The GGUF engine could not enumerate CUDA devices (exit {exc.returncode}).\n"
                           + (exc.output or "")[-1500:]) from exc
    # Read CUDA's visible ordinals. These can differ from nvidia-smi indices,
    # especially when CUDA_VISIBLE_DEVICES filters or reorders the cards.
    capabilities = {index: int(major + minor) for index, major, minor in re.findall(
        r"Device (\d+):[^\n]*compute capability (\d+)\.(\d+),", listing)}
    devices = re.findall(r"^\s*CUDA(\d+):[^\n]*\(\d+ MiB, (\d+) MiB free\)\s*$", listing, re.MULTILINE)
    for index, free in devices:
        if capabilities.get(index) == sm or (not capabilities and len(devices) == 1):
            return "CUDA" + index, int(free)
    raise RuntimeError(f"The GGUF engine could not find the selected sm_{sm} GPU. "
                       "Check Pinokio's selected GPU and CUDA_VISIBLE_DEVICES.\n" + listing[-1500:])


def write_marker(path, value):
    fd, temp = mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as marker:
            marker.write(value)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def gguf_model_selection(directory):
    selection = (directory / "model.txt").read_text(encoding="utf-8").strip()
    name = selection.removeprefix("t4-cli ")
    cli = name != selection
    supported = (GGUF_Q5, GGUF_Q4) if cli else (GGUF_Q5, GGUF_Q8, GGUF_Q4)
    if name not in supported:
        raise RuntimeError("Unrecognized installed GGUF model. Run Update in Pinokio.")
    return name, cli


def gguf_weights_directory(directory, model, cli):
    # The CLI author's Q4 and the resident Q4 have the same filename but
    # different contents. Q5 comes from the same pinned revision for both.
    return directory / t4_binary.REVISION if cli and model == GGUF_Q4 else directory


def prepare_gguf(directory, sm, driver):
    directory.mkdir(parents=True, exist_ok=True)
    device, free = t4_binary.prepare(directory, sm, driver)
    candidates = (GGUF_Q5, GGUF_Q4) if free >= 7 * 1024 else (GGUF_Q4,)
    download(t4_binary.REPO, t4_binary.REVISION, directory, GGUF_PROJECTOR)
    install("pillow==13.0.0")
    from gguf_runner import GGUFRunner

    for model in candidates:
        print(f"Checking {model} on {device} sm_{sm} ({free:,} MiB free, driver {driver}).", flush=True)
        repo, rev = t4_binary.REPO, t4_binary.REVISION
        if model == GGUF_Q5:
            repo, rev = GGUF_Q5_REPO, GGUF_Q5_REVISION
        download(repo, rev, gguf_weights_directory(directory, model, True), model)
        try:
            with closing(GGUFRunner(directory, model_name=model, t4_cli=True)) as runner:
                runner.probe()
            write_marker(directory / "model.txt", "t4-cli " + model)
            return
        except RuntimeError as exc:
            if model == candidates[-1] or not MEMORY_ERROR.search(str(exc)):
                raise
            print("The image check exceeded the available GPU memory. Trying a smaller GGUF.", flush=True)


@contextmanager
def install_lock():
    # Install and Update can run in different processes against the same venv.
    with (Path(sys.prefix) / "install.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def setup():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("The installer requires Python 3.12 in the Pinokio environment.")
    kind, sm, driver = select_backend()
    target = MODELS / kind
    # Applies clip paths to the exported SVG's shapes, for viewers without
    # clip-path support; the ComfyUI environment gets it with its own install.
    install(PATHOPS)
    if kind == "mlx":
        install("mlx-vlm==0.8.1", "mlx==0.32.5", "transformers==5.24.1")
        precision = mlx_precision()
        print(f"Downloading the {precision} MLX weights.", flush=True)
        download(*MLX_WEIGHTS[precision], target / precision)
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("MLX needs an available Apple Metal device.")
        import mlx_runner  # noqa: F401  (imports mlx-vlm)
        write_marker(target / "weights.txt", precision)
        for name in MLX_OLD_FILES:
            (target / name).unlink(missing_ok=True)
    elif kind == "comfy":
        from comfy_runner import prepare
        kind = prepare(target, sm, driver)
    else:
        prepare_gguf(target, sm, driver)
    write_marker(Path(sys.prefix) / "ready", kind)
    print("Installed Unlimited SVG (" + kind + ").", flush=True)


if __name__ == "__main__":
    try:
        with install_lock():
            setup()
    except Exception as exc:
        sys.exit(f"Error: {exc}")
