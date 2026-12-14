"""Run Unlimited-SVG with a resident local llama.cpp server."""
import atexit
import base64
import codecs
import http.client
import io
import json
import re
import secrets
import subprocess
import time
from collections import deque
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Thread

from PIL import Image, ImageOps

from gguf_engine import server_environment, server_executable
from setup_backend import (
    GGUF_FULL_BATCH_MIB, GGUF_Q5, GGUF_PROJECTOR, GGUF_SERVER_PROJECTOR, MEMORY_ERROR,
    gguf_environment, gguf_executable, gguf_device, gguf_model_selection, gguf_weights_directory,
)


def _prepare(image):
    return ImageOps.pad(image, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))


class GGUFRunner:
    def __init__(self, directory, model_name=None, device=None, t4_cli=False):
        self.directory = Path(directory)
        self.model_name = model_name
        self.t4_cli = t4_cli
        self.device = device
        self.process = None
        self.reader = None
        self.port = None
        self.marker = None
        self.log = deque(maxlen=16)
        self.memory_error = ""
        self.key = secrets.token_urlsafe(32)

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        name = self.model_name
        started = time.monotonic()
        device, free = gguf_device(self.directory) if self.device is None else (self.device, None)
        command = [
            str(server_executable(self.directory)), "-m", str(self.directory / name),
            "--mmproj", str(self.directory / GGUF_SERVER_PROJECTOR),
            "--host", "127.0.0.1", "--port", "0", "--no-ui", "--parallel", "1",
            "--device", device, "--mmproj-device", device, "-ngl", "99", "-fit", "off",
            "-c", "31232", "--flash-attn", "auto",
            "--no-warmup", "--cache-ram", "0", "--log-colors", "off",
        ]
        if free is not None and free < GGUF_FULL_BATCH_MIB:
            command.extend(["-b", "256", "-ub", "64"])
        # The server's router-child mode monitors stdin. A dead parent closes
        # this pipe on Windows and Linux, releasing the model even after a kill.
        environment = dict(server_environment(self.directory), LLAMA_SERVER_ROUTER_PORT="0",
                           LLAMA_SERVER_CHILD_ROLE="instance", LLAMA_API_KEY=self.key)
        proc = self.process = subprocess.Popen(
            command, env=environment, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        atexit.register(self.close)
        ready = Event()
        self.log.clear()
        self.memory_error = ""

        def read_log():
            try:
                with proc.stderr:
                    for line in proc.stderr:
                        self.log.append(line.rstrip()[-512:])
                        if MEMORY_ERROR.search(line):
                            self.memory_error = line.strip()[:512]
                        if not ready.is_set():
                            match = re.search(r"\blistening on http://127\.0\.0\.1:(\d+)\b", line)
                            if match:
                                self.port = int(match[1])
                                ready.set()
            finally:
                ready.set()

        self.reader = Thread(target=read_log, daemon=True)
        self.reader.start()
        if not ready.wait(300) or self.port is None:
            raise RuntimeError("GGUF server failed to start.")
        with self._request("/props") as response:
            self.marker = json.load(response)["media_marker"]
        if not self.marker:
            raise RuntimeError("GGUF server did not return its image marker.")
        print(f"GGUF loaded {name} on {device} in {time.monotonic() - started:.1f}s.", flush=True)

    @contextmanager
    def _request(self, path, payload=None):
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        body = json.dumps(payload).encode() if payload is not None else None
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)) as connection:
                connection.request("POST" if body is not None else "GET", path, body, headers)
                with connection.getresponse() as response:
                    if response.status != 200:
                        detail = response.read(2048).decode("utf-8", errors="replace")
                        raise RuntimeError(f"GGUF {path} returned HTTP {response.status}. {detail}")
                    yield response
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Lost connection to GGUF server. {exc}") from exc

    def _stream(self, payload, started):
        with self._request("/completion", payload) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                try:
                    event = json.loads(line[5:])
                except ValueError as exc:
                    raise RuntimeError("GGUF server returned an incomplete or invalid stream record.") from exc
                if "error" in event:
                    raise RuntimeError(f"GGUF conversion failed. {event['error']}")
                if event.get("content"):
                    yield event["content"]
                if event.get("stop"):
                    timings = event.get("timings", {})
                    if timings.get("predicted_per_second"):
                        print(f"GGUF image and prompt {timings['prompt_ms']/1000:.2f}s, "
                              f"generated {timings['predicted_n']} tokens in {timings['predicted_ms']/1000:.2f}s "
                              f"({timings['predicted_per_second']:.1f} tokens/s), "
                              f"request {time.monotonic() - started:.2f}s.", flush=True)
                    return
        raise RuntimeError("GGUF server closed the stream before generation finished.")

    def _complete(self, image, tokens, on_text=None):
        if self.model_name is None:
            try:
                self.model_name, self.t4_cli = gguf_model_selection(self.directory)
            except FileNotFoundError:
                if not gguf_executable(self.directory).is_file():
                    raise RuntimeError("GGUF installation is incomplete. Run Update in Pinokio.") from None
                # Previously installed Colab CLIs had no model marker.
                self.model_name, self.t4_cli = GGUF_Q5, True
        if self.t4_cli:
            return _cli_generate(self.directory, self.model_name, image, tokens, on_text)
        started = time.monotonic()
        buffer = io.BytesIO()
        _prepare(image).save(buffer, format="PNG")
        try:
            self._start()
            payload = {
                "prompt": {"prompt_string": self.marker + " SVG:",
                           "multimodal_data": [base64.b64encode(buffer.getbuffer()).decode("ascii")]},
                "temperature": 0, "n_predict": tokens, "stream": True, "cache_prompt": False,
            }
            parts = []
            with closing(self._stream(payload, started)) as stream:
                for text in stream:
                    parts.append(text)
                    if on_text is not None:
                        on_text(text)
            return "".join(parts)
        except RuntimeError as exc:
            self.close()
            diagnostics = "\n".join(line for line in (self.memory_error, *self.log) if line)
            raise RuntimeError(f"{exc}\n{diagnostics}".strip()) from exc
        except BaseException:
            # The next request gets a fresh slot after a disconnect or worker failure.
            self.close()
            raise

    def probe(self):
        # The second token exercises the one-token decode kernel after image prefill.
        if not self._complete(Image.new("RGB", (32, 32), "white"), 2).strip():
            raise RuntimeError("The GGUF image and token decoding check returned no output.")

    def generate(self, image, on_text=None):
        # -1: no limit but the model's 32k context; the model ends the drawing.
        return self._complete(image, -1, on_text)

    def close(self):
        if self.process is None:
            return
        atexit.unregister(self.close)
        proc = self.process
        try:
            try:
                with proc.stdin:
                    if proc.poll() is None:
                        proc.stdin.write("cmd_router_to_child:exit\n")
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if self.reader is not None:
                self.reader.join()
        finally:
            self.process = self.reader = self.port = self.marker = None


def _cli_generate(directory, model, image, tokens, on_text):
    started = time.monotonic()
    with TemporaryDirectory() as tmp, TemporaryFile() as diagnostics:
        prepared = Path(tmp) / "input.png"
        _prepare(image).save(prepared)
        device, free = gguf_device(directory, legacy=True)
        weights = gguf_weights_directory(directory, model, True) / model
        command = [
            str(gguf_executable(directory)), "-m", str(weights),
            "--mmproj", str(directory / GGUF_PROJECTOR), "--image", str(prepared),
            "-p", " SVG:", "--chat-template", "deepseek-ocr", "--temp", "0",
            "-n", str(tokens), "-c", "32768", "--flash-attn", "off", "-ngl", "99", "--no-warmup",
            "--device", device, "--mmproj-device", device, "-fit", "off",
        ]
        if free < GGUF_FULL_BATCH_MIB:
            command.extend(["-b", "256", "-ub", "64"])
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=diagnostics, env=gguf_environment(directory)) as proc:
            decoder = codecs.getincrementaldecoder("utf-8")()
            parts = []
            try:
                while True:
                    data = proc.stdout.read1(32768)
                    text = decoder.decode(data, final=not data)
                    if text:
                        parts.append(text)
                        if on_text is not None:
                            on_text(text)
                    if not data:
                        break
                if proc.wait():
                    diagnostics.seek(0)
                    log = diagnostics.read().decode("utf-8", errors="replace")
                    memory = next((line[:512] for line in log.splitlines() if MEMORY_ERROR.search(line)), "")
                    detail = (memory + "\n" + log[-4096:]).strip()
                    raise RuntimeError(f"GGUF conversion failed (exit {proc.returncode}). {detail}")
                diagnostics.seek(max(0, diagnostics.tell() - 4096))
                for line in diagnostics.read().decode("utf-8", errors="replace").splitlines():
                    if re.search(r"\beval time\s*=", line):
                        print(line.strip(), flush=True)
                print(f"GGUF CLI {model} on {device}, request {time.monotonic() - started:.2f}s.", flush=True)
            finally:
                if proc.poll() is None:
                    proc.kill()
            return "".join(parts)
