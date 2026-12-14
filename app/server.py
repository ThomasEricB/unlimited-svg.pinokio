"""Loopback-only web UI and raw-image conversion API."""
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from urllib.parse import parse_qs, urlsplit

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from convert import PREVIEW_INTERVAL, ConversionError, Converter, read_image
from setup_backend import MEMORY_ERROR

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {
    "/index.html": "text/html; charset=utf-8",
    "/style.css": "text/css; charset=utf-8",
    "/ui.js": "text/javascript; charset=utf-8",
    "/live-preview.js": "text/javascript; charset=utf-8",
    "/mark.svg": "image/svg+xml",
    "/geist.woff2": "font/woff2",
}
MAX_BYTES = 20 * 1024 * 1024
try:
    converter = Converter()
except RuntimeError as exc:
    if __name__ == "__main__":
        sys.exit(f"Error: {exc}")
    raise
worker = ThreadPoolExecutor(max_workers=1)
busy = Lock()
# Set by POST /api/finish: the running repair stops and returns its drawing so far.
finish = Event()


class Handler(BaseHTTPRequestHandler):
    def headers_for(self, status, mime, length=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        if length is None:
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.close_connection = True
        else:
            self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'none'")
        self.end_headers()

    def send(self, status, body, mime):
        self.headers_for(status, mime, len(body))
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def reply(self, status, **fields):
        self.send(status, json.dumps(fields).encode(), "application/json")

    def record(self, **fields):
        self.wfile.write(json.dumps(fields, ensure_ascii=False).encode("utf-8") + b"\n")
        self.wfile.flush()

    def stream_image(self, image, candidates, clean=False):
        pending = []
        lock = Lock()
        closed = False

        def collect(text):
            with lock:
                if closed:
                    raise BrokenPipeError("Preview client disconnected")
                pending.append(text)

        def rewind(length):
            # Keep the rewind in order with the text around it: the client
            # cuts its preview text back to `length` characters.
            with lock:
                if closed:
                    raise BrokenPipeError("Preview client disconnected")
                pending.append({"rewind": length})

        def status(message):
            with lock:
                if closed:
                    raise BrokenPipeError("Preview client disconnected")
                pending.append({"status": message})

        # The cleaning option goes only when set, so it defaults where it is defined.
        options = {"clean": True} if clean else {}
        generation = worker.submit(converter.generate, image, collect, rewind, status, finish, candidates, **options)
        try:
            while True:
                done, _ = wait((generation,), timeout=PREVIEW_INTERVAL)
                with lock:
                    batch, pending = pending, []
                # Only the HTTP thread touches the socket. The worker can keep
                # generating while this batch is sent, even to a slow client.
                text = []
                for item in batch:
                    if isinstance(item, str):
                        text.append(item)
                        continue
                    if text:
                        self.record(text="".join(text))
                        text = []
                    self.record(**item)
                if text:
                    self.record(text="".join(text))
                if done:
                    return generation.result()
        finally:
            with lock:
                closed = True
            # On disconnect, let the worker unwind before releasing the GPU.
            wait((generation,))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self.reply(200, backend=converter.kind, variant=converter.variant, busy=busy.locked(),
                              max_candidates=converter.max_candidates)
        if path == "/":
            path = "/index.html"
        if path not in ASSETS:
            return self.reply(404, error="Page not found.")
        asset = STATIC / path[1:]
        self.send(200, asset.read_bytes(), ASSETS[path])

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/api/finish":
            # Only meaningful while a conversion runs; harmless otherwise.
            if busy.locked():
                finish.set()
            return self.reply(200, finishing=busy.locked())
        if path != "/api/convert":
            return self.reply(404, error="Unknown endpoint.")
        query = parse_qs(urlsplit(self.path).query)
        try:
            candidates = int(query.get("candidates", ["1"])[0])
        except ValueError:
            candidates = 0
        clean = query.get("clean", ["0"])[0] in ("1", "true", "yes")
        if not 1 <= candidates <= converter.max_candidates:
            return self.reply(400, error=f"candidates must be a whole number from 1 to {converter.max_candidates}.")
        if self.headers.get_content_type() not in {"image/png", "image/jpeg", "image/webp", "application/octet-stream"}:
            return self.reply(415, error="Send a PNG, JPEG, or WebP image.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size > MAX_BYTES:
            return self.reply(413, error="Choose an image smaller than 20 MiB.")
        if size < 1:
            return self.reply(400, error="Send one image with a Content-Length header.")
        if not busy.acquire(blocking=False):
            return self.reply(409, error="Another conversion is running. Try again when it finishes.")
        finish.clear()
        try:
            try:
                self.connection.settimeout(60)
                image = read_image(self.rfile.read(size))
            except (ValueError, TimeoutError) as exc:
                return self.reply(400, error=str(exc))
            self.convert_image(image, candidates, clean)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            # A preview client closed during generation. The worker unwinds
            # before releasing the lock so another request can reuse the model.
            pass
        finally:
            busy.release()

    def convert_image(self, image, candidates=1, clean=False):
        streaming = "application/x-ndjson" in self.headers.get("Accept", "").lower()
        if streaming:
            self.headers_for(200, "application/x-ndjson; charset=utf-8")
        try:
            if streaming:
                svg = self.stream_image(image, candidates, clean)
                self.record(svg=svg.decode("utf-8"))
            else:
                options = {"clean": True} if clean else {}
                svg = worker.submit(converter.generate, image, None, None, None, finish, candidates,
                                    **options).result()
                self.send(200, svg, "image/svg+xml")
            return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            raise
        except ConversionError as exc:
            code, error = 422, str(exc)
        except Exception as exc:
            traceback.print_exc()
            if MEMORY_ERROR.search(str(exc)):
                code, error = 503, "GPU memory is full. Close other GPU apps and retry."
            else:
                code, error = 500, "Conversion failed. Check the Pinokio terminal for details."
        if streaming:
            self.record(error=error)
        else:
            self.reply(code, error=error)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
