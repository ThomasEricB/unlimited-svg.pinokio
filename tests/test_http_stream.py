"""Exercise the streaming protocol without loading a model."""
import http.client
import importlib.util
import json
import sys
import threading
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from convert import ConversionError, Converter


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("svg_test_server", APP / "server.py")
        cls.server = importlib.util.module_from_spec(spec)
        with patch.object(Converter, "__init__", return_value=None):
            spec.loader.exec_module(cls.server)
        cls.server.converter.kind = "comfy"
        image = BytesIO()
        Image.new("RGB", (1, 1)).save(image, format="PNG")
        cls.png = image.getvalue()
        cls.httpd = cls.server.ThreadingHTTPServer(("127.0.0.1", 0), cls.server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.join()
        cls.httpd.server_close()
        cls.server.worker.shutdown()

    def post(self, query=""):
        conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        self.addCleanup(conn.close)
        conn.request("POST", "/api/convert" + query, body=self.png, headers={
            "Content-Type": "image/png", "Accept": "application/x-ndjson",
        })
        return conn.getresponse()

    def test_drawing_reaches_client_before_model_finishes(self):
        finish = threading.Event()
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="7"/></svg>'

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            on_text('<svg xmlns="http://www.w3.org/2000/svg">\n')
            if not finish.wait(5):
                raise AssertionError("Preview was buffered")
            return svg.encode()

        with patch.object(self.server.converter, "generate", side_effect=generate):
            try:
                response = self.post()
                self.assertEqual(response.status, 200)
                self.assertIn("application/x-ndjson", response.getheader("Content-Type"))
                self.assertIn("text", json.loads(response.readline()))
                self.assertEqual(self.post().status, 409)
            finally:
                finish.set()
            self.assertEqual(json.loads(response.read()), {"svg": svg})

    def test_candidates_reach_the_converter_within_its_limit(self):
        seen = []

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            seen.append(candidates)
            return b"<svg/>"

        with patch.object(self.server.converter, "generate", side_effect=generate):
            response = self.post("?candidates=3")
            self.assertEqual(json.loads(response.read()), {"svg": "<svg/>"})
            self.assertEqual(seen, [3])
            for query in ("?candidates=9", "?candidates=0", "?candidates=two"):
                with self.subTest(query=query):
                    response = self.post(query)
                    self.assertEqual(response.status, 400)
                    self.assertIn("candidates", json.loads(response.read())["error"])

    def test_paper_cleaning_is_off_unless_asked_for(self):
        seen = []

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1, clean=False):
            seen.append(clean)
            return b"<svg/>"

        with patch.object(self.server.converter, "generate", side_effect=generate):
            for query in ("", "?clean=1", "?clean=0"):
                self.assertEqual(json.loads(self.post(query).read()), {"svg": "<svg/>"})
        self.assertEqual(seen, [False, True, False])

    def test_generation_error_is_a_terminal_record(self):
        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            on_text("<svg>")
            raise ConversionError("Incomplete drawing")

        with patch.object(self.server.converter, "generate", side_effect=generate):
            records = [json.loads(line) for line in self.post().read().splitlines()]
        self.assertEqual(records, [{"text": "<svg>"}, {"error": "Incomplete drawing"}])

    def test_rewind_reaches_client_in_order(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"/>'

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            on_text("<svg>")
            on_text("</svg")
            on_rewind(5)
            on_text("<path/></svg>")
            return svg.encode()

        with patch.object(self.server.converter, "generate", side_effect=generate):
            records = [json.loads(line) for line in self.post().read().splitlines()]
        self.assertEqual(records, [{"text": "<svg></svg"}, {"rewind": 5},
                                   {"text": "<path/></svg>"}, {"svg": svg}])

    def test_status_streams_and_finish_reaches_a_running_repair(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"/>'
        started = threading.Event()

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            on_status("Repair round 1")
            started.set()
            if not finish_event.wait(5):
                raise AssertionError("Finish never arrived")
            return svg.encode()

        with patch.object(self.server.converter, "generate", side_effect=generate):
            response = self.post()
            self.assertTrue(started.wait(5))
            conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
            self.addCleanup(conn.close)
            conn.request("POST", "/api/finish")
            self.assertEqual(json.loads(conn.getresponse().read()), {"finishing": True})
            records = [json.loads(line) for line in response.read().splitlines()]
        self.assertEqual(records, [{"status": "Repair round 1"}, {"svg": svg}])
        self.assertFalse(self.server.busy.locked())

    def test_slow_writer_does_not_block_generation_or_lose_deltas(self):
        writing = threading.Event()
        resume = threading.Event()
        generated = threading.Event()
        chunks = ["<svg><text>"] + [f"{i}★ " for i in range(128)] + ["</text></svg>"]
        svg = "".join(chunks)
        record = self.server.Handler.record

        def slow_record(handler, **fields):
            if "text" in fields and not writing.is_set():
                writing.set()
                if not resume.wait(5):
                    raise AssertionError("Test did not release the writer")
            record(handler, **fields)

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            on_text(chunks[0])
            if not writing.wait(5):
                raise AssertionError("Initial preview never reached the writer")
            for chunk in chunks[1:]:
                on_text(chunk)
            generated.set()
            return svg.encode()

        with patch.object(self.server.Handler, "record", slow_record), \
                patch.object(self.server.converter, "generate", side_effect=generate):
            response = self.post()
            try:
                self.assertTrue(generated.wait(3), "Socket write held up inference")
            finally:
                resume.set()
            records = [json.loads(line) for line in response.read().splitlines()]
        self.assertEqual(records[-1], {"svg": svg})
        self.assertEqual("".join(record["text"] for record in records[:-1]), svg)
        self.assertEqual(len(records) - 1, 2, "The burst queued behind the first write should flush together")

    def test_disconnect_holds_busy_until_model_unwinds_then_allows_reuse(self):
        cancelling = threading.Event()
        finish_cleanup = threading.Event()
        cleaned_up = threading.Event()
        svg = "<svg/>"

        def generate(image, on_text, on_rewind=None, on_status=None, finish_event=None, candidates=1):
            if cleaned_up.is_set():
                return svg.encode()
            deadline = time.monotonic() + 5
            try:
                while time.monotonic() < deadline:
                    on_text("x")
                    time.sleep(0.01)
                raise AssertionError("Disconnected generation kept running")
            except BrokenPipeError:
                cancelling.set()
                finish_cleanup.wait(5)
                cleaned_up.set()
                raise

        with patch.object(self.server.converter, "generate", side_effect=generate):
            response = self.post()
            self.assertIn("text", json.loads(response.readline()))
            response.close()
            try:
                self.assertTrue(cancelling.wait(4), "Worker never saw the disconnect")
                self.assertEqual(self.post().status, 409)
            finally:
                finish_cleanup.set()
            self.assertTrue(cleaned_up.wait(3))
            self.assertTrue(self.server.busy.acquire(timeout=3), "Request never released the GPU")
            self.server.busy.release()
            retry = self.post()
            self.assertEqual(retry.status, 200)
            self.assertEqual(json.loads(retry.read()), {"svg": svg})
