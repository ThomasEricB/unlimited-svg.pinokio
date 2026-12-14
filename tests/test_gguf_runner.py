import base64
import io
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from convert import Converter


@unittest.skipIf(os.name == "nt", "The pinned GGUF executable is a Linux program.")
class GGUFRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.executable = self.directory / "fake-runner"
        self.image = Image.new("RGB", (40, 20), "white")
        with patch("convert.backend", return_value="gguf"):
            self.converter = Converter()
        self.converter.directory = self.directory
        patcher = patch("gguf_runner.gguf_executable", return_value=self.executable)
        patcher.start()
        self.addCleanup(patcher.stop)
        memory = patch("gguf_runner.gguf_device", return_value=("CUDA0", 14912))
        self.free_mib = memory.start()
        self.addCleanup(memory.stop)

    def test_low_memory_uses_smaller_batches_with_the_full_token_budget(self):
        self.make_runner("""
import sys
args = sys.argv
assert args[args.index('-c')+1] == '32768' and args[args.index('-n')+1] == '-1'
compact = '-ub' in args
if compact:
    assert args[args.index('-b')+1] == '256' and args[args.index('-ub')+1] == '64'
print('<svg xmlns="http://www.w3.org/2000/svg"><text>' + str(compact) + '</text></svg>')
""")
        self.free_mib.return_value = ("CUDA0", 7663)
        self.assertIn(b">True<", self.converter.generate(self.image))
        self.free_mib.return_value = ("CUDA0", 14912)
        self.assertIn(b">False<", self.converter.generate(self.image))

    def test_prebuilt_cli_probe_then_streams_persisted_q4_on_selected_device(self):
        from gguf_runner import GGUFRunner
        from setup_backend import GGUF_Q4
        from t4_binary import REVISION

        self.free_mib.return_value = ("CUDA1", 7000)
        self.make_runner(f"""
import sys
from pathlib import Path
args = sys.argv
assert args[args.index('--device')+1] == args[args.index('--mmproj-device')+1] == 'CUDA1'
assert Path(args[args.index('-m')+1]) == Path({str(self.directory)!r}) / {REVISION!r} / {GGUF_Q4!r}
if args[args.index('-n')+1] == '2':
    print('<svg')
else:
    assert args[args.index('-n')+1] == '-1'
    print('<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>')
""")
        GGUFRunner(self.directory, model_name=GGUF_Q4, t4_cli=True).probe()
        (self.directory / "model.txt").write_text("t4-cli " + GGUF_Q4)
        chunks = []
        result = self.converter.generate(self.image, chunks.append)
        self.assertEqual("".join(chunks).strip(), result.decode())

    def make_runner(self, source):
        self.executable.write_text(f"#!{sys.executable}\n" + source)
        self.executable.chmod(0o700)

    def test_live_chunks_produce_the_downloadable_svg(self):
        self.make_runner(r'''
import os, sys, time
from PIL import Image
with Image.open(sys.argv[sys.argv.index("--image") + 1]) as image:
    assert image.size == (2048, 2048) and image.getpixel((0, 0)) == (127, 127, 127)
os.write(1, b'\n<svg xmlns="http://www.w3.org/2000/svg"><text>\xe2')
time.sleep(.05)
os.write(1, b'\x82\xac</text></svg>\n')
''')
        chunks = []
        svg = self.converter.generate(self.image, chunks.append)
        self.assertEqual(svg.decode(), "".join(chunks).strip())
        self.assertIn("€", svg.decode())
        self.assertEqual(svg, self.converter.generate(self.image))

    def test_disconnect_reaps_the_runner(self):
        pid_file = self.directory / "pid"
        self.make_runner(f"""
import os, time
from pathlib import Path
Path({str(pid_file)!r}).write_text(str(os.getpid()))
os.write(1, b'<svg>')
time.sleep(60)
""")
        def disconnected(_text):
            raise BrokenPipeError()
        with self.assertRaises(BrokenPipeError):
            self.converter.generate(self.image, disconnected)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)


class ResidentRunnerTests(unittest.TestCase):
    def setUp(self):
        import gguf_runner

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        (self.directory / "model.txt").write_text("weights.gguf")
        self.image = Image.new("RGB", (40, 20), "red")
        self.runner = gguf_runner.GGUFRunner(self.directory)
        self.addCleanup(self.runner.close)
        self.start_server = self.mock("subprocess.Popen", side_effect=self.fake_process)
        self.free = self.mock("gguf_device", return_value=("CUDA1", 7663))
        self.mock("server_executable", return_value=self.directory / "llama-server")
        self.mock("server_environment", return_value={})
        self.mock("gguf_model_selection", return_value=("weights.gguf", False))
        self.connect = self.mock("http.client.HTTPConnection", side_effect=self.connection)
        self.requests = []
        self.chunks = ['<svg xmlns="http://www.w3.org/2000/svg">', "<text>€</text></svg>"]
        self.finished = True
        self.processes = []
        self.worker_log = "srv listening on http://127.0.0.1:38271\n"

    def mock(self, name, **options):
        patcher = patch("gguf_runner." + name, **options)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def fake_process(self, args, **options):
        self.assertEqual(args[args.index("--device") + 1], "CUDA1")
        self.assertEqual(args[args.index("--mmproj-device") + 1], "CUDA1")
        self.assertEqual(args[args.index("--flash-attn") + 1], "auto")
        self.assertEqual(args[args.index("-ngl") + 1], "99")
        self.assertEqual(args[args.index("-fit") + 1], "off")
        self.assertEqual(args[args.index("--port") + 1], "0")
        self.assertEqual(args[args.index("-c") + 1], "31232")
        self.assertEqual(options["env"]["LLAMA_SERVER_ROUTER_PORT"], "0")
        self.assertEqual(options["env"]["LLAMA_SERVER_CHILD_ROLE"], "instance")
        proc = Mock()
        proc.stderr = io.StringIO(self.worker_log)
        proc.stdin = io.StringIO()
        proc.poll.return_value = None
        self.processes.append(proc)
        return proc

    def connection(self, host, port, timeout):
        self.assertEqual((host, port), ("127.0.0.1", 38271))
        connection = Mock()

        def respond():
            method, path, body, headers = connection.request.call_args.args
            self.assertEqual(headers["Authorization"], "Bearer " + self.start_server.call_args.kwargs["env"]["LLAMA_API_KEY"])
            if path == "/props":
                self.assertEqual(method, "GET")
                data = b'{"media_marker": "<dynamic-marker>"}'
            else:
                self.assertEqual((method, path), ("POST", "/completion"))
                payload = json.loads(body)
                self.requests.append(payload)
                events = [{"content": chunk, "stop": False} for chunk in self.chunks]
                if self.finished:
                    events.append({"content": "", "stop": True})
                data = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            response = io.BytesIO(data)
            response.status = 200
            return response

        connection.getresponse.side_effect = respond
        return connection

    def test_same_server_streams_valid_svg_and_distinct_images(self):
        from convert import extract_svg

        chunks = []
        svg = self.runner.generate(self.image, chunks.append)
        self.assertEqual(chunks, self.chunks)
        self.assertEqual(extract_svg(svg).decode(), "".join(chunks))
        self.assertEqual(self.runner.generate(Image.new("RGB", (32, 32), "blue")), svg)
        self.assertEqual(self.start_server.call_count, 1)
        self.free.assert_called_once_with(self.directory)
        args = self.start_server.call_args.args[0]
        self.assertEqual(args[args.index("-ub") + 1], "64")
        self.assertEqual(args[args.index("-b") + 1], "256")
        first, second = self.requests
        self.assertEqual(first["prompt"]["prompt_string"], "<dynamic-marker> SVG:")
        self.assertEqual((first["temperature"], first["n_predict"], first["stream"], first["cache_prompt"]),
                         (0, -1, True, False))
        self.assertNotEqual(first["prompt"]["multimodal_data"], second["prompt"]["multimodal_data"])
        with Image.open(io.BytesIO(base64.b64decode(first["prompt"]["multimodal_data"][0]))) as image:
            self.assertEqual(image.size, (2048, 2048))
            self.assertEqual(image.getpixel((0, 0)), (127, 127, 127))
            self.assertEqual(image.getpixel((1024, 1024)), (255, 0, 0))

    def test_probe_covers_prefill_and_decode_without_a_committed_model_marker(self):
        import gguf_runner

        (self.directory / "model.txt").unlink()
        self.free.return_value = ("CUDA1", 16000)
        self.runner = gguf_runner.GGUFRunner(self.directory, model_name="test.gguf")
        self.addCleanup(self.runner.close)
        self.runner.probe()
        args = self.start_server.call_args.args[0]
        self.assertEqual(args[args.index("-m") + 1], str(self.directory / "test.gguf"))
        self.assertNotIn("-ub", args)
        self.assertEqual(self.requests[0]["n_predict"], 2)

    def test_disconnect_releases_worker_and_next_request_starts_a_new_one(self):
        def disconnected(_text):
            raise BrokenPipeError()

        with self.assertRaises(BrokenPipeError):
            self.runner.generate(self.image, disconnected)
        self.processes[0].wait.assert_called_once()
        self.assertIsNone(self.runner.process)
        self.assertEqual(self.runner.generate(self.image), "".join(self.chunks))
        self.assertEqual(self.start_server.call_count, 2)

    def test_truncated_stream_is_an_error_even_after_complete_looking_svg(self):
        self.finished = False
        with self.assertRaisesRegex(RuntimeError, "before generation finished"):
            self.runner.generate(self.image)
        self.assertIsNone(self.runner.process)

    def test_crash_during_image_probe_retains_gpu_allocation_error(self):
        self.worker_log += "cudaMalloc failed: out of memory\n" + "cleanup\n" * 32
        self.finished = False
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.runner.probe()
        self.assertIsNone(self.runner.process)
