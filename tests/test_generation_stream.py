import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from convert import Converter, _SVGPreview


class TokenHistory:
    def __init__(self, ids, reads):
        self.ids = ids
        self.shape = (1, len(ids))
        self.reads = reads

    def __getitem__(self, index):
        row, selection = index
        assert row == 0
        self.reads.append(self.ids[selection])
        return SimpleNamespace(tolist=lambda: self.ids[selection])


class ByteTokenizer:
    eos_token_id = 256

    def decode(self, ids):
        return bytes(ids).decode("utf-8", "replace")


class GenerationStreamTests(unittest.TestCase):
    def test_split_unicode_and_replacement_characters(self):
        tokenizer = ByteTokenizer()
        for data in [b"<svg/>", "😀�界�".encode(), b"\xe2\x82\xffZ\xf0\x9f"]:
            for batch_size in (1, 2, 3, 5):
                chunks = []
                preview = _SVGPreview(tokenizer, chunks.append, 2)
                ids = [97, 98, *data, tokenizer.eos_token_id]
                for stop in range(2, len(ids), batch_size):
                    preview.flush(TokenHistory(ids[:stop], []))
                preview.flush(TokenHistory(ids, []), final=True)
                self.assertEqual("".join(chunks), data.decode("utf-8", "replace"))

    def test_nvidia_samples_new_ids_and_restores_generation_after_disconnect(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>😀</text></svg>'
        prompt = [97, 98]
        scores = object()
        processors = [lambda ids, scores: scores]
        stopping = object()
        reads = []
        clock = 0.0

        def generate(inputs, *, logits_processor, stopping_criteria):
            nonlocal clock
            self.assertIs(stopping_criteria, stopping)
            self.assertIs(logits_processor[0], processors[0])
            ids = list(inputs.ids)
            for token in [*svg.encode(), ByteTokenizer.eos_token_id]:
                clock += 0.01
                for process in logits_processor:
                    self.assertIs(process(TokenHistory(ids, reads), scores), scores)
                ids.append(token)
            return TokenHistory(ids, reads)

        def infer_svg_text(model, tokenizer, image, limit):
            self.assertEqual(limit, 30000)
            result = model.generate(TokenHistory(prompt, reads), logits_processor=processors,
                                    stopping_criteria=stopping)
            return tokenizer.decode(result.ids[len(prompt):-1]), 1, 0

        with patch.dict(sys.modules, {"experiment": SimpleNamespace(infer_svg_text=infer_svg_text)}), \
                patch("convert.monotonic", side_effect=lambda: clock):
            for kind in ("fp8", "fp16"):
                converter = Converter.__new__(Converter)
                converter.kind = kind
                converter.processor = ByteTokenizer()
                converter.model = SimpleNamespace(generate=generate)
                chunks = []
                reads.clear()
                self.assertEqual(converter.generate(None, chunks.append), svg.encode())
                self.assertEqual("".join(chunks), svg)
                self.assertGreater(len(chunks), 1)
                self.assertLess(len(reads), 10)
                self.assertEqual([token for group in reads for token in group], [*svg.encode(), 256])
                self.assertEqual(len(processors), 1)
                self.assertIs(converter.model.generate, generate)

                def disconnect(_text):
                    raise BrokenPipeError

                with self.assertRaises(BrokenPipeError):
                    converter.generate(None, disconnect)
                self.assertIs(converter.model.generate, generate)
                reads.clear()
                self.assertEqual(converter.generate(None), svg.encode())
                self.assertEqual(reads, [])

    def test_mlx_streams_the_runner_text_and_returns_the_svg(self):
        chunks = ['<svg xmlns="http://www.w3.org/2000/svg">', "<path/>", "</svg>"]
        received = []

        def generate(image, on_text):
            self.assertEqual(image.size, (4, 2))
            for index, text in enumerate(chunks):
                on_text(text)
                self.assertEqual(received, chunks[:index + 1])
            return "".join(chunks)

        converter = Converter.__new__(Converter)
        converter.kind, converter.model = "mlx", SimpleNamespace(generate=generate)
        result = converter.generate(Image.new("RGB", (4, 2)), received.append)
        self.assertEqual(result, "".join(chunks).encode())
