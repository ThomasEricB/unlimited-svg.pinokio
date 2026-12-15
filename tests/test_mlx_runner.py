import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import mlx_runner


class Token:
    """A decoded token id standing in for an MLX array."""

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def __getitem__(self, index):
        return self


def fake_modules(clear_cache):
    """mlx.core and tokenizers.decoders stand-ins, so the test needs no MLX."""
    core = ModuleType("mlx.core")
    core.argmax = lambda logits, axis: logits
    core.eval = lambda *arrays: None
    core.clear_cache = clear_cache
    mlx = ModuleType("mlx")
    mlx.core = core
    decoders = ModuleType("tokenizers.decoders")
    decoders.DecodeStream = lambda skip_special_tokens: SimpleNamespace(step=lambda tokenizer, token: str(token))
    tokenizers = ModuleType("tokenizers")
    tokenizers.decoders = decoders
    return {"mlx": mlx, "mlx.core": core, "tokenizers": tokenizers, "tokenizers.decoders": decoders}


class GenerateTest(unittest.TestCase):
    def runner(self, room):
        runner = mlx_runner.MLXRunner.__new__(mlx_runner.MLXRunner)
        output = SimpleNamespace(logits=Token(5))
        runner.model = SimpleNamespace(language_model=lambda token, cache: output)
        runner.processor = SimpleNamespace(tokenizer=SimpleNamespace(backend_tokenizer=None))
        cache = [SimpleNamespace(offset=mlx_runner.CONTEXT - room)]
        runner._prefill = lambda image: (Token(5), cache)
        return runner

    def test_the_buffer_cache_is_cleared_while_decoding(self):
        clear_cache = Mock()
        with patch.dict(sys.modules, fake_modules(clear_cache)):
            text = self.runner(room=600).generate(Image.new("RGB", (4, 2)))
        self.assertEqual(text, "5" * 600)
        self.assertEqual(clear_cache.call_count, 600 // mlx_runner.CLEAR_EVERY)

    def test_a_short_drawing_never_clears_the_cache(self):
        clear_cache = Mock()
        with patch.dict(sys.modules, fake_modules(clear_cache)):
            text = self.runner(room=600).generate(Image.new("RGB", (4, 2)), max_tokens=100)
        self.assertEqual(text, "5" * 100)
        clear_cache.assert_not_called()
