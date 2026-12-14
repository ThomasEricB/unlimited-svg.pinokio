"""Check install routing and activation of the isolated ComfyUI backend."""
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import comfy_runner as comfy


class ComfySetupTests(unittest.TestCase):
    def test_wheels_match_driver_and_architecture(self):
        for sm, driver, expected in [(80, "550.54", "cu126"), (89, "570.124", "cu128"),
                                     (120, "572.16", "cu128"), (120, "580.82", "cu130")]:
            with self.subTest(sm=sm, driver=driver):
                self.assertEqual(comfy.torch_packages(sm, driver)[0], expected)
        with self.assertRaisesRegex(RuntimeError, "Update the NVIDIA driver"):
            comfy.torch_packages(120, "560.94")

    def test_install_probes_in_selected_environment_before_marking_ready(self):
        with TemporaryDirectory() as temp, patch.object(sys, "prefix", temp), \
                patch.object(comfy, "checkout", return_value=Path(temp)), patch.object(comfy, "download"), \
                patch.object(comfy, "fetch"), \
                patch.object(comfy.subprocess, "run") as run:
            env = Path(temp) / "comfy-cu130"
            python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            python.parent.mkdir(parents=True)
            python.touch()
            directory = Path(temp) / "models"
            run.side_effect = [None, subprocess.CalledProcessError(1, "probe")]
            with self.assertRaises(subprocess.CalledProcessError):
                comfy.prepare(directory, 120, "580.82")
            self.assertFalse((env / "ready").exists())
            self.assertFalse((env / "gpu-sm").exists())
            run.side_effect = None
            self.assertEqual(comfy.prepare(directory, 120, "580.82"), env.name)
            install, probe = [c.args[0] for c in run.call_args_list[-2:]]
            self.assertIn("--only-binary", install)
            self.assertIn("cu130", install)
            self.assertEqual(probe, [str(python), comfy.__file__, str(directory), "120"])
            self.assertEqual((env / "gpu-sm").read_text(), "120")
            self.assertEqual((env / "ready").read_text(), "comfy")

    def test_windows_installs_the_triton_build_for_each_pytorch(self):
        for sm, driver in [(80, "550.54"), (89, "570.124"), (120, "580.82")]:
            with self.subTest(sm=sm, driver=driver):
                self.assertIn(comfy.torch_packages(sm, driver)[1], comfy.TRITON_WINDOWS)


class _Cache:
    def __init__(self):
        self.n, self.k = 0, None

    def _ensure_capacity(self, needed, k):
        pass


class _Ahead:
    """A fast decoder that answers with fixed tokens; logits row i is all i."""

    def __init__(self, tokens):
        import torch
        self.tokens, self.calls = tokens, []
        self.history = torch.arange(len(tokens), dtype=torch.float32)[:, None].repeat(1, 4)

    def run(self, logits, position, temperature=0.0, generator=None):
        self.calls.append((position, temperature))
        return list(self.tokens), self.history

    def feed(self, token, position):
        import torch
        return torch.full((4,), -1.0)


@unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "needs PyTorch")
class FastSessionTests(unittest.TestCase):
    def session(self, tokens):
        import torch
        session = object.__new__(comfy._Session)
        session.state = {"pos": 10, "layers": [_Cache(), _Cache()]}
        session.limit, session.tokens, session.temperature = 100, [], 0.0
        session._ahead, session._logits = None, torch.zeros(4)
        session.fast = _Ahead(tokens)
        return session

    def test_hands_out_tokens_decoded_ahead_one_by_one(self):
        import fast_decode
        tokens = [5, 6, 7, 8, 9, 10, 11, 12][:fast_decode.MULTI]
        session = self.session(tokens)
        for i, token in enumerate(tokens):
            self.assertEqual(session.step(), token)
            self.assertEqual(session.state["pos"], 11 + i)
            self.assertEqual(float(session.logits[0]), i)
        self.assertEqual(session.fast.calls, [(10, 0.0)])
        session.step()
        self.assertEqual(session.fast.calls, [(10, 0.0), (10 + fast_decode.MULTI, 0.0)])

    def test_a_new_temperature_decodes_again_from_the_position(self):
        session = self.session([5, 6, 7, 8, 9, 10, 11, 12])
        session.generator = object()
        session.step(), session.step()
        session.temperature = 0.6
        self.assertEqual(session.step(), 5)
        self.assertEqual(session.fast.calls, [(10, 0.0), (12, 0.6)])
        self.assertEqual(session.tokens, [5, 6, 5])

    def test_end_of_text_settles_before_it(self):
        session = self.session([5, 6, comfy.EOS_TOKEN, 8, 9, 10, 11, 12])
        self.assertEqual([session.step(), session.step(), session.step()], [5, 6, None])
        self.assertEqual((session.state["pos"], session.tokens), (12, [5, 6]))
        self.assertEqual(float(session.logits[0]), 1)
        self.assertEqual([cache.n for cache in session.state["layers"]], [12, 12])

    def test_rewind_into_tokens_decoded_ahead(self):
        session = self.session([5, 6, 7, 8, 9, 10, 11, 12])
        session.step()
        mark = session.light_mark()
        session.step(), session.step()
        session.rewind(mark)
        # A light mark feeds its last token again to get the logits back.
        self.assertEqual((session.state["pos"], session.tokens), (11, [5]))
        self.assertEqual(float(session.logits[0]), -1)
        self.assertIsNone(session._ahead)
        self.assertEqual([cache.n for cache in session.state["layers"]], [11, 11])


class DefsGuardTests(unittest.TestCase):
    DEFS = '<svg><defs><linearGradient id="skin"/><radialGradient id="glow"/></defs>'

    def test_finds_a_reference_to_an_id_defined_nowhere(self):
        guard = comfy._DefsGuard()
        text = self.DEFS + '<path fill="url(#skin)"/><path fill="url(#hair)"/>'
        match, candidates, stale = guard._wrong(text)
        self.assertFalse(stale)
        self.assertEqual((match.group(2), candidates), ("hair", ["skin", "glow"]))
        self.assertIsNone(guard._wrong(text))

    def test_offers_only_ids_of_the_kind_the_attribute_takes(self):
        defs = '<svg><defs><linearGradient id="skin"/><filter id="blur"/><clipPath id="c"/></defs>'
        for tail, expected in [('<path fill="url(#hair)"/>', ["skin"]), ('<g filter="url(#soft)"/>', ["blur"]),
                               ('<g style="clip-path:url(#d)"/>', ["c"]), ('<use href="#x"/>', ["skin", "blur", "c"])]:
            with self.subTest(tail=tail):
                self.assertEqual(comfy._DefsGuard()._wrong(defs + tail)[1], expected)
        self.assertIsNone(comfy._DefsGuard()._wrong(defs + '<g mask="url(#m)"/>'))

    def test_leaves_defined_and_unfinished_references(self):
        for tail in ['<path fill="url(#glow)"/>', '<path fill="url(#ha', '<g id="hair"/><use href="#hair"/>']:
            with self.subTest(tail=tail):
                self.assertIsNone(comfy._DefsGuard()._wrong(self.DEFS + tail))

    def test_waits_for_the_end_of_defs(self):
        self.assertIsNone(comfy._DefsGuard()._wrong('<svg><defs><linearGradient id="a" href="#b"/>'))


@unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "needs PyTorch")
class LikeliestTests(unittest.TestCase):
    def test_scores_every_token_of_each_id(self):
        import torch

        class Encoded:
            def __init__(self, ids):
                self.ids = ids

        class Session:
            # Token 1 starts both ids; after it, token 3 is far likelier than 2.
            tok = type("Tok", (), {"encode": staticmethod(
                lambda text, add_special_tokens: Encoded({"ab)": [1, 2], "ac)": [1, 3]}[text]))})

            def __init__(self):
                self.fed = []

            @property
            def logits(self):
                return torch.tensor([0.0, 5.0, 0.0, 4.0]) if self.fed else torch.tensor([0.0, 5.0, 0.0, 0.0])

            def mark(self):
                return list(self.fed)

            def rewind(self, mark):
                self.fed = list(mark)

            def feed(self, ids):
                self.fed += ids

        session = Session()
        self.assertEqual(comfy._likeliest(session, ["ab", "ac"], ")"), "ac")
        self.assertEqual(session.fed, [])
