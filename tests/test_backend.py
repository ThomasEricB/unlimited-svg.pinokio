"""Backend selection, model migration, and verification before marking an install ready."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import setup_backend as setup
from convert import Converter


class BackendTests(unittest.TestCase):
    def test_pinokio_targets_use_comfy_on_both_nvidia_platforms(self):
        for system, machine in (("linux", "x86_64"), ("win32", "AMD64")):
            for sm in (80, 86, 89, 90, 100, 120):
                with self.subTest(system=system, sm=sm), patch.object(sys, "platform", system), \
                        patch("platform.machine", return_value=machine), patch.object(setup.subprocess, "check_output", return_value=""):
                    with patch.dict(os.environ, {"SVG_GPU": "nvidia", "SVG_GPU_TARGET": f"sm_{sm}",
                                                 "SVG_GPU_DRIVER": "580.82.07"}, clear=True):
                        self.assertEqual(setup.select_backend(), ("comfy", sm, "580.82.07"))

    def test_mlx_and_unsupported_platforms(self):
        with patch.object(sys, "platform", "darwin"), patch("platform.machine", return_value="arm64"):
            self.assertEqual(setup.select_backend(), ("mlx", None, None))
        for system, machine, gpu in (("darwin", "x86_64", ""), ("linux", "aarch64", "nvidia"),
                                     ("win32", "AMD64", "amd")):
            with self.subTest(system=system), patch.object(sys, "platform", system), \
                    patch("platform.machine", return_value=machine), patch.dict(os.environ, {"SVG_GPU": gpu}):
                with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
                    setup.select_backend()

    def test_missing_pinokio_metadata(self):
        for target, listing, sm in [
            ("", "8.0, 550.54.15", 80),
            ("sm_86", "8.0, 550.54.15", 80),
            ("", "8.6, 550.54.15\n8.6, 550.54.15", 86),
            ("", "", None),
        ]:
            with self.subTest(target=target, listing=listing), patch.object(sys, "platform", "linux"), \
                    patch("platform.machine", return_value="x86_64"), \
                    patch.dict(os.environ, {"SVG_GPU_TARGET": target}, clear=True), \
                    patch.object(setup.subprocess, "check_output", return_value=listing):
                if sm is None:
                    with self.assertRaisesRegex(RuntimeError, "architecture and driver"):
                        setup.select_backend()
                else:
                    self.assertEqual(setup.select_backend(), ("comfy", sm, "550.54.15"))

    def test_mixed_gpu_compiler_target_follows_cuda_visibility(self):
        listing = "8.9, 580.82.07\n12.0, 580.82.07"
        for mask, target, visible, sm in (
            ("1", "sm_89", ["sm_120"], 120),
            ("1,0", "sm_89", ["sm_120", "sm_89"], 89),
            ("1,0", "", ["sm_120", "sm_89"], 120),
            (None, "sm_120", ["sm_89", "sm_120"], 120),
        ):
            env = {"SVG_GPU_TARGET": target}
            if mask is not None:
                env["CUDA_VISIBLE_DEVICES"] = mask
            with self.subTest(mask=mask, target=target), patch.object(sys, "platform", "linux"), \
                    patch("platform.machine", return_value="x86_64"), patch.dict(os.environ, env, clear=True), \
                    patch.object(setup.subprocess, "check_output", return_value=listing) as query, \
                    patch.object(setup, "cuda_visible_targets", return_value=visible) as enumerate_cuda:
                self.assertEqual(setup.select_backend(), ("comfy", sm, "580.82.07"))
                enumerate_cuda.assert_called_once()
                self.assertNotIn("--id", query.call_args.args[0])

    def test_single_uuid_queries_only_the_selected_physical_device(self):
        with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"), \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-abcd"}, clear=True), \
                patch.object(setup.subprocess, "check_output", return_value="12.0, 580.82.07") as query, \
                patch.object(setup, "cuda_visible_targets") as enumerate_cuda:
            self.assertEqual(setup.select_backend(), ("comfy", 120, "580.82.07"))
            self.assertEqual(query.call_args.args[0][-2:], ["--id", "GPU-abcd"])
            enumerate_cuda.assert_not_called()

    def test_explicitly_disabled_cuda_stops_before_hardware_probes(self):
        for visible in ("", "-1"):
            with self.subTest(visible=visible), patch.object(sys, "platform", "win32"), \
                    patch("platform.machine", return_value="AMD64"), \
                    patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}, clear=True), \
                    patch.object(setup.subprocess, "check_output") as query, \
                    self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES hides all"):
                setup.select_backend()
            query.assert_not_called()

    def test_resident_selection_reads_memory_of_matching_visible_device(self):
        devices = "  Device 0: RTX 5080, compute capability 12.0, VMM: yes\n  Device 1: Tesla T4, compute capability 7.5, VMM: yes\nAvailable devices:\n  CUDA0: RTX 5080 (16303 MiB, 13912 MiB free)\n"
        devices += "  CUDA1: Tesla T4 (14912 MiB, 4300 MiB free)\n"
        with patch("gguf_engine.server_sm", return_value=75) as compiled_sm, patch("gguf_engine.server_executable", return_value=Path("llama-server")), \
                patch("gguf_engine.server_environment", return_value={}), \
                patch.object(setup.subprocess, "check_output", return_value=devices) as run:
            self.assertEqual(setup.gguf_device(Path("/tmp/example")), ("CUDA1", 4300))
            compiled_sm.return_value = 120
            self.assertEqual(setup.gguf_device(Path("/tmp/example")), ("CUDA0", 13912))
            self.assertIn("--list-devices", run.call_args.args[0])
            run.return_value = "Available devices:\n"
            with self.assertRaisesRegex(RuntimeError, "sm_120"):
                setup.gguf_device(Path("/tmp/example"))
            run.side_effect = subprocess.CalledProcessError(1, "llama-server", output="CUDA driver mismatch")
            with self.assertRaisesRegex(RuntimeError, "CUDA driver mismatch"):
                setup.gguf_device(Path("/tmp/example"))

    def test_t4_prebuilt_fallback_selects_matched_legacy_files_and_commits_after_probe(self):

        for free, model in ((15000, setup.GGUF_Q5), (7000, setup.GGUF_Q4)):
            with self.subTest(free=free), TemporaryDirectory() as temp, \
                    patch.object(setup.t4_binary, "eligible", return_value=True), \
                    patch.object(setup.t4_binary, "prepare", return_value=("CUDA1", free)) as prebuilt, \
                    patch.object(setup, "install"), patch.object(setup, "download") as download, \
                    patch("gguf_runner.GGUFRunner") as runner:
                directory = Path(temp)
                (directory / "model.txt").write_text(setup.GGUF_Q8)
                runner.return_value.probe.side_effect = RuntimeError("image check rejected the CLI")
                with self.assertRaisesRegex(RuntimeError, "image check rejected"):
                    setup.prepare_gguf(directory, 75, "580.82.07")
                self.assertEqual(setup.gguf_model_selection(directory), (setup.GGUF_Q8, False))
                runner.return_value.probe.side_effect = None
                download.reset_mock()
                setup.prepare_gguf(directory, 75, "580.82.07")
                prebuilt.assert_called_with(directory, 75, "580.82.07")
                runner.assert_called_with(directory, model_name=model, t4_cli=True)
                self.assertEqual(setup.gguf_model_selection(directory), (model, True))
                projector = call(setup.t4_binary.REPO, setup.t4_binary.REVISION, directory, setup.GGUF_PROJECTOR)
                weights = (call(setup.GGUF_Q5_REPO, setup.GGUF_Q5_REVISION, directory, model)
                           if model == setup.GGUF_Q5 else
                           call(setup.t4_binary.REPO, setup.t4_binary.REVISION, directory / setup.t4_binary.REVISION, model))
                self.assertEqual(download.call_args_list, [projector, weights])

    def test_t4_requires_the_published_binary_to_match_the_host(self):
        listing = "7.5, 580.82.07"
        for system, libc, supported in (("linux", "2.39", True), ("linux", "2.35", False),
                                        ("win32", "2.39", False)):
            with self.subTest(system=system, libc=libc), patch.object(sys, "platform", system), \
                    patch("platform.machine", return_value="x86_64"), patch("platform.libc_ver", return_value=("glibc", libc)), \
                    patch.dict(os.environ, {}, clear=True), patch.object(setup.subprocess, "check_output", return_value=listing):
                if supported:
                    self.assertEqual(setup.select_backend(), ("gguf", 75, "580.82.07"))
                else:
                    with self.assertRaisesRegex(RuntimeError, "No supported prebuilt"):
                        setup.select_backend()

    def test_comfy_migration_changes_marker_only_after_success(self):
        with TemporaryDirectory() as temp, patch.object(sys, "prefix", temp), \
                patch.object(setup, "select_backend", return_value=("comfy", 120, "580.82.07")), \
                patch("comfy_runner.prepare") as prepare:
            marker = Path(temp) / "ready"
            marker.write_text("fp8")
            prepare.side_effect = RuntimeError("probe failed")
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                setup.setup()
            self.assertEqual(marker.read_text(), "fp8")
            prepare.side_effect = None
            prepare.return_value = "comfy-cu130"
            setup.setup()
            self.assertEqual(marker.read_text(), "comfy-cu130")
            self.assertEqual(setup.backend(), "comfy")

    def test_mlx_weights_follow_memory_and_older_installs_keep_theirs(self):
        for memory, expected in [(16 * 2**30, "8bit"), (24 * 2**30, "bf16"), (64 * 2**30, "bf16")]:
            pages = {"SC_PAGE_SIZE": 16384, "SC_PHYS_PAGES": memory // 16384}
            with self.subTest(memory=memory), patch.object(setup.os, "sysconf", pages.get, create=True):
                self.assertEqual(setup.mlx_precision(), expected)
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            self.assertEqual(setup.mlx_weights(directory), (directory, "8bit"))
            (directory / "weights.txt").write_text("bf16")
            self.assertEqual(setup.mlx_weights(directory), (directory / "bf16", "bf16"))

    def test_converter_reopens_previously_installed_backends(self):
        with TemporaryDirectory() as temp, patch.object(sys, "prefix", temp):
            marker = Path(temp) / "ready"
            for kind in ("mlx", "fp8", "fp16", "gguf"):
                marker.write_text(kind)
                converter = Converter()
                self.assertEqual(converter.kind, kind)
                self.assertEqual(converter.directory, setup.MODELS / kind)
            for kind in ("obsolete", ""):
                marker.write_text(kind)
                with self.assertRaisesRegex(RuntimeError, "Run Install"):
                    Converter()
