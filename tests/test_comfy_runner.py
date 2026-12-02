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
