"""Check PSF normalization, convolution alignment, and the public CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from reconstruct import forward_model, point_spread_function


class SyntheticOpticsTest(unittest.TestCase):
    def test_psf_normalization_and_alignment(self):
        psf = point_spread_function(48, defocus=1.8)
        self.assertTrue((psf >= 0).all().item())
        self.assertAlmostEqual(psf.sum().item(), 1.0, places=6)
        impulse = torch.zeros_like(psf)
        impulse[24, 24] = 1.0
        transfer = torch.fft.rfft2(torch.fft.ifftshift(psf))
        torch.testing.assert_close(forward_model(impulse, transfer), psf, atol=1e-6, rtol=1e-5)

    def test_cli(self):
        script = Path(__file__).with_name("reconstruct.py")
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, str(script), "--output", folder],
                check=True,
                capture_output=True,
                timeout=90,
            )
            directory = Path(folder)
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf8"))
            self.assertLess(metrics["final_measurement_mse"], metrics["initial_measurement_mse"])
            self.assertLess(
                metrics["reconstruction_vs_synthetic_truth_mse"],
                metrics["mean_observation_vs_synthetic_truth_mse"],
            )
            for name in ("object", "observation_a", "observation_b", "reconstruction", "comparison"):
                self.assertTrue((directory / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
