"""Tests de degrade : forme, intervalle, reproductibilité de la graine."""
import unittest
from pathlib import Path

import torch

from utils.degrade import degrade

RACINE = Path(__file__).resolve().parents[1]
CONFIG = str(RACINE / "configs" / "data.yaml")


class TestDegrade(unittest.TestCase):
    def setUp(self):
        self.hr = torch.rand(3, 128, 128)

    def test_bicubique_forme_et_plage(self):
        lr = degrade(self.hr, "bicubic", config_path=CONFIG)
        self.assertEqual(tuple(lr.shape), (3, 32, 32))
        self.assertGreaterEqual(float(lr.min()), 0.0)
        self.assertLessEqual(float(lr.max()), 1.0)

    def test_graine_blur_reproductible(self):
        graine = 1234 + 7
        a = degrade(self.hr, "blur_noise", seed=graine, config_path=CONFIG)
        b = degrade(self.hr, "blur_noise", seed=graine, config_path=CONFIG)
        c = degrade(self.hr, "blur_noise", seed=1234 + 8, config_path=CONFIG)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))


if __name__ == "__main__":
    unittest.main()
