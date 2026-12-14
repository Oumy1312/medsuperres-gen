"""Tests des pertes L1 et LSGAN."""
import unittest

import torch

from models.losses import perte_l1, perte_lsgan_discriminateur, perte_lsgan_generateur


class TestPertes(unittest.TestCase):
    def test_l1_nulle_si_identiques(self):
        image = torch.rand(2, 3, 8, 8)
        self.assertEqual(float(perte_l1()(image, image)), 0.0)

    def test_lsgan_nulle_si_discrimination_parfaite(self):
        reel = torch.ones(2, 1, 4, 4)
        faux = torch.zeros(2, 1, 4, 4)
        self.assertEqual(float(perte_lsgan_discriminateur(reel, faux)), 0.0)

    def test_lsgan_generateur_nulle_si_predit_reel(self):
        pred = torch.ones(2, 1, 4, 4)
        self.assertEqual(float(perte_lsgan_generateur(pred)), 0.0)

    def test_combinaison_l1_et_adv(self):
        image = torch.zeros(1, 3, 4, 4)
        cible = torch.ones(1, 3, 4, 4)
        l1 = perte_l1()(image, cible)
        adv = perte_lsgan_generateur(torch.zeros(1, 1))
        lamb = 1e-3
        total = l1 + lamb * adv
        self.assertAlmostEqual(float(total), float(l1) + lamb * float(adv))


if __name__ == "__main__":
    unittest.main()
