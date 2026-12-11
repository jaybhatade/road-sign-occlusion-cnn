"""Regression checks for paired views and the positive-class metric convention."""

import unittest

import torch
from PIL import Image
from torch import nn

from data import SignViews
from train import evaluate


class PipelineTests(unittest.TestCase):
    def test_paired_views(self):
        views = SignViews([(Image.new("RGB", (40, 36), "white"), 7)], seed=42, paired=True)
        clean, clean_class, clean_flag = views[0]
        covered, covered_class, covered_flag = views[1]
        self.assertEqual((clean_class, covered_class, clean_flag, covered_flag), (7, 7, 0, 1))
        self.assertFalse(torch.equal(clean, covered))
        self.assertTrue(torch.equal(covered, views[1][0]))

    def test_precision_and_recall(self):
        class FixedPredictions(nn.Module):
            def forward(self, images):
                return torch.ones(5, 1), torch.tensor([1, 1, 1, -1, -1])

        batch = (torch.zeros(5, 3, 32, 32), torch.zeros(5), torch.tensor([1, 0, 0, 1, 0]))
        scores = evaluate(FixedPredictions(), [batch], "cpu")
        self.assertAlmostEqual(scores["occlusion_precision"], 1 / 3)
        self.assertAlmostEqual(scores["occlusion_recall"], 1 / 2)


if __name__ == "__main__":
    unittest.main()
