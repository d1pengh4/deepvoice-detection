import unittest

import torch

from src.music_temporal import TemporalMusicHead


class TemporalTests(unittest.TestCase):
    def test_padding_invariance_and_gradient(self):
        torch.manual_seed(7)
        model = TemporalMusicHead(8, 4).eval()
        x = torch.randn(2, 9, 8, requires_grad=True)
        mask = torch.ones(2, 9, dtype=torch.bool)
        score = model(x, mask)
        extended = torch.cat([x, torch.randn(2, 5, 8) * 100], dim=1)
        extended_mask = torch.cat([mask, torch.zeros(2, 5, dtype=torch.bool)], dim=1)
        torch.testing.assert_close(score, model(extended, extended_mask))
        score.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_empty_is_rejected(self):
        model = TemporalMusicHead(8, 4)
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 8), torch.zeros(1, 3, dtype=torch.bool))


if __name__ == '__main__':
    unittest.main()
