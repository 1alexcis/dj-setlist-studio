import unittest

import numpy as np
import torch

from audio_ml import nearest, ranking_scores, scaled_baseline
from contrastive import AudioEncoder, contrastive_loss


class RetrievalTests(unittest.TestCase):
    def test_ap_and_precision_use_correct_denominators(self):
        precision, ap = ranking_scores([True, False, True, False, False], 2, 5)
        self.assertAlmostEqual(precision, 0.4)
        self.assertAlmostEqual(ap, (1 + 2 / 3) / 2)
        self.assertIsNone(ranking_scores([False] * 5, 0, 5)[1])

    def test_scaler_never_fits_on_heldout_features(self):
        features = np.array([[0, 0], [2, 2], [1000, 1000]], dtype=np.float32)
        _, scaler = scaled_baseline(features, [{"split": "train"}, {"split": "train"}, {"split": "test"}])
        np.testing.assert_array_equal(scaler.mean_, [1, 1])

    def test_recommendations_exclude_self_and_exact_audio_duplicates(self):
        vectors = np.array([[1, 0], [1, 0], [0.8, 0.2]], dtype=np.float32)
        rows = [{"id": str(i), "audio_sha256": "same" if i < 2 else "other", "split_group": str(i), "artist": "artist", "title": "title", "genres": []} for i in range(3)]
        self.assertEqual([row["id"] for row in nearest(vectors, 0, rows)], ["2"])


class ContrastiveTests(unittest.TestCase):
    def test_positive_pairs_outperform_misaligned_pairs(self):
        identity = torch.eye(4)
        self.assertLess(float(contrastive_loss(identity, identity)), float(contrastive_loss(identity, identity.roll(1, 0))))

    def test_encoder_trains_and_checkpoint_roundtrips(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        model = AudioEncoder()
        audio = torch.randn(2, 16000)
        output = model(audio)
        self.assertEqual(tuple(output.shape), (2, 128))
        torch.testing.assert_close(output.norm(dim=-1), torch.ones(2))
        loss = contrastive_loss(model(audio, project=True), model(audio * 0.8, project=True))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        second = AudioEncoder()
        second.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(audio), second(audio))


if __name__ == "__main__":
    unittest.main()
