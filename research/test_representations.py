import tempfile
from pathlib import Path
import unittest

import numpy as np

from representations import BLOCKS, FeatureRepresentation, fuse, identification_metrics


class RepresentationTests(unittest.TestCase):
    def test_blocks_partition_all_features(self):
        values = np.concatenate(list(BLOCKS.values()))
        self.assertEqual(sorted(values.tolist()), list(range(232)))

    def test_train_only_transform_and_roundtrip(self):
        training = np.random.default_rng(1).normal(size=(80, 232))
        heldout = training[:3] + 1000
        for kind in ("standard", "timbre", "harmony", "rhythm", "balanced", "pca64", "supervised_lda"):
            model = FeatureRepresentation(kind).fit(training, np.arange(80) % 4)
            np.testing.assert_allclose(model.mean, training.mean(axis=0))
            expected = model.transform(heldout)
            self.assertTrue(np.isfinite(expected).all())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "transform.npz"
                model.save(path)
                np.testing.assert_allclose(FeatureRepresentation.load(path).transform(heldout), expected)

    def test_fusion_is_weighted_cosine_sum(self):
        a = np.array([[1., 0.], [0., 1.]])
        b = np.array([[1., 0.], [1., 0.]])
        combined = fuse(a, b, .25)
        self.assertAlmostEqual(float(combined[0] @ combined[1]), .75, places=6)
        with self.assertRaises(ValueError):
            fuse(a, b, 1.5)

    def test_cross_section_identification_has_aligned_targets(self):
        vectors = np.eye(6)
        good = identification_metrics(vectors, vectors, list("abcdef"))
        self.assertEqual(good["recall_at_1"], 1.)
        bad = identification_metrics(vectors, np.roll(vectors, 1, axis=0), list("abcdef"))
        self.assertEqual(bad["recall_at_1"], 0.)
        with self.assertRaises(ValueError):
            identification_metrics(vectors, vectors, ["same"] * 6)


if __name__ == "__main__":
    unittest.main()
