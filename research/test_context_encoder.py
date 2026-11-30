import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from context_encoder import ContextEncoder, EmbeddingTransform, teacher_loss


class ContextTests(unittest.TestCase):
    def test_student_gradients_and_teacher_detachment(self):
        torch.set_num_threads(2)
        model = ContextEncoder()
        waveform = torch.randn(3, 16000)
        embedding = model(waveform)
        self.assertEqual(embedding.shape, (3, 128))
        torch.testing.assert_close(embedding.norm(dim=-1), torch.ones(3))
        target = torch.randn(3, 512, requires_grad=True)
        loss = teacher_loss(model(waveform, teach=True), model(waveform * .8, teach=True), target)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertIsNotNone(model.teacher_head.weight.grad)

    def test_embedding_transform_roundtrip_and_train_only_mean(self):
        training = np.random.default_rng(1).normal(size=(80, 100)).astype(np.float32)
        heldout = training[:4] + 100
        for kind in ("centered", "pca64"):
            model = EmbeddingTransform(kind).fit(training)
            np.testing.assert_allclose(model.mean, training.mean(axis=0), atol=1e-6)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "transform.npz"
                model.save(path)
                np.testing.assert_allclose(EmbeddingTransform.load(path).transform(heldout), model.transform(heldout))


if __name__ == "__main__": unittest.main()
