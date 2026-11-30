import unittest
import numpy as np
from pretrained_audio import resample_views


class PretrainedFrontendTests(unittest.TestCase):
    def test_views_have_reference_rate_and_unchanged_content_positions(self):
        # Three constant regions make crop positions and 2x resampling observable.
        waveform = np.repeat(np.arange(6, dtype=np.float32), 5 * 16000)
        views = resample_views(waveform)
        self.assertEqual(views.shape, (3, 5 * 32000))
        self.assertAlmostEqual(float(views[0, 1000:-1000].mean()), 0, places=3)
        self.assertAlmostEqual(float(views[1, 1000:-1000].mean()), 2.5, places=2)
        self.assertAlmostEqual(float(views[2, 1000:-1000].mean()), 5, places=2)
        self.assertTrue(np.isfinite(views).all())

    def test_short_input_is_rejected_instead_of_silently_padded(self):
        with self.assertRaises(ValueError):
            resample_views(np.zeros(16000, dtype=np.float32))


if __name__ == "__main__": unittest.main()
