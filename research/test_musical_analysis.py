import unittest
import numpy as np
from musical_analysis import PROFILES, beat_window, tonal_estimate


class MusicalAnalysisTests(unittest.TestCase):
    def test_key_profile_rotates_and_flat_input_abstains(self):
        self.assertEqual(tonal_estimate(PROFILES["major"])["key"], "C major")
        self.assertEqual(tonal_estimate(np.roll(PROFILES["minor"], 9))["key"], "A minor")
        self.assertIsNone(tonal_estimate(np.ones(12))["key"])

    def test_eight_bar_window_needs_33_boundaries_not_32(self):
        self.assertIsNone(beat_window(np.arange(32) * .5, 30))
        window = beat_window(np.arange(33) * .5, 30)
        self.assertEqual(window["end_seconds"] - window["start_seconds"], 16.)
        self.assertEqual(window["beats"], 32)
        self.assertFalse(window["downbeat_verified"])
        self.assertIsNone(beat_window(np.arange(33) * .5, 15))


if __name__ == "__main__":
    unittest.main()
