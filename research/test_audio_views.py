from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from prepare_music4all import audit_audio, make_view


class AudioViewTests(unittest.TestCase):
    def test_resampling_crop_is_reproducible_and_preserves_pitch(self):
        rate = 24000
        samples = (0.6 * np.sin(2 * np.pi * 440 * np.arange(rate * 3) / rate)).astype(np.float32)
        a, transform = make_view(samples, rate, seed=42, seconds=1)
        b, _ = make_view(samples, rate, seed=42, seconds=1)
        c, _ = make_view(samples, rate, seed=43, seconds=1)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.shape, (22050,))
        frequency = np.fft.rfftfreq(len(a), 1 / 22050)[np.argmax(np.abs(np.fft.rfft(a)))]
        self.assertLess(abs(frequency - 440), 2)
        self.assertLess(np.max(np.abs(a)), 1)
        self.assertGreaterEqual(transform["start_seconds"], 0)
        self.assertLessEqual(transform["start_seconds"], 2)
        self.assertEqual(transform["pitch_shift_semitones"], 0)

    def test_short_audio_is_flagged_as_padded_and_silence_rejected(self):
        samples = np.full(12000, 0.1, dtype=np.float32)
        output, transform = make_view(samples, 24000, seed=1, seconds=1)
        self.assertEqual(output.shape, (22050,))
        self.assertAlmostEqual(transform["padding_seconds"], 0.5)
        with self.assertRaisesRegex(ValueError, "Silent"):
            make_view(np.zeros(24000), 24000, seed=1)
        with self.assertRaisesRegex(ValueError, "finite"):
            make_view(np.array([np.nan]), 24000, seed=1)

    def test_audio_audit_detects_silence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "silent.wav"
            sf.write(path, np.zeros(24000), 24000)
            result = audit_audio(path)
            self.assertTrue(result["silent"])
            self.assertEqual(result["duration_seconds"], 1)

    def test_full_scale_material_retains_headroom_after_resampling(self):
        rate = 24000
        samples = np.sign(np.sin(2 * np.pi * 1000 * np.arange(rate * 2) / rate)).astype(np.float32)
        output, transform = make_view(samples, rate, seed=8, seconds=1)
        self.assertLess(float(np.max(np.abs(output))), 1)
        self.assertLessEqual(transform["gain_db"], transform["requested_gain_db"])


if __name__ == "__main__":
    unittest.main()
