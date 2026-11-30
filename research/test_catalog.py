import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from catalog import export_segment


class SegmentExportTests(unittest.TestCase):
    def test_export_preserves_selected_pcm_and_does_not_overwrite(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            samples = (np.sin(np.arange(6000) * .1) * 20000).astype(np.int16)
            sf.write(source, samples, 1000, subtype="PCM_16")
            result = {"song": {"id": "track", "resolved_audio_path": str(source), "audio_sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                      "excerpt_analysis": {"eight_bar_window": {"start_seconds": 1., "end_seconds": 5., "downbeat_verified": False}}}
            with patch("catalog.inspect", return_value=result):
                exported = export_segment("track", output_dir=root / "segments")
                audio, rate = sf.read(exported["file"], dtype="int16")
                np.testing.assert_array_equal(audio, samples[1000:5000])
                self.assertEqual(rate, 1000)
                self.assertEqual(exported["duration_seconds"], 4.)
                provenance = json.loads(Path(exported["file"]).with_suffix(".json").read_text())
                self.assertFalse(provenance["source_window"]["downbeat_verified"])
                with self.assertRaises(FileExistsError):
                    export_segment("track", output_dir=root / "segments")

    def test_insufficient_beats_do_not_generate_fake_segment(self):
        with patch("catalog.inspect", return_value={"song": {}, "excerpt_analysis": {"sixteen_bar_window": None}}):
            with self.assertRaisesRegex(ValueError, "Not enough tracked beats"):
                export_segment("track", bars=16)


if __name__ == "__main__":
    unittest.main()
