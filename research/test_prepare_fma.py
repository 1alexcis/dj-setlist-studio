import csv
import json
from pathlib import Path
import tempfile
import unittest

from prepare_fma import prepare, write_manifests


class PrepareFmaTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.audio = self.root / "fma_small"
        self.audio.mkdir()
        self.metadata = self.root / "tracks.csv"

    def fixture(self, rows, present=(2, 3, 4)):
        with self.metadata.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["", "set", "set", "artist", "artist", "track", "track"])
            writer.writerow(["", "subset", "split", "id", "name", "title", "genre_top"])
            writer.writerow(["track_id", "", "", "", "", "", ""])
            writer.writerows(rows)
        for track_id in present:
            padded = f"{track_id:06d}"
            path = self.audio / padded[:3] / f"{padded}.mp3"
            path.parent.mkdir(exist_ok=True)
            # Only presence is validated here, never MP3 decoding.
            path.touch()

    def test_preserves_splits_and_reports_artist_overlap(self):
        self.fixture([
            [4, "small", "test", 10, "Artist", "Fourth", "Rock"],
            [2, "small", "training", 10, "Artist", "Second", "Rock"],
            [3, "small", "validation", 11, "Other", "Third", "Electronic"],
            [5, "medium", "training", 12, "Excluded", "Fifth", "Rock"],
        ])
        result = prepare(self.metadata, self.audio)
        self.assertEqual(result["report"]["counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(result["report"]["artists_in_multiple_splits"], [10])
        self.assertEqual(result["manifests"]["train"][0]["track_id"], 2)
        self.assertEqual(result["manifests"]["test"][0]["evaluation_genre"], "Rock")
        output = self.root / "manifests"
        write_manifests(result, output)
        record = json.loads((output / "train.jsonl").read_text())
        self.assertTrue(Path(record["audio_path"]).is_file())
        self.assertEqual(json.loads((output / "report.json").read_text()), result["report"])

    def test_missing_audio_requires_explicit_pilot(self):
        self.fixture([
            [2, "small", "training", 10, "Artist", "Second", "Rock"],
            [8, "small", "test", 11, "Other", "Missing", "Rock"],
        ], present=(2,))
        with self.assertRaisesRegex(ValueError, "Missing 1 audio"):
            prepare(self.metadata, self.audio)
        report = prepare(self.metadata, self.audio, skip_missing=True)["report"]
        self.assertTrue(report["pilot"])
        self.assertEqual(report["missing_track_ids"], [8])
        self.assertFalse(report["audio_decoding_checked"])

    def test_rejects_duplicate_ids(self):
        row = [2, "small", "training", 10, "Artist", "Second", "Rock"]
        self.fixture([row, row])
        with self.assertRaisesRegex(ValueError, "duplicate track ID"):
            prepare(self.metadata, self.audio)

    def test_rejects_unknown_split(self):
        self.fixture([[2, "small", "validation-ish", 10, "Artist", "Second", "Rock"]])
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            prepare(self.metadata, self.audio)

    def test_rejects_empty_or_wrong_metadata(self):
        self.metadata.write_text("id,title\n2,Example\n")
        with self.assertRaisesRegex(ValueError, "original FMA"):
            prepare(self.metadata, self.audio)
        self.fixture([[2, "medium", "training", 10, "Artist", "Second", "Rock"]])
        with self.assertRaisesRegex(ValueError, "No FMA-small tracks"):
            prepare(self.metadata, self.audio)


if __name__ == "__main__":
    unittest.main()
