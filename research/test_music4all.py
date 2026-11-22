import json
from pathlib import Path
import tempfile
import unittest

from music4all import assign_splits, key_name, recording_title, select_pilot
from collect_music4all import download, validate_audio


class Music4AllTests(unittest.TestCase):
    def test_key_unknowns_and_valid_modes(self):
        self.assertEqual(key_name("0.0", "1.0"), "C major")
        self.assertEqual(key_name("9", "0"), "A minor")
        for pitch, mode in [("-1", "0"), ("nan", "1"), ("1.5", "1"), ("0", "2"), ("12", "0")]:
            self.assertIsNone(key_name(pitch, mode))

    def test_recording_alias_ignores_punctuation_and_case(self):
        self.assertEqual(recording_title("How Can You Mend A Broken Heart?"), recording_title("How Can You Mend a Broken Heart"))

    def test_sampling_balances_genres_and_limits_artist_and_recording_duplicates(self):
        from music4all import GENRES
        rows, files = [], []
        for family in GENRES:
            for i in range(8):
                track_id = f"{len(rows):016d}"
                rows.append({"id": track_id, "artist": "Common artist" if i < 3 else f"{family} artist {i}", "title": "Repeated song" if i < 3 else f"Song {i}", "historical_popularity": 100 - i, "genre_families": [family]})
                files.append({"path": f"music4all/audios/{track_id}.wav"})
        selected = select_pilot(rows, files, count=32, max_per_artist=2)
        self.assertEqual(len(selected), 32)
        from collections import Counter
        self.assertEqual(set(Counter(r["sampling_genre"] for r in selected).values()), {4})
        self.assertLessEqual(sum(r["artist"] == "Common artist" for r in selected), 1)
        self.assertEqual(selected, select_pilot(rows, files, count=32, max_per_artist=2))

    def test_artist_and_duplicate_audio_never_cross_partitions(self):
        rows = [
            {"id": "1", "artist": " Artist A ", "audio_sha256": "hash1"},
            {"id": "2", "artist": "artist a", "audio_sha256": "hash2"},
            {"id": "3", "artist": "Artist B", "audio_sha256": "hash2"},
            {"id": "4", "artist": "Artist B", "audio_sha256": "hash3"},
        ]
        assigned = assign_splits(rows)
        self.assertEqual(len({r["split_group"] for r in assigned}), 1)
        self.assertEqual(len({r["split"] for r in assigned}), 1)
        self.assertEqual({r["id"]: r["split"] for r in assigned}, {r["id"]: r["split"] for r in assign_splits(list(reversed(rows)))})

    def test_cached_download_requires_matching_integrity(self):
        # A local file URL exercises the same byte-integrity path without network.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source", root / "target"
            source.write_bytes(b"dataset")
            target.write_bytes(b"corrupt")
            import hashlib
            digest = hashlib.sha256(b"dataset").hexdigest()
            download(source.as_uri(), target, digest, 7)
            self.assertEqual(target.read_bytes(), b"dataset")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                download(source.as_uri(), root / "bad", "wrong", 7)
            self.assertFalse((root / "bad").exists())

    def test_audio_validation_rejects_truncated_pcm(self):
        import wave
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "clip.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(22050)
                stream.writeframes(b"\x00\x00" * (22050 * 9))
            self.assertEqual(validate_audio(path)["duration_seconds"], 9)
            content = path.read_bytes()
            path.write_bytes(content[:-1000])
            with self.assertRaises(Exception):
                validate_audio(path)


if __name__ == "__main__":
    unittest.main()
