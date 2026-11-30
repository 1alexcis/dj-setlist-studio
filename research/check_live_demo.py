"""Exercise the running demo's real retrieval, playback ranges, upload, and errors."""

import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def check(base):
    def request(path, data=None, headers=None):
        with urlopen(Request(base + path, data=data, headers=headers or {}), timeout=60) as response:
            return response.status, dict(response.headers), response.read()
    _, _, body = request("/api/status")
    status = json.loads(body)
    assert status["songs"] == 905
    _, _, body = request("/api/library?q=Galantis")
    matches = json.loads(body)
    assert matches["total"] == 2
    selected = matches["tracks"][0]
    measurements = {}
    for model in status["models"]:
        started = time.perf_counter()
        _, _, body = request("/api/recommend", json.dumps({"track_id": selected["id"], "model": model["id"], "k": 6}).encode(), {"Content-Type": "application/json"})
        result = json.loads(body)
        assert len(result["matches"]) == 6
        assert selected["id"] not in [m["id"] for m in result["matches"]]
        assert not any(m["artist"] == selected["artist"] for m in result["matches"])
        measurements[model["id"]] = {"seconds": round(time.perf_counter() - started, 4), "matches": 6}
    code, headers, audio = request(selected["audio_url"], headers={"Range": "bytes=0-127"})
    assert code == 206 and len(audio) == 128 and audio[:4] == b"RIFF"
    assert headers.get("Accept-Ranges") == "bytes"
    source = ROOT / "research/data/music4all/audio/32m5suoC94ytD8Ed.wav"
    started = time.perf_counter()
    _, _, body = request("/api/upload?model=" + quote(status["default_model"]), source.read_bytes(),
                         {"Content-Type": "application/octet-stream", "X-File-Name": "presentation-test.wav"})
    uploaded = json.loads(body)
    assert len(uploaded["matches"]) == 6 and uploaded["query"]["id"] is None
    assert "32m5suoC94ytD8Ed" not in [m["id"] for m in uploaded["matches"]]
    upload_seconds = time.perf_counter() - started
    code, _, audio = request(uploaded["query"]["audio_url"], headers={"Range": "bytes=0-127"})
    assert code == 206 and audio[:4] == b"RIFF"
    rejected = []
    for path, data, headers, expected in (("/api/audio/../../etc/passwd", None, {}, 404),
                                          ("/api/recommend", b'{"track_id":"bad","model":"bad"}', {"Content-Type":"application/json"}, 400),
                                          ("/api/upload", b"this is not audio", {"X-File-Name":"invalid.wav"}, 400)):
        try:
            request(path, data, headers)
            raise AssertionError(f"Invalid request accepted: {path}")
        except HTTPError as error:
            assert error.code == expected, (path, error.code)
            rejected.append(path)
    report = {"status": "passed", "songs": status["songs"], "models": measurements,
              "checks": {"library_search": True, "same_song_excluded": True, "artist_filter": True,
                         "audio_byte_ranges": True, "real_file_upload_inference": True,
                         "uploaded_audio_playback": True, "malformed_upload_rejected": True, "unknown_paths_rejected": True},
              "default_upload_model": status["default_model"], "upload_seconds": round(upload_seconds, 3),
              "note": "Local functional verification, not a listener study or model-quality benchmark."}
    (ROOT / "docs/live-demo/verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8879")
    args = parser.parse_args()
    check(args.url.rstrip("/"))
