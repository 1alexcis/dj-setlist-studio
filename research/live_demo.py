"""Local browser demo for actual audio retrieval. Bind only to this computer."""

import argparse
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import urlopen
import uuid
import webbrowser

from audio_ml import read_audio
from demo_engine import DemoEngine, ROOT


WEB = ROOT / "research/demo_web"
MAX_UPLOAD = 25 * 1024 * 1024


def byte_range(header, size):
    if not header:
        return 0, size - 1, False
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError("Invalid byte range")
    first, last = match.groups()
    if not first:
        count = int(last)
        if count < 1: raise ValueError("Invalid suffix range")
        return max(0, size - count), size - 1, True
    start, end = int(first), min(int(last) if last else size - 1, size - 1)
    if start >= size or start > end:
        raise ValueError("Unsatisfiable byte range")
    return start, end, True


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "DJSetlistStudio/1.0"

    def send_headers(self, code, content_type, length, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store" if content_type.startswith("application/json") else "private, max-age=300")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        for key, value in (extra or {}).items(): self.send_header(key, value)
        self.end_headers()

    def json(self, value, code=200):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_headers(code, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def local_request(self):
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in allowed:
            raise ValueError("Open this demo from its local browser address")
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc not in allowed:
            raise ValueError("This demo accepts requests from its own page")

    def file(self, path, audio=False):
        if not path.is_file():
            self.json({"error": "File not found"}, 404)
            return
        size = path.stat().st_size
        try:
            start, end, partial = byte_range(self.headers.get("Range") if audio else None, size)
        except ValueError:
            self.send_headers(416, "text/plain", 0, {"Content-Range": f"bytes */{size}"})
            return
        headers = {"Accept-Ranges": "bytes"} if audio else {}
        if partial: headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        content_type = "audio/wav" if audio else mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_headers(206 if partial else 200, content_type, end - start + 1, headers)
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    data = stream.read(min(64 * 1024, remaining))
                    if not data: break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browsers cancel an earlier range when seeking or switching songs.

    def do_GET(self):
        try:
            self.local_request()
            url = urlparse(self.path)
            args = parse_qs(url.query)
            engine = self.server.engine
            if url.path == "/api/status": self.json(engine.status())
            elif url.path == "/api/library":
                self.json(engine.search(args.get("q", [""])[0], args.get("genre", [""])[0]))
            elif url.path.startswith("/api/audio/"):
                track_id = url.path.rsplit("/", 1)[1]
                if track_id not in engine.lookup: self.json({"error": "Song not found"}, 404)
                else: self.file(Path(engine.lookup[track_id]["resolved_audio_path"]), audio=True)
            elif url.path.startswith("/api/uploads/"):
                token = url.path.rsplit("/", 1)[1]
                if not re.fullmatch(r"[a-f0-9]{32}\.wav", token): self.json({"error": "Clip not found"}, 404)
                else: self.file(Path(self.server.upload_directory) / token, audio=True)
            elif url.path in ("/", "/app.js", "/styles.css"):
                self.file(WEB / ("index.html" if url.path == "/" else url.path[1:]))
            else: self.json({"error": "Page not found"}, 404)
        except ValueError as error:
            self.json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError): pass
        except Exception:
            self.json({"error": "The demo could not complete this request. Check the local terminal."}, 500)
            import traceback
            traceback.print_exc()

    def do_POST(self):
        try:
            self.local_request()
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_UPLOAD:
                raise ValueError("Choose an audio file under 25 MB")
            engine = self.server.engine
            started = time.perf_counter()
            if self.path == "/api/recommend":
                if length > 8192: raise ValueError("Request is too large")
                body = json.loads(self.rfile.read(length))
                result = engine.recommend(model=body.get("model"), track_id=body.get("track_id"),
                                          exclude_artist=bool(body.get("exclude_artist", True)), k=body.get("k", 6))
            elif urlparse(self.path).path == "/api/upload":
                model = parse_qs(urlparse(self.path).query).get("model", [engine.default_model])[0]
                if model not in engine.models: raise ValueError("Choose an available model")
                filename = Path(unquote(self.headers.get("X-File-Name", "audio.wav"))).name
                extension = Path(filename).suffix.lower()
                if extension not in (".wav", ".flac", ".mp3", ".m4a", ".ogg"):
                    raise ValueError("Use WAV, FLAC, MP3, M4A, or OGG audio")
                token = uuid.uuid4().hex
                original = Path(self.server.upload_directory) / (token + extension + ".input")
                converted = Path(self.server.upload_directory) / (token + ".wav")
                payload = self.rfile.read(length)
                audio_hash = hashlib.sha256(payload).hexdigest()
                original.write_bytes(payload)
                try:
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe,crypto", "-i", str(original),
                                    "-t", "30", "-vn", "-ac", "1", "-ar", "24000", "-f", "wav", str(converted)],
                                   check=True, capture_output=True, timeout=30)
                    samples = read_audio(converted)
                    result = engine.recommend(model=model, samples=samples, audio_hash=audio_hash, k=6, source_path=converted)
                    import numpy as np
                    peaks = np.array([np.max(np.abs(x)) for x in np.array_split(samples, 112)])
                    result["query"] = {"id": None, "artist": "Your audio", "title": filename, "year": None, "genres": [],
                                       "duration": len(samples) / 16000, "audio_url": f"/api/uploads/{token}.wav",
                                       "peaks": (peaks / max(float(peaks.max()), 1e-8)).tolist()}
                except (subprocess.SubprocessError, RuntimeError):
                    converted.unlink(missing_ok=True)
                    raise ValueError("This file could not be read as audio. Try a WAV or FLAC file.")
                finally:
                    original.unlink(missing_ok=True)
            else:
                self.json({"error": "Endpoint not found"}, 404)
                return
            result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            self.json(result)
        except (ValueError, json.JSONDecodeError) as error:
            self.json({"error": str(error)}, 400)
        except Exception:
            import traceback
            traceback.print_exc()
            self.json({"error": "The model could not finish. Try another model or a different clip."}, 500)

    def log_message(self, fmt, *args):
        print(f"Demo: {fmt % args}", flush=True)


def run(port=8879, open_browser=False):
    if not shutil.which("ffmpeg"): raise RuntimeError("Install ffmpeg to use the live demo's audio uploads")
    engine = DemoEngine()
    with tempfile.TemporaryDirectory(prefix="dj-audio-demo-") as upload_directory:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
        except OSError as error:
            if error.errno == errno.EADDRINUSE and open_browser:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/api/status", timeout=3) as response:
                        existing = json.loads(response.read())
                    if existing.get("songs") and existing.get("models"):
                        webbrowser.open(f"http://127.0.0.1:{port}")
                        print("The Sound Lab demo is already running; opened it in your browser.")
                        return
                except Exception: pass
            raise RuntimeError(f"Port {port} is already in use. Try --port {port + 1}.") from error
        server.engine, server.upload_directory = engine, upload_directory
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"DJ Setlist Studio live audio demo: {url}\n{len(engine.rows)} actual excerpts. No training or internet is needed.\nKeep this terminal open. Press Ctrl+C to stop.", flush=True)
        if open_browser: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
        finally: server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8879)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    run(args.port, args.open)
