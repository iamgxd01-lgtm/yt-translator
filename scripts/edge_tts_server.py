#!/usr/bin/env python3
"""Edge TTS HTTP API Server

Lightweight HTTP server that wraps Microsoft Edge TTS.
Deploy on a server with direct access to speech.platform.bing.com.

Endpoints:
    POST /tts  — Synthesize text to audio
        Body: {"text": "...", "voice": "zh-CN-YunxiNeural", "rate": "+0%"}
        Returns: audio/mpeg binary

    GET /voices — List available voices (optional filter by language)
        Query: ?language=zh

    GET /health — Health check

Usage:
    pip install edge-tts
    python edge_tts_server.py [--port 8920] [--host 0.0.0.0]
"""

import argparse
import asyncio
import json
import io
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

import edge_tts

DEFAULT_PORT = 8920
DEFAULT_VOICE = "zh-CN-YunxiNeural"

# Cache voices list
_voices_cache = None


async def _get_voices():
    global _voices_cache
    if _voices_cache is None:
        _voices_cache = await edge_tts.list_voices()
    return _voices_cache


async def _synthesize(text: str, voice: str, rate: str = "+0%", pitch: str = "+0Hz") -> bytes:
    """Synthesize text to MP3 audio bytes."""
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    audio_chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
    return b"".join(audio_chunks)


class TTSHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._json_response({"status": "ok"})
        elif self.path.startswith("/voices"):
            self._handle_voices()
        else:
            self._json_response({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/tts":
            self._handle_tts()
        else:
            self._json_response({"error": "not found"}, 404)

    def _handle_tts(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}

            text = body.get("text", "")
            voice = body.get("voice", DEFAULT_VOICE)
            rate = body.get("rate", "+0%")
            pitch = body.get("pitch", "+0Hz")

            if not text:
                self._json_response({"error": "text is required"}, 400)
                return

            loop = asyncio.new_event_loop()
            audio = loop.run_until_complete(_synthesize(text, voice, rate, pitch))
            loop.close()

            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)

        except Exception as e:
            self._json_response({"error": str(e)}, 500)

    def _handle_voices(self):
        try:
            loop = asyncio.new_event_loop()
            voices = loop.run_until_complete(_get_voices())
            loop.close()

            # Optional language filter
            query = self.path.split("?", 1)
            if len(query) > 1:
                params = dict(p.split("=", 1) for p in query[1].split("&") if "=" in p)
                lang = params.get("language", "")
                if lang:
                    voices = [v for v in voices if lang.lower() in v["Locale"].lower()]

            self._json_response(voices)
        except Exception as e:
            self._json_response({"error": str(e)}, 500)

    def _json_response(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        print(f"  [EdgeTTS] {args[0]}")


def main():
    parser = argparse.ArgumentParser(description="Edge TTS HTTP API Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    server = HTTPServer((args.host, args.port), TTSHandler)
    print(f"Edge TTS API server running on http://{args.host}:{args.port}")
    print(f"  POST /tts   — Synthesize text")
    print(f"  GET /voices — List voices")
    print(f"  GET /health — Health check")
    server.serve_forever()


if __name__ == "__main__":
    main()
