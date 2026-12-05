#!/usr/bin/env python3
"""Local reverse proxy that forwards Mistral chat calls at a fixed rate.

Pi and the framework both point their Mistral base URL here. The proxy adds
no fields to the request. 429 responses are waited out, up to 10 minutes, and
that wait is counted apart from model time.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://api.mistral.ai"
# Socket timeout for one forwarded call. Above every SDK deadline on this path,
# so the proxy does not abort a call the client is still waiting on:
# framework OpenAI client 180s (backend/llm_providers/mistral_con.py);
# Pi undici headers and body idle 300s (pi-coding-agent http-dispatcher.js);
# Pi OpenAI client total 600s when timeoutMs is unset (openai/client.js DEFAULT_TIMEOUT).
FORWARD_TIMEOUT = 660
_MODEL = re.compile(r'"model"\s*:\s*"([^"]+)"')
_IMAGE_TYPES = {"image", "image_url", "input_image"}


def _image_block(node) -> bool:
    """True for an image content block. A text note that mentions image/png is not one."""
    if isinstance(node, dict):
        if str(node.get("type") or "") in _IMAGE_TYPES:
            return True
        mime = str(node.get("mimeType") or node.get("mime_type") or "")
        if mime.startswith("image/"):
            return True
        url = node.get("url") or ""
        if isinstance(url, str) and url.startswith("data:image/"):
            return True
        return any(_image_block(value) for value in node.values())
    if isinstance(node, list):
        return any(_image_block(value) for value in node)
    if isinstance(node, str) and node.startswith("data:image/"):
        return True
    return False


class Pacer:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps
        self._next = 0.0
        self.waited = 0.0
        self.requests = 0
        self.strikes = 0
        self.request_models: list[str] = []
        self.response_models: list[str] = []
        self.image_blocks = 0
        self._lock = threading.Lock()

    def acquire(self) -> float:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
            self.requests += 1
        if delay:
            time.sleep(delay)
            with self._lock:
                self.waited += delay
        return delay

    def note_request(self, body: bytes) -> None:
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeError, AttributeError):
            payload = None
        model = payload.get("model") if isinstance(payload, dict) else None
        with self._lock:
            if model:
                self.request_models.append(str(model))
            if _image_block(payload):
                self.image_blocks += 1

    def note_response(self, body: bytes) -> None:
        found = _MODEL.findall(body.decode("utf-8", errors="replace"))
        if not found:
            return
        with self._lock:
            self.response_models.append(found[-1])

    def backoff(self, strike: int) -> float:
        delay = min(600.0, float(2 ** max(0, strike)))
        time.sleep(delay)
        with self._lock:
            self.waited += delay
        return delay


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        pacer: Pacer = self.server.pacer  # type: ignore[attr-defined]
        pacer.acquire()
        pacer.note_request(body)
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in ("host", "content-length", "accept-encoding")
        }
        request = urllib.request.Request(
            UPSTREAM + self.path, data=body, headers=headers, method="POST"
        )
        try:
            upstream = urllib.request.urlopen(request, timeout=FORWARD_TIMEOUT)
            status = upstream.status
            payload = upstream.read()
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            status = exc.code
            if status == 429:
                pacer.backoff(pacer.strikes)
                pacer.strikes += 1
        pacer.note_response(payload)
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


def serve(rps: float) -> tuple[ThreadingHTTPServer, Pacer]:
    pacer = Pacer(rps)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.pacer = pacer  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, pacer


def self_check() -> None:
    pacer = Pacer(1.5)
    pacer.acquire()
    t0 = time.monotonic()
    pacer.acquire()
    elapsed = time.monotonic() - t0
    if elapsed < 0.6:
        raise SystemExit(f"pace gap {elapsed}")
    image = {"messages": [{"content": [{"type": "image", "data": "abc", "mimeType": "image/png"}]}]}
    note = {"messages": [{"content": [{"type": "text", "text": "Image reading is disabled. Read image file [image/png]"}]}]}
    if not _image_block(image) or _image_block(note):
        raise SystemExit("image block check failed")
