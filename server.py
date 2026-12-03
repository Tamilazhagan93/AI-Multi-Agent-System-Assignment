"""
Web UI server — Python standard library only.

    python server.py            → open http://localhost:8000

GET /                 → the single-page UI (web/index.html)
GET /api/samples      → the 3 test requests
GET /api/plan?q=...   → Server-Sent Events: one event per agent step, then "done"
"""
from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import config
from agents.travel_agents import plan_trip
from core.events import QueueListener
from samples import SAMPLE_REQUESTS

INDEX = (config.BASE_DIR / "web" / "index.html")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/samples":
            info = {"samples": SAMPLE_REQUESTS, "provider": config.LLM_PROVIDER,
                    "model": config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else "mock"}
            return self._send(200, json.dumps(info).encode(), "application/json")
        if url.path == "/api/plan":
            request = (parse_qs(url.query).get("q") or [""])[0].strip()
            if not request:
                return self._send(400, b"missing q", "text/plain")
            return self._stream(request)
        self._send(404, b"not found", "text/plain")

    def _stream(self, request: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.close_connection = True   # end the HTTP response after the "done" event

        listener = QueueListener()
        worker = threading.Thread(target=plan_trip, args=(request, [listener]), daemon=True)
        worker.start()
        try:
            while True:
                try:
                    event = listener.q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")   # comment line keeps the socket open
                    self.wfile.flush()
                    continue
                payload = json.dumps(event, ensure_ascii=False, default=str)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
                if event["type"] == "done":
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser closed the tab; the worker finishes on its own


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", config.PORT), Handler)
    print(f"Travel Planner running on http://localhost:{config.PORT}  "
          f"(LLM_PROVIDER={config.LLM_PROVIDER})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
