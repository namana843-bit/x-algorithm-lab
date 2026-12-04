"""Tiny local HTTP API (standard library only). Runs on your machine, never posts anywhere.

  python -m backend.server        # http://127.0.0.1:8000
  curl -s localhost:8000/predict -d '{"text": "Why do posts flop?", "media": true}'
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from .predict import predict


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"ok": True, "endpoints": ["POST /predict"]}) if self.path == "/" else self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            d = json.loads(self.rfile.read(n) or b"{}")
            self._send(200, predict(str(d["text"]), bool(d.get("media")), bool(d.get("link"))))
        except (KeyError, ValueError):
            self._send(400, {"error": "send JSON with a text field"})

    def log_message(self, *a):
        pass


def main(port=8000):
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
