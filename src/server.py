
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from monte_carlo import run_simulation
HOST = "127.0.0.1"
PORT = 8765
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}")
    def _send(self, status, body, content_type, extra_headers=None):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)
    def _send_json(self, status, payload):
        self._send(status, json.dumps(payload), "application/json")
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", ""):
            path = "/index.html"
        file_path = (FRONTEND / path.lstrip("/")).resolve()
        if not str(file_path).startswith(str(FRONTEND.resolve())) or not file_path.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        self._send(200, file_path.read_bytes(), CONTENT_TYPES.get(file_path.suffix, "application/octet-stream"))
    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/simulate":
            self._send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > 20_000:
            self._send_json(413, {"error": "Request is too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            result = run_simulation(
                n_sims=payload.get("n_sims", 4000),
                n_loans=payload.get("n_loans", 2500),
                rho=payload.get("rho", 0.12),
                lgd_mean=payload.get("lgd_mean", 0.80),
                seed=payload.get("seed", 42),
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self._send_json(200, result)
def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Portfolio lab running at http://{HOST}:{PORT}")
    server.serve_forever()
if __name__ == "__main__":
    main()