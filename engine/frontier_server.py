"""Local Pareto frontier page: http://localhost:8090 (stdlib only, polls candidates.json).

GET /                 the page
GET /api/projects     hackathon projects (those with a kit)
GET /api/candidates?project=<p>   task spec, candidates, frontier ids, submit commands
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from engine import hackathon as hk

PAGE = (Path(__file__).parent / "frontier.html")


def _payload(project: str, team: str) -> dict:
    kit = hk.kit_for(project)
    spec = hk.task_spec(kit)
    dirs = hk.directions(spec)
    rows = hk.load_candidates(project)
    front = hk.pareto_ids(rows, dirs)
    for r in rows:
        r["frontier"] = r["id"] in front
        try:
            r["submit"] = hk.submit_command(project, r["id"], team) if r.get("valid") else ""
        except FileNotFoundError:
            r["submit"] = ""
    return {"project": project, "task": {"id": spec.get("taskId"), "name": spec.get("name"),
            "metrics": spec.get("metrics", {}), "directions": dirs}, "candidates": rows}


class _Handler(BaseHTTPRequestHandler):
    team = ""

    def log_message(self, *_args):  # keep the agent terminal clean
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        try:
            if url.path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/projects":
                names = sorted(p.name for p in hk.KITS_ROOT.iterdir() if (p / "task.json").exists()) \
                    if hk.KITS_ROOT.exists() else []
                return self._send(200, json.dumps(names).encode(), "application/json")
            if url.path == "/api/candidates":
                project = parse_qs(url.query).get("project", [""])[0]
                body = json.dumps(_payload(project, self.team)).encode()
                return self._send(200, body, "application/json")
            self._send(404, b"not found", "text/plain")
        except Exception as exc:  # the page shows the message
            self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")


def serve(port: int = 8090, team: str = "", background: bool = False) -> ThreadingHTTPServer:
    _Handler.team = team
    server = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
    if background:
        threading.Thread(target=server.serve_forever, daemon=True, name="frontier").start()
    else:
        print(f"Pareto frontier: http://localhost:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return server
