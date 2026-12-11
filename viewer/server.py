#!/usr/bin/env python3
"""Read-only AgentSTAR result dashboard and static file server."""
import argparse
import json
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
VIEWER = ROOT / "viewer"
RUN = ROOT / "runs" / "black_box_kf_20261119-060811"
CAPTURE = ROOT / "examples" / "garden_shears" / "capture"


def status():
    state_path = RUN / "supervisor" / "state.json"
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError):
        state = {}
    iterations = []
    for path in sorted((RUN / "iterations").glob("*")) if (RUN / "iterations").is_dir() else []:
        images = sorted(path.glob("renders/*/side_by_side_*.png"))
        if not images:
            continue
        latest = images[-1]
        iterations.append({
            "name": path.name,
            "image": "/file/" + latest.relative_to(ROOT).as_posix(),
            "label": latest.stem.replace("side_by_side_", ""),
        })
    glb = RUN / "mesh" / "object.glb"
    report_candidates = sorted((RUN / "iterations").glob("*/renders/*/report.json"))
    report = {}
    if report_candidates:
        try:
            report = json.loads(report_candidates[-1].read_text())
        except (OSError, ValueError):
            pass
    return {
        "run": RUN.name,
        "status": state.get("status", "starting"),
        "attempt": state.get("attempt", 0),
        "provider": state.get("codex_provider", "aiflow"),
        "model": "gpt-6-astra (subscription) · black box",
        "gpu": state.get("gpus", "0"),
        "updated_at": state.get("updated_at"),
        "failure": state.get("failure"),
        "iterations": iterations[-12:],
        "glb": "/file/" + glb.relative_to(ROOT).as_posix() if glb.is_file() else None,
        "glb_size": glb.stat().st_size if glb.is_file() else 0,
        "report": report,
        "source": "/file/" + (CAPTURE / "frames" / "000000.jpg").relative_to(ROOT).as_posix(),
    }


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def send_json(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.serve_get(head_only=False)

    def do_HEAD(self):
        self.serve_get(head_only=True)

    def serve_get(self, head_only):
        route = urlparse(self.path).path
        if route == "/api/status":
            self.send_json(status())
            return
        if route.startswith("/file/"):
            requested = (ROOT / unquote(route[6:])).resolve()
            if requested != RUN and RUN not in requested.parents and CAPTURE not in requested.parents:
                self.send_error(403)
                return
            if not requested.is_file():
                self.send_error(404)
                return
            self.path = requested.as_posix()
            self.send_response(200)
            self.send_header("Content-Type", self.guess_type(requested))
            self.send_header("Content-Length", str(requested.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                with requested.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        self.wfile.write(chunk)
            return
        elif route == "/":
            self.path = "/__viewer__/index.html"
        else:
            self.path = "/__viewer__" + route
        super().do_GET()

    def translate_path(self, path):
        path = unquote(urlparse(path).path)
        if path.startswith(ROOT.as_posix() + "/"):
            return path
        relative = path.removeprefix("/__viewer__/").removeprefix("/__viewer__")
        if relative.startswith("/"):
            relative = relative[1:]
        candidate = (VIEWER / relative).resolve()
        if candidate != VIEWER and VIEWER not in candidate.parents:
            return str(VIEWER / "__not_found__")
        return str(candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run", type=Path, default=RUN,
                        help="run directory to monitor and serve")
    args = parser.parse_args()
    RUN = args.run.resolve()
    os.chdir(VIEWER)
    print(f"AgentSTAR viewer: http://0.0.0.0:{args.port}/ (run={RUN})", flush=True)
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()
