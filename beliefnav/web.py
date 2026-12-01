import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from . import settings
from .agent import Agent
from .catalog import Catalog
from .session import Session


def handler(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, status=200, kind="application/json; charset=utf-8"):
            raw = (
                data
                if isinstance(data, bytes)
                else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == "/api/episodes":
                    q = parse_qs(url.query).get("q", [""])[0]
                    return self.send(
                        dict(total=len(session.catalog.episodes), episodes=session.catalog.list(q))
                    )
                if url.path == "/api/state":
                    return self.send(session.snapshot())
                if url.path == "/api/export":
                    return self.send(session.snapshot()["run"])
                if url.path.startswith("/cache/"):
                    base = session.cache
                    file = (base / unquote(url.path[len("/cache/") :])).resolve()
                else:
                    base = settings.ROOT / "web/static"
                    file = (
                        base / ("index.html" if url.path == "/" else unquote(url.path.lstrip("/")))
                    ).resolve()
                if (
                    base.resolve() not in file.parents
                    or not file.is_file()
                    or file.suffix not in (".html", ".css", ".js", ".json", ".png", ".jpg")
                ):
                    return self.send(dict(error="Not found"), 404)
                return self.send(
                    file.read_bytes(),
                    kind=mimetypes.guess_type(str(file))[0] or "application/octet-stream",
                )
            except (KeyError, ValueError, FileNotFoundError) as exc:
                return self.send(dict(error=str(exc)), 400)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= 8192:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object")
                routes = {
                    "/api/run": ({"episode_id"}, lambda: session.create(data["episode_id"])),
                    "/api/step": (set(), lambda: session.start()),
                    "/api/play": (set(), lambda: session.start(continuous=True)),
                    "/api/preview": (set(), lambda: session.start(preview=True)),
                    "/api/pause": (set(), session.pause),
                    "/api/rewind": ({"step"}, lambda: session.rewind(data["step"])),
                }
                if self.path not in routes:
                    return self.send(dict(error="Unknown operation"), 404)
                (fields, action) = routes[self.path]
                if set(data) != fields:
                    raise ValueError("Unexpected request fields")
                action()
                self.send(session.snapshot())
            except (KeyError, ValueError, RuntimeError) as exc:
                self.send(dict(error=str(exc)), 400)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--runs", type=Path, default=settings.ROOT / "runs")
    args = parser.parse_args()
    session = Session(Catalog(args.data), args.runs, Agent())
    server = ThreadingHTTPServer((args.host, args.port), handler(session))
    print(f"BeliefNav: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.close()


if __name__ == "__main__":
    main()
