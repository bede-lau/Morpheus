"""Run the production API handlers in a Vercel Function with isolated scratch files."""
from email.message import Message
import gzip
import io
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import traceback
import zlib
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("MORPHEUS_COLLIDER_PATH", str(ROOT / "output/kitchen/collider.glb"))
os.environ.setdefault("MORPHEUS_MESH_CACHE", "/tmp/morpheus-mesh-grid.npz")

from pipeline.hosted import HostedHandler
from pipeline import railway_proxy, worker_routes
from pipeline.visitor_blob import SnapshotConflict, VisitorBlob, read_files, restore_files

LOG = logging.getLogger("morpheus.api")


class FunctionRequest(HostedHandler):
    # This adapter always discards its visitor directory after the response,
    # even when a deployment does not expose a platform environment variable.
    supports_background_work = False

    def __init__(self, environ, path, visitor_directory):
        self.path = path
        self.command = environ["REQUEST_METHOD"]
        self.worker_query = worker_routes.parameters(environ.get("QUERY_STRING", ""))
        self.visitor_directory = Path(visitor_directory)
        self.headers = Message()
        for key, value in environ.items():
            if key.startswith("HTTP_"):
                self.headers[key[5:].replace("_", "-")] = value
        for key in ("CONTENT_TYPE", "CONTENT_LENGTH"):
            if environ.get(key):
                self.headers[key.replace("_", "-")] = environ[key]
        self.rfile, self.wfile = environ["wsgi.input"], io.BytesIO()
        self.status, self.response_headers = "500 Internal Server Error", []
        self.digest, self.saved, self.etag = None, {}, None
        self.changes = {}

    def unpack_body(self):
        if self.headers.get("X-Morpheus-Body-Encoding") != "gzip":
            return
        # WSGI input may be a persistent socket. Do not wait for connection
        # close when gzip looks ahead for another member.
        size = int(self.headers.get("Content-Length", "-1"))
        if not 0 < size <= 12_000_000:
            raise ValueError("Invalid compressed request size")
        wire = self.rfile.read(size)
        if len(wire) != size:
            raise ValueError("Truncated compressed request")
        with gzip.GzipFile(fileobj=io.BytesIO(wire)) as body:
            document = body.read(12_000_001)
        if len(document) > 12_000_000:
            raise ValueError("Request exceeds 12 MB after decompression")
        self.rfile = io.BytesIO(document)
        del self.headers["Content-Length"]
        self.headers["Content-Length"] = str(len(document))

    def load_snapshot(self, digest):
        self.digest = digest
        self.saved, self.etag = VisitorBlob().load(digest)

    def visitor_path(self, digest):
        self.load_snapshot(digest)
        restore_files(self.visitor_directory, self.saved)
        return self.visitor_directory

    def send_response(self, code, message=None):
        self.status = f"{code} {message or self.responses[code][0]}"

    def send_header(self, name, value):
        self.response_headers.append((name, value))

    def end_headers(self):
        pass

    def log_error(self, message, *args):
        LOG.error(message, *args)


def failure(start_response, status, message):
    start_response(status, [("Content-Type", "application/json"), ("Cache-Control", "no-store")])
    return [json.dumps({"error": message}).encode()]


def app(environ, start_response):
    routes = parse_qs(environ.get("QUERY_STRING", "")).get("__morpheus_route", [])
    path = f"/api/{routes[0]}" if len(routes) == 1 else environ.get("PATH_INFO", "")
    if not re.fullmatch(r"/api/[a-zA-Z0-9_./-]+", path) or ".." in path:
        return failure(start_response, "404 Not Found", "Unknown API route")
    method = environ["REQUEST_METHOD"]
    if method not in {"GET", "POST", "OPTIONS", "HEAD"}:
        return failure(start_response, "405 Method Not Allowed", "Unsupported method")
    try:
        with TemporaryDirectory(prefix="morpheus-visitor-") as directory:
            req = FunctionRequest(environ, path, directory)
            host = os.environ.get("MORPHEUS_RAILWAY_HOST")
            # Older clients still use the read-only serverless preview path.
            experiment = path == "/api/experiments" or path.startswith("/api/experiments/")
            worker = req.headers.get("X-Morpheus-Worker") == "1"
            if not host and method != "OPTIONS" and worker_routes.worker_path(path) and (worker or not experiment):
                if path == worker_routes.STATUS and method in {"GET", "HEAD"}:
                    req._json(200, {"experiments": False, "discovery": False})
                    start_response(req.status, req.response_headers)
                    return [b"" if method == "HEAD" else req.wfile.getvalue()]
                return failure(start_response, "503 Service Unavailable", "Hosted workers are unavailable.")
            remote = host and (not experiment or worker) and path not in railway_proxy.LOCAL_ROUTES and method != "OPTIONS"
            if method == "POST":
                try:
                    req.unpack_body()
                except (ValueError, OSError, EOFError, zlib.error):
                    return failure(start_response, "400 Bad Request", "Invalid compressed request")
            if remote:
                download = railway_proxy.forward(req, host)
                if download is not None:
                    try:
                        start_response(req.status, req.response_headers)
                    except BaseException:
                        download.close()
                        raise
                    # WSGI owns the response file, including on client disconnect.
                    return download
            elif method in {"GET", "HEAD"}:
                req.do_GET()
            elif method == "OPTIONS":
                req.do_OPTIONS()
            else:
                req.do_POST()
            if method == "POST" and req.digest and req.status.startswith("2"):
                current = {**req.saved, **req.changes} if remote else read_files(req.visitor_directory)
                if current != req.saved:
                    VisitorBlob().save(req.digest, current, req.etag)
            body = req.wfile.getvalue() if method != "HEAD" else b""
            if len(body) > 4_000_000:
                # Vercel allows streaming responses above its buffered response limit.
                headers = [(key, value) for key, value in req.response_headers if key.lower() != "content-length"]
                start_response(req.status, headers)
                return (body[offset:offset + 256_000] for offset in range(0, len(body), 256_000))
            start_response(req.status, req.response_headers)
            return [body]
    except SnapshotConflict:
        return failure(start_response, "409 Conflict", "The session changed in another request. Refresh and retry.")
    except Exception:
        traceback.print_exc()
        return failure(start_response, "503 Service Unavailable", "Morpheus couldn't complete this request. Please retry.")
