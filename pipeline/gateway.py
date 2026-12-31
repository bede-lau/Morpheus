"""Stateless Railway execution for the Vercel gateway.

The private endpoint accepts only visitor routes. Vercel owns the bearer,
the Blob credentials and the conditional write. Railway gets a request-local
view of just the files needed for this operation.
"""
import gzip
import hmac
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zlib

from . import hosted_arm, worker_routes
from .visitor_blob import MAX_SNAPSHOT, restore_files

ENDPOINT = "/_morpheus/visitor-v1"
MAX_CONTEXT = MAX_SNAPSHOT + 13_000_000
BINARY_ROUTES = {"/api/validate", "/api/export", "/api/objects/export"}
WRITE_ROUTES = {"/api/tasks/plan", "/api/objects/scene"}


def visitor_route(path, method):
    if method == "POST":
        return path in WRITE_ROUTES
    return method == "GET" and (path in ("/api/objects/scene", "/api/tasks", "/api/environments")
                                or path.startswith(("/api/tasks/", "/api/environments/")))


def request_files(saved, path):
    if path in WRITE_ROUTES or path in worker_routes.SCENE_ROUTES:
        names = ["scene.json"]
    elif path == "/api/tasks":
        names = [key for key in saved if key.startswith("rollouts/")]
    elif path.startswith("/api/tasks/"):
        names = ["rollouts/" + path.removeprefix("/api/tasks/") + ".json"]
    elif path == "/api/environments/kitchen":
        names = [key for key in saved if key.startswith("replays/")]
    elif path.startswith("/api/environments/kitchen/replays/"):
        names = ["replays/" + path.rsplit("/", 1)[1] + ".json"]
    else:
        names = []
    return {key: saved[key] for key in names if key in saved}


def dispatch(handler):
    secret = os.environ.get("MORPHEUS_GATEWAY_KEY", "")
    provided = handler.headers.get("Authorization", "")
    if not secret or not hmac.compare_digest(provided.encode(), ("Bearer " + secret).encode()):
        return handler._json(403, {"error": "Gateway authorization required"})
    try:
        size = int(handler.headers.get("Content-Length", "-1"))
        if not 0 < size <= MAX_CONTEXT:
            raise ValueError
        with gzip.GzipFile(fileobj=io.BytesIO(handler.rfile.read(size))) as stream:
            raw = stream.read(MAX_CONTEXT + 1)
        if len(raw) > MAX_CONTEXT:
            raise ValueError
        context = json.loads(raw)
        path, method = context["path"], context["method"]
        if (not re.fullmatch(r"/api/[a-zA-Z0-9_./-]+", path) or ".." in path
                or not (worker_routes.worker_path(path) or hosted_arm.ROUTE.fullmatch(path) or visitor_route(path, method) or (method == "POST" and path in BINARY_ROUTES))):
            raise ValueError
        body = json.dumps(context.get("body"), separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode()
        if worker_routes.worker_path(path):
            if len(body) > worker_routes.MAX_BODY:
                return handler._json(413, {"error": "Worker request too large"})
            return worker_routes.dispatch(handler, path, method, context["owner"], context.get("body"),
                                          context.get("query", {}), context.get("files", {}))
        if hosted_arm.ROUTE.fullmatch(path):
            owner = context["owner"]
            if not re.fullmatch("[a-f0-9]{64}", owner) or len(body) > hosted_arm.MAX_BODY:
                raise ValueError
            # end_headers attaches the deployed revision only to /api/ routes.
            handler.path = path
            return handler._json(*hosted_arm.jobs.request(owner, path, method, context.get("body")))
    except (KeyError, TypeError, OSError, EOFError, ValueError, RecursionError, zlib.error):
        return handler._json(400, {"error": "Invalid gateway request"})

    with TemporaryDirectory(prefix="morpheus-request-") as directory:
        handler.request_directory = Path(directory)
        restore_files(handler.request_directory, context["files"])
        handler.path = path
        handler.command = method
        handler.plan_steps = context.get("steps")
        handler.rfile = io.BytesIO(body)
        handler.headers.replace_header("Content-Length", str(len(body)))
        del handler.headers["Content-Type"]
        handler.headers["Content-Type"] = "application/json"
        if method == "GET":
            handler.do_GET()
        else:
            handler.do_POST()
