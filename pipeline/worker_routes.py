"""Owner-bound long-running jobs. A missing volume must never mean temporary storage."""
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .visitor_blob import DIGEST

STATUS = "/api/workers/status"
DISCOVER = "/api/training/discovery"
EXPERIMENTS = "/api/experiments"
SCENE_ROUTES = {EXPERIMENTS, EXPERIMENTS + "/defaults", EXPERIMENTS + "/preview"}
QUERY_KEYS = {"room", "digest", "have_replay", "channel", "revision"}
CONTROL = re.compile(r"/api/(?:training/discovery/[a-f0-9]{24}|experiments/[a-f0-9]{32})/(?:resume|pause|cancel)")
MAX_BODY = 5 * 1024 * 1024


def worker_path(path):
    return (path in (STATUS, DISCOVER, EXPERIMENTS)
            or path.startswith((DISCOVER + "/", EXPERIMENTS + "/")))


def parameters(query):
    return {k: v[0] for k, v in parse_qs(query).items() if k in QUERY_KEYS and len(v) == 1}


def storage():
    mount = os.environ.get("MORPHEUS_WORKER_ROOT") or os.environ.get("RAILWAY_VOLUME_MOUNT_PATH")
    if not mount or not Path(mount).is_absolute():
        return None
    root = Path(mount)
    if not root.is_dir() or not os.access(root, os.W_OK | os.X_OK):
        return None
    return root


def dispatch(handler, path, method, owner, body, query, files):
    """Called only with the authenticated visitor digest, never a client-supplied owner."""
    handler.path = path
    handler.command = method
    if not isinstance(owner, str) or not DIGEST.fullmatch(owner):
        return handler._json(401, {"error": "A valid visitor session is required"})
    if (method not in ("GET", "POST") or not worker_path(path)
            or not isinstance(query, dict) or not set(query) <= QUERY_KEYS
            or any(not isinstance(v, str) or len(v) > 256 for v in query.values())
            or not isinstance(files, dict) or not set(files) <= {"scene.json"}
            or (files and path not in SCENE_ROUTES)):
        return handler._json(400, {"error": "Invalid worker request"})
    root = storage()
    if path == STATUS:
        if method != "GET":
            return handler._json(405, {"error": "Expected GET"})
        discovery = False
        if root is not None:
            from . import hosted_discovery
            discovery = hosted_discovery.ready()
        return handler._json(200, {"experiments": root is not None, "discovery": discovery})
    if root is None:
        return handler._json(503, {"error": "Persistent job storage is unavailable."})
    try:
        # Workers check free space under their own lease after reclaiming old jobs.
        if path == EXPERIMENTS or path.startswith(EXPERIMENTS + "/"):
            from . import hosted_experiments
            return hosted_experiments.dispatch(handler, root, owner, path, method, body, files)
        from . import hosted_discovery
        status, result = hosted_discovery.request(root, owner, path, method, body, query)
        return handler._json(status, result)
    except OSError:
        return handler._json(503, {"error": "Worker unavailable. Check the saved job before retrying."})


def direct(handler, path, method):
    """Railway's own UI uses its site's existing visitor token and scene."""
    if not handler._allowed_origin():
        return handler._json(403, {"error": "Expected a same-origin request"})
    token = handler.headers.get("X-Morpheus-Visitor", "")
    if not DIGEST.fullmatch(token):
        return handler._json(401, {"error": "A valid visitor session is required"})
    owner = hashlib.sha256(token.encode()).hexdigest()
    query = parameters(urlsplit(handler.path).query)
    body = None
    files = {}
    try:
        if method == "POST":
            size = int(handler.headers.get("Content-Length", "0"))
            if not 0 <= size <= MAX_BODY:
                return handler._json(413, {"error": "Invalid worker request size"})
            if size == 0 and CONTROL.fullmatch(path):
                body = {}
            else:
                if handler.headers.get_content_type() != "application/json":
                    return handler._json(415, {"error": "Expected application/json"})
                body = json.loads(handler.rfile.read(size))
                json.dumps(body, allow_nan=False)
        if path in SCENE_ROUTES:
            scene = handler.visitor_path(owner) / "scene.json"
            if scene.is_file():
                files["scene.json"] = json.loads(scene.read_bytes())
    except (ValueError, RecursionError, OSError):
        return handler._json(400, {"error": "Invalid worker request"})
    return dispatch(handler, path, method, owner, body, query, files)
