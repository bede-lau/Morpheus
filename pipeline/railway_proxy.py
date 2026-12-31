"""Same-origin API gateway. Private Blob snapshots and credentials stay on Vercel."""
import gzip
import hashlib
from http.client import HTTPSConnection
from http import HTTPStatus
import json
import os
import re
from tempfile import SpooledTemporaryFile
from wsgiref.util import FileWrapper

from . import gateway, hosted_arm, landmarks, task_planner, worker_routes
from .read_api import validate_replay

# These routes use the Vercel-only Decisions credential.
LOCAL_ROUTES = {"/api/objects/status", "/api/objects/match"}
RESPONSE_HEADERS = {"content-type", "content-disposition", "x-morpheus-validation", "x-morpheus-revision"}
EXPORT_CHUNK = 256_000


def _experiment_download(response):
    """Finish the upstream read before sending success, without buffering a campaign in RAM."""
    expected = response.getheader("Content-Length")
    archive = SpooledTemporaryFile(max_size=1_000_000)
    try:
        while chunk := response.read(EXPORT_CHUNK):
            archive.write(chunk)
        if not archive.tell() or (expected is not None and archive.tell() != int(expected)):
            raise ValueError("Incomplete experiment export")
        archive.seek(0)
        return FileWrapper(archive, EXPORT_CHUNK)
    except BaseException:
        archive.close()
        raise


def connect(host):
    # Deployment configuration only. Never accept a client origin, URL or redirect.
    if not re.fullmatch(r"[a-z0-9-]+\.up\.railway\.app", host):
        raise ValueError("Expected a Railway service hostname")
    return HTTPSConnection(host, timeout=75)


def _custom_steps(body, req):
    if not isinstance(body, dict) or not os.environ.get("OPENAI_API_KEY"):
        return None
    task = body.get("task")
    if (not isinstance(task, str) or not 1 <= len(task.strip()) <= 200
            or body.get("robot") not in (*task_planner.ROBOT_IDS, None)):
        return None
    slug = task_planner.slugify(task)
    if slug in task_planner.KITCHEN_DEMOS or slug in task_planner.CHECKS:
        return None
    # Retain custom language planning without forwarding the OpenAI API key.
    scene = req.visitor_directory / "scene.json"
    marker = landmarks.visitor_scene_path.set(scene if scene.exists() else None)
    try:
        return task_planner.plan_steps(task.strip(), landmarks.compute_landmarks()["landmarks"])
    finally:
        landmarks.visitor_scene_path.reset(marker)


def _changes(path, result):
    """Recreate the existing on-disk write set from the authoritative API result."""
    if path == "/api/objects/scene":
        if result.get("kind") != "simready-replacements" or not isinstance(result.get("revision"), int):
            raise ValueError("Invalid scene response")
        return {"scene.json": result}
    slug = result["slug"]
    if not re.fullmatch(r"[a-z0-9-]{1,80}", slug) or not result["results"]:
        raise ValueError("Invalid task response")
    writes = {}
    for robot, envelope in result["results"].items():
        if robot not in task_planner.ROBOT_IDS or envelope["taskSlug"] != slug:
            raise ValueError("Unexpected task robot or slug")
        validate_replay(envelope, robot, envelope["environmentRevision"])
        writes[f"replays/{robot}.json"] = envelope
        if not envelope["replay"].get("physics"):
            writes[f"rollouts/{slug}/{robot}.json"] = envelope
            if slug == task_planner.HEADLINE:
                writes[f"rollouts/default/{robot}.json"] = envelope
    return writes


def forward(req, host):
    path, method = req.path, req.command
    if not req._allowed_origin():
        return req._json(403, {"error": "Expected a same-origin request"})
    if method == "HEAD":
        method = "GET"
    headers = {"Accept-Encoding": "identity"}
    data = None
    training = hosted_arm.ROUTE.fullmatch(path)
    worker = worker_routes.worker_path(path)
    if method == "POST":
        try:
            size = int(req.headers.get("Content-Length", "-1"))
        except ValueError:
            size = -1
        limit = 12_000_000 if path.startswith("/api/objects/") else 5 * 1024 * 1024
        if training:
            limit = hosted_arm.MAX_BODY
        if worker and worker_routes.CONTROL.fullmatch(path) and req.headers.get("Content-Length", "0") == "0":
            data = b"{}"
        elif not 0 <= size <= limit:
            return req._json(413 if size > limit else 411, {"error": "Invalid request size"})
        elif req.headers.get_content_type() != "application/json":
            return req._json(415, {"error": "Expected application/json"})
        else:
            data = req.rfile.read(size)
            if len(data) != size:
                return req._json(400, {"error": "Incomplete request"})
        headers["Content-Type"] = "application/json"

    private = gateway.visitor_route(path, method)
    compressed = req.headers.get("X-Morpheus-Body-Encoding") == "gzip"
    if private or training or worker or (method == "POST" and compressed and path in gateway.BINARY_ROUTES):
        token = req.headers.get("X-Morpheus-Visitor", "")
        if (private or training or worker) and not re.fullmatch("[a-f0-9]{64}", token):
            return req._json(401, {"error": "A valid visitor session is required"})
        try:
            body = json.loads(data) if data is not None else None
            if training or worker:
                json.dumps(body, allow_nan=False)
        except (ValueError, UnicodeError, RecursionError):
            return req._json(400, {"error": "Invalid JSON"})
        if private or path in worker_routes.SCENE_ROUTES:
            req.load_snapshot(hashlib.sha256(token.encode()).hexdigest())
        files = gateway.request_files(req.saved, path)
        steps = None
        if path == "/api/tasks/plan":
            if "scene.json" in files:
                (req.visitor_directory / "scene.json").write_text(json.dumps(files["scene.json"]))
            steps = _custom_steps(body, req)
        context = dict(method=method, path=path, files=files, body=body, steps=steps)
        if worker:
            context["query"] = req.worker_query
        if training or worker:
            # Only the visitor digest identifies the owner. A Modal job may include a one-run API token in its body.
            context["owner"] = hashlib.sha256(token.encode()).hexdigest()
        data = gzip.compress(json.dumps(context, separators=(",", ":"), ensure_ascii=False,
                                        allow_nan=False).encode(), compresslevel=3)
        headers.update({"Authorization": "Bearer " + os.environ["MORPHEUS_GATEWAY_KEY"],
                        "Content-Type": "application/gzip"})
        method, path = "POST", gateway.ENDPOINT

    connection = connect(host)
    try:
        connection.request(method, path, data, headers)
        response = connection.getresponse()
        if 300 <= response.status < 400 or not re.fullmatch(r"[a-f0-9]{40}", response.getheader("X-Morpheus-Revision", "")):
            raise ValueError("Unverified backend response")
        req.status = f"{response.status} {HTTPStatus(response.status).phrase}"
        req.response_headers = [(k, v) for k, v in response.getheaders() if k.lower() in RESPONSE_HEADERS]
        req.response_headers.extend([("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                                     ("X-Morpheus-Backend", "railway")])
        if (response.status == 200 and req.command == "GET"
                and re.fullmatch(r"/api/experiments/[a-f0-9]{32}/export", req.path)):
            return _experiment_download(response)
        payload = response.read()
        if response.status == 200 and req.digest and req.command == "POST" and req.path in gateway.WRITE_ROUTES:
            req.changes = _changes(req.path, json.loads(payload))
        req.response_headers.append(("Content-Length", str(len(payload))))
        req.wfile.write(payload)
    finally:
        connection.close()
