"""Local-only capture service. Serialise mutations across the browser and MCP."""

import asyncio
import subprocess
from contextlib import suppress
from pathlib import Path

from aiohttp import web

from pipeline.training import compute

from . import store as db
from .arm_jobs import ArmJobs

HERE = Path(__file__).parent
ORIGIN = f"http://127.0.0.1:{db.PORT}"


@web.middleware
async def local(request, handler):
    if request.host != ORIGIN[7:] or request.headers.get("Origin", ORIGIN) != ORIGIN:
        raise web.HTTPForbidden()
    if request.method == "POST" and request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    try:
        response = await handler(request)
    except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as e:
        return web.json_response({"error": str(e)}, status=400)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin",
            "X-Frame-Options": "DENY",
        }
    )
    return response


class Capture:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.watch = db.Watch()
        self.arms = ArmJobs()
        self.busy = None

    async def mutate(self, label, fn, *args):
        async with self.lock:
            self.busy = label
            try:
                return await asyncio.to_thread(fn, *args)
            finally:
                self.busy = None

    async def poll(self):
        while True:
            try:
                for path, stamp in self.watch.ready():
                    try:
                        await self.mutate("Importing " + path.name, db.snapshot, path, "y-down")
                        self.watch.errors.pop(path, None)
                    except (ValueError, OSError, subprocess.TimeoutExpired) as e:
                        self.watch.errors[path] = str(e)
                    self.watch.done[path] = stamp
                self.watch.errors.pop(db.INBOX, None)
            except OSError as e:
                self.watch.errors[db.INBOX] = str(e)
            await asyncio.sleep(2)

    async def lifecycle(self, app):
        task = asyncio.create_task(self.poll())
        yield
        task.cancel()
        await self.arms.close()
        with suppress(asyncio.CancelledError):
            await task

    async def index(self, request):
        items = [
            dict(db.read(f), modified=db.modified(f.parent))
            for f in db.HOME.glob("?" * 24 + "/input.json")
        ]
        return web.json_response(
            {
                "scans": sorted(items, key=lambda i: -i["created"]),
                "busy": self.busy,
                "inbox": str(db.INBOX),
                "files": [p.name for p in self.watch.pending],
                "errors": {p.name: v for p, v in self.watch.errors.items()},
            }
        )

    async def action(self, request):
        body = await request.json()
        if not isinstance(body, dict):
            raise TypeError("Expected JSON object.")
        op = request.match_info["op"]
        if op == "arm":
            async with self.lock:
                return web.json_response(self.arms.start(body))
        if op == "stop-arm":
            return web.json_response(self.arms.stop(body["id"], body["job"]))
        if op == "import":
            name = body["name"]
            if Path(name).name != name:
                raise ValueError("Choose an inbox filename.")
            path = db.INBOX / name
            key = await self.mutate(
                "Importing " + name,
                db.snapshot,
                path,
                body.get("up", "y-down"),
                body.get("desk") is True,
            )
            self.watch.errors.pop(path, None)
            return web.json_response({"id": key})
        if op == "desk":
            return web.json_response({"id": await self.mutate("Preparing desk", db.desk_example)})
        if op == "sample":
            return web.json_response(
                {"id": await self.mutate("Reading kitchen sample", db.snapshot, db.SAMPLE, "y-down")}
            )
        if op == "review":
            if self.arms.active and self.arms.active[0] == body["id"]:
                raise ValueError("Stop the SO-101 run before editing its desk.")
            scene = await self.mutate(
                "Compiling MJCF", db.review, body["id"], body["revision"], body["width"], body["edits"]
            )
            return web.json_response({"revision": scene["revision"]})
        if op == "train":
            run = await self.mutate(
                "Training Go2 and checking contacts",
                db.train,
                body["id"],
                body["revision"],
                body.get("target"),
            )
            return web.json_response({k: v for k, v in run.items() if k not in ("log", "frames")})
        raise web.HTTPNotFound()

    async def file(self, request):
        key = request.match_info["id"]
        folder = db.directory(key)
        name = request.match_info["file"]
        if name == "arm":
            return web.json_response(self.arms.status(key))
        if name == "so101.json" and (self.arms.status(key) or {}).get("status") == "complete":
            if not (folder / name).is_file():
                raise web.HTTPNotFound()
            return web.FileResponse(folder / name, headers={
                "Content-Disposition": 'attachment; filename="so101.json"',
            })
        if name == "so101.pt" and (self.arms.status(key) or {}).get("status") == "complete":
            return web.FileResponse(
                folder / name, headers={"Content-Type": "application/octet-stream"}
            )
        if name == "state":
            return web.json_response(db.describe(key))
        if name == "scan":
            return web.FileResponse(
                folder / ("scan" + db.read(folder / "input.json")["suffix"]),
                headers={"Content-Type": "application/octet-stream"},
            )
        if name == "bundle.zip" and (folder / name).exists():
            return web.FileResponse(folder / name)
        if name == "actor.pt" and db.describe(key)["run"]:
            return web.FileResponse(
                folder / name, headers={"Content-Type": "application/octet-stream"}
            )
        raise web.HTTPNotFound()


def app():
    db.HOME.mkdir(exist_ok=True, mode=0o700, parents=True)
    db.INBOX.mkdir(exist_ok=True, mode=0o700, parents=True)
    subprocess.run(
        [
            str(db.ROOT / "node_modules/.bin/esbuild"),
            str(HERE / "view.js"),
            "--bundle",
            "--format=esm",
            "--target=es2022",
            "--jsx=automatic",
            "--outfile=" + str(db.HOME / "view.js"),
        ],
        check=True,
        cwd=db.ROOT,
    )
    cap = Capture()
    instance = web.Application(middlewares=[local], client_max_size=2 * 1024**2)
    instance.cleanup_ctx.append(cap.lifecycle)

    async def training_options(request):
        return web.json_response(await asyncio.to_thread(compute.choices))

    instance.router.add_get("/api/compute", training_options)
    instance.router.add_get("/api", cap.index)
    instance.router.add_post("/api/{op}", cap.action)
    instance.router.add_get("/api/{id}/{file}", cap.file)

    async def static(request):
        assets = {
            "/": HERE / "index.html",
            "/robots/so101.glb": db.ROOT / "src/catalog/so101.glb",
            "/view.css": db.HOME / "view.css",
            "/view.js": db.HOME / "view.js",
            "/robots/go2.glb": db.ROOT / "src/robots/go2.glb",
            "/robots/go2.json": db.ROOT / "src/robots/go2.json",
        }
        if request.path not in assets:
            raise web.HTTPNotFound()
        return web.FileResponse(assets[request.path])

    instance.router.add_get("/{tail:.*}", static)
    return instance


if __name__ == "__main__":
    web.run_app(app(), host="127.0.0.1", port=db.PORT)
