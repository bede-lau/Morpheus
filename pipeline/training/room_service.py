"""Keeps measured rooms on this computer, every revision by its digest, and serves them to the browser and to Discover."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
from tempfile import NamedTemporaryFile
import threading
import time

from .. import calibrated_room as rooms, room_physics, room_scan
from . import room_manipulation, scan_room

IDENT = re.compile(r"room-[0-9a-f]{12}")
DIGEST = re.compile(r"[0-9a-f]{64}")
MAX_SCAN, MAX_RECORD = 512 * 2 ** 20, 4_000_000


class StaleRoom(ValueError):
    def __init__(self):
        super().__init__("This room was changed in the meantime. Open its newest version and try again.")


def is_room(value):
    return isinstance(value, str) and IDENT.fullmatch(value) is not None


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(text)
            out.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class RoomStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = threading.RLock()
        self._scans, self._checks = OrderedDict(), OrderedDict()

    # --- files ---
    def _folder(self, ident):
        if not is_room(ident) or not (self.folder / ident / "current").is_file():
            raise KeyError("That room is not on this computer.")
        return self.folder / ident

    def current_digest(self, ident):
        return (self._folder(ident) / "current").read_text().strip()

    def load(self, ident, digest=None, *, pinned=True):
        """The newest revision. A given digest must be the newest one, unless `pinned` is False, which opens history."""
        with self.lock:
            current = self.current_digest(ident)
            if digest is not None and (not isinstance(digest, str) or not DIGEST.fullmatch(digest) or pinned and digest != current):
                raise StaleRoom()
            path = self._folder(ident) / f"{digest or current}.json"
            if not path.is_file() or path.stat().st_size > MAX_RECORD:
                raise KeyError("That version of the room is not on this computer.")
            record = json.loads(path.read_text())
        # A file edited by hand keeps its old digest, so the checks can see that it no longer fits.
        return dict(rooms.normalise(record), digest=record.get("digest"))

    def list(self):
        found = []
        for path in self.folder.glob("room-*/current"):
            try:
                record = self.load(path.parent.name)
            except (KeyError, ValueError, OSError):
                continue
            found.append({k: record[k] for k in ("id", "name", "revision", "digest", "savedAt")} |
                         dict(objects=[o["label"] for o in record["objects"]], measured=record["calibration"]["status"] == "measured", scan=record["source"]["fileName"]))
        return sorted(found, key=lambda r: r["savedAt"] or "", reverse=True)

    def scan_path(self, digest):
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            return None
        return next((p for p in (self.folder / "scans").glob(digest + ".*") if p.suffix[1:] in room_scan.FORMATS), None)

    def scan(self, digest):
        path = self.scan_path(digest)
        if path is None:
            return None
        with self.lock:
            if digest not in self._scans:
                self._scans[digest] = room_scan.read(path)
            self._scans.move_to_end(digest)
            while len(self._scans) > 2:
                self._scans.popitem(last=False)
            return self._scans[digest]

    def add_scan(self, temporary, name):
        suffix = Path(name).suffix[1:].lower()
        if suffix not in room_scan.FORMATS:
            raise ValueError("Choose an SPZ, PLY or SPLAT scan.")
        digest = sha256()
        with open(temporary, "rb") as body:
            while block := body.read(2 ** 20):
                digest.update(block)
        digest = digest.hexdigest()
        size = Path(temporary).stat().st_size
        old = self.scan_path(digest)
        if old is None:
            scan = room_scan.parse(Path(temporary).read_bytes(), suffix)      # refuses a broken file before it is kept
            target = self.folder / "scans" / f"{digest}.{suffix}"
            Path(temporary).replace(target)
            with self.lock:
                self._scans[digest] = scan
        return dict(sha256=digest, bytes=size, format=suffix, splats=len(self.scan(digest).points))

    # --- revisions ---
    def _save(self, record, expected):
        with self.lock:
            if expected is not None and self.current_digest(record["id"]) != expected:
                raise StaleRoom()
            record = dict(record, savedAt=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            try:
                cell = scan_room.work_cell(record, self.scan(record["source"]["sha256"]))
                record["cameraRegistration"] = scan_room.registration(cell)
            except (ValueError, FileNotFoundError):
                record["cameraRegistration"] = None
            folder = self.folder / record["id"]
            _write(folder / f"{record['digest']}.json", json.dumps(record, allow_nan=False, indent=1))
            _write(folder / "current", record["digest"])
        return record

    def _measured_scan(self, record):
        scan = self.scan(record["source"]["sha256"])
        if scan is None:
            raise ValueError("Upload the scan before saving its room.")
        return scan

    def create(self, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a room.")
        source = data.get("source") if isinstance(data.get("source"), dict) else {}
        scan = self.scan(source.get("sha256"))
        if scan is None:
            raise ValueError("Upload the scan before saving its room.")
        if isinstance(data.get("name"), str):               # two rooms from one file must be told apart
            name, taken, n = data["name"].strip(), {r["name"] for r in self.list()}, 1
            while data["name"] in taken:
                n += 1
                data = dict(data, name=f"{name[:76]} {n}")
        record = rooms.create(data, scan=scan)
        record = dict(record, id="room-" + secrets.token_hex(6), revision=1, parentDigest=None)
        return self._save(record, None)

    def change(self, ident, data):
        """Save the next revision. `baseDigest` names the one the caller was looking at."""
        allowed = {"baseDigest", "name", "calibration", "environment", "objects", "doors", "replacements", "rest"}
        if not isinstance(data, dict) or not {"baseDigest"} < set(data) <= allowed:
            raise ValueError("Say which version you changed, and what.")
        record = self.load(ident, data["baseDigest"] or "")
        scan = self._measured_scan(record)
        if "replacements" in data:              # new models from “Swap in objects”, added to the ones already here
            from ..simready import prepared_assets
            kept = data.get("objects", record["objects"])
            if not isinstance(data["replacements"], list) or not isinstance(kept, list):
                raise ValueError("Expected a list of objects.")
            added = rooms.objects_from_replacements(data["replacements"], prepared_assets(), [o.get("label") for o in kept if isinstance(o, dict)])
            points = rooms.room_points(record, scan)
            points = None if points is None else points[scan.solid]
            data = dict(data, objects=[*kept, *(rooms.seat(o, points) for o in added)])
        if set(data) & {"name", "calibration", "environment", "objects", "doors"}:
            record = rooms.update(record, scan=scan, **{k: data[k] for k in ("name", "calibration", "environment", "objects", "doors") if k in data})
        if "rest" in data:
            record = dict(room_physics.rest(record, data["rest"]), revision=record["revision"] + (set(data) == {"baseDigest", "rest"}))
        return self._save(dict(record, parentDigest=data["baseDigest"]), data["baseDigest"])

    # --- readiness ---
    def cell(self, record):
        return scan_room.work_cell(record, self.scan(record["source"]["sha256"]))

    def check(self, record, expected_digest=None):
        """The physics checks plus the ones that need the robot: a place to stand, and a scan that lines up through its camera."""
        key = record["id"], rooms.content_digest(record), expected_digest
        with self.lock:
            if key in self._checks:
                return self._checks[key]
        scan = self.scan(record["source"]["sha256"])
        report = room_physics.check(record, scan, expected_digest)
        problems, area = list(report["problems"]), None
        if scan is None:
            problems.append(dict(code="stale_transform", message="The scan file of this room is missing.", fix="Open the scan in the Room builder and save it again."))
        if not record["objects"]:
            problems.append(dict(code="no_workspace", message="There is nothing in this room for the robot to handle yet.",
                                 fix="Swap in at least one object."))
        elif record["calibration"]["status"] == "measured" and record["statics"]:
            try:
                room = scan_room.work_cell(record, scan)
                seen = scan_room.registration(room)
                report["measurements"]["registration"] = seen
                if seen["status"] == "misaligned":
                    problems.append(dict(code="scan_misaligned", message=f"The solid shapes are about {seen['medianDepthErrorM'] * 100:.0f} cm away from what the scan shows.",
                                         fix="Line the shapes up with the scan in the Room builder."))
                elif seen["status"] == "uneven":
                    report["warnings"].append(f"The solid shapes are about {seen['medianDepthErrorM'] * 100:.0f} cm away from the scan.")
                area = dict(cell=list(room.cell), surface=list(room.surface), height=room.height, objects=[o.name for o in room.objects],
                            outOfReach=[o.name for o in room.fixed], examples=scan_room.examples(room), actions=room_manipulation.workplace(record, area=room).actions())
                if room.fixed:
                    report["warnings"].append("Out of the robot's reach here, and fixed in place: " + ", ".join(o.name for o in room.fixed) + ".")
                if not area["examples"] and not any(a["ready"] for a in area["actions"]):
                    problems.append(dict(code="no_workspace", message="There is nothing the robot can do from here.", fix="Leave at least 10 cm free beside an object."))
            except scan_room.NoWorkArea as exc:
                problems.append(dict(code="no_workspace", message=str(exc), fix="Move an object, or correct the shapes in the Room builder."))
            except FileNotFoundError:
                problems.append(dict(code="robot_missing", message="The robot model is not installed on this computer.", fix="Follow the setup steps in the README."))
        report = dict(report, problems=problems, ready=not problems, workArea=area)
        with self.lock:
            self._checks[key] = report
            while len(self._checks) > 16:
                self._checks.popitem(last=False)
        return report

    def ready_cell(self, ident, digest=None):
        """The record and its work area, or a refusal that says what to fix first."""
        record = self.load(ident, digest)
        report = self.check(record, digest)
        if not report["ready"]:
            first = report["problems"][0]
            more = len(report["problems"]) - 1
            raise ValueError(f"{first['message']} {first['fix']}" + (f" {more} more to fix." if more else ""))
        return record, self.cell(record)


def register_rooms(service, prefix, store):
    from aiohttp import web
    reply = lambda value, status=200: web.json_response(value, status=status, headers={"Cache-Control": "no-store"})

    def found(work):
        async def handler(req):
            try:
                return await work(req)
            except StaleRoom as exc:
                return reply({"error": str(exc), "code": "stale_revision"}, 409)
            except KeyError as exc:
                return reply({"error": str(exc.args[0]) if exc.args else "Not found."}, 404)
        return handler

    async def scan(req):
        name = req.query.get("name", "")
        if not 1 <= len(name) <= 200:
            raise ValueError("The scan needs a file name.")
        folder = store.folder / "scans"
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, prefix="upload-", delete=False) as out:
            temporary = Path(out.name)
        try:
            size = 0
            with open(temporary, "wb") as out:
                async for block in req.content.iter_chunked(2 ** 18):
                    size += len(block)
                    if size > MAX_SCAN:
                        raise ValueError("Choose a scan smaller than 512 MB.")
                    out.write(block)
            return reply(await asyncio.to_thread(store.add_scan, temporary, name))
        finally:
            temporary.unlink(missing_ok=True)

    async def create(req):
        return reply(await asyncio.to_thread(store.create, await req.json()), 201)

    async def change(req):
        return reply(await asyncio.to_thread(store.change, req.match_info["id"], await req.json()))

    async def listing(_):
        return reply(await asyncio.to_thread(store.list))

    async def read(req):
        return reply(await asyncio.to_thread(store.load, req.match_info["id"], req.query.get("digest"), pinned=False))

    async def scan_file(req):
        record = await asyncio.to_thread(store.load, req.match_info["id"])
        path = store.scan_path(record["source"]["sha256"])
        if path is None:
            raise KeyError("The scan file of this room is missing.")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def check(req):
        data = await req.json()
        if not isinstance(data, dict) or not set(data) <= {"digest"}:
            raise ValueError("Expected the version to check.")

        def run():
            record = store.load(req.match_info["id"], data.get("digest"))
            return store.check(record, data.get("digest"))
        return reply(await asyncio.to_thread(run))

    path = prefix + "/rooms"
    service.router.add_put(path + "/scans", found(scan))
    service.router.add_get(path, found(listing))
    service.router.add_post(path, found(create))
    service.router.add_get(path + "/{id}", found(read))
    service.router.add_post(path + "/{id}", found(change))
    service.router.add_get(path + "/{id}/scan", found(scan_file))
    service.router.add_post(path + "/{id}/check", found(check))
