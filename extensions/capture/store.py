"""Immutable local scan snapshots. No files other than processed exports enter the inbox."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = (
    Path(os.getenv("MORPHEUS_CAPTURE_HOME", Path.home() / ".morpheus/capture")).expanduser().resolve()
)
CLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs"
INBOX = (
    Path(os.getenv("MORPHEUS_INBOX", (CLOUD if CLOUD.is_dir() else HOME) / "Morpheus Inbox"))
    .expanduser()
    .resolve()
)
PORT = int(os.getenv("MORPHEUS_CAPTURE_PORT", "8791"))
SAMPLE = ROOT / "public/samples/rustic-kitchen-500k.spz"
LIMIT = 384 * 1024 * 1024


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    data = json.dumps(obj, allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        file.write(data)
    os.replace(file.name, path)


def directory(key):
    if (
        not isinstance(key, str)
        or not re.fullmatch("[0-9a-f]{24}", key)
        or not (HOME / key / "raw.json").exists()
    ):
        raise ValueError("Unknown capture.")
    return HOME / key


def fingerprint(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Use a regular export file.")
    s = path.stat()
    if not 0 < s.st_size <= LIMIT:
        raise ValueError("Export must be 1 byte to 384 MiB.")
    return s.st_size, s.st_mtime_ns, s.st_ino


def sources(path):
    if path != SAMPLE and (path.parent != INBOX or path.suffix.lower() not in (".spz", ".ply")):
        raise ValueError("Select a PLY or SPZ in the inbox.")
    mesh = (
        path.with_name("rustic-kitchen-collider.glb") if path == SAMPLE else path.with_suffix(".glb")
    )
    return [path, mesh] if mesh.exists() else [path]


def snapshot(path, up, desk=False):
    desk = desk or path.stem.lower().endswith(".desk")
    if up not in ("y-down", "y-up", "z-up"):
        raise ValueError("Unknown up axis.")
    files = sources(path)
    before = [fingerprint(p) for p in files]
    with tempfile.TemporaryDirectory(dir=HOME) as temp:
        stage = Path(temp)
        digest = hashlib.sha256(("v5:" + up + path.suffix.lower() + str(path == SAMPLE)).encode())
        if desk:
            digest.update(b"desk-v1")
        for file in files:
            dest = stage / ("scan" + file.suffix.lower())
            with (
                os.fdopen(os.open(file, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f,
                dest.open("wb") as out,
            ):
                shutil.copyfileobj(f, out)
            with dest.open("rb") as data:
                digest.update(hashlib.file_digest(data, "sha256").digest())
        if files != sources(path) or before != [fingerprint(p) for p in files]:
            raise ValueError("Input changed while copying. Waiting for sync.")
        key = digest.hexdigest()[:24]
        if not (HOME / key).exists():
            save(
                stage / "input.json",
                {
                    "id": key,
                    "name": path.name,
                    "up": up,
                    "sample": path == SAMPLE,
                    "desk": desk,
                    "suffix": path.suffix.lower(),
                    "created": time.time(),
                    "sha256": digest.hexdigest(),
                },
            )
            worker("import", stage)
            stage.rename(HOME / key)
    return key


def desk_example():
    from .desk import example

    key = hashlib.sha256(b"synthetic-so101-desk-v1").hexdigest()[:24]
    if not (HOME / key).exists():
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            stage = Path(tmp)
            example(stage / "scan.ply")
            save(
                stage / "input.json",
                {
                    "id": key,
                    "up": "z-up",
                    "desk": True,
                    "sample": True,
                    "name": "Practice desk (synthetic).ply",
                    "suffix": ".ply",
                    "created": time.time(),
                    "sha256": hashlib.sha256((stage / "scan.ply").read_bytes()).hexdigest(),
                },
            )
            worker("import", stage)
            stage.rename(HOME / key)
    if not (HOME / key / "scene.json").exists():
        review(key, key, 0.8, {})
    return key


def worker(action, path):
    result = subprocess.run(
        [sys.executable, "-m", "extensions.capture.worker", action, str(path)],
        cwd=ROOT,
        timeout=240,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        msg = result.stderr.strip().splitlines()
        raise ValueError(
            msg[-1][:300] if msg else "Scan worker failed. Check file integrity and local memory."
        )


def current(folder):
    return read(folder / ("scene.json" if (folder / "scene.json").exists() else "raw.json"))


def modified(folder):
    return str(
        max(
            (folder / name).stat().st_mtime_ns
            for name in ("raw.json", "scene.json", "run.json")
            if (folder / name).exists()
        )
    )


def check_revision(folder, revision):
    if current(folder)["revision"] != revision:
        raise ValueError("Scene changed. Reload before submitting edits.")


def review(key, revision, width, edits):
    import mujoco

    from pipeline.export import export_files

    from .geometry import calibrate

    folder = directory(key)
    check_revision(folder, revision)
    scene = calibrate(read(folder / "raw.json"), width, edits)
    scene["revision"] = hashlib.sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest()[:24]
    scene["edits"] = edits
    files = export_files(scene)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        for name, data in files.items():
            (stage / name).write_text(data)
        mujoco.MjModel.from_xml_path(str(stage / "scene.xml"))
        import zipfile

        with zipfile.ZipFile(stage / "bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name in files:
                z.write(stage / name, name)
        for name in ("bundle.zip", "environment.xml", "scene.xml", "scene.json"):
            os.replace(stage / name, folder / name)
    return scene


def train(key, revision, target):
    folder = directory(key)
    check_revision(folder, revision)
    scene = current(folder)
    if scene["source"].get("desk"):
        raise ValueError("Use SO-101 on a desktop scan.")
    if not scene["source"]["reviewed"]:
        raise ValueError("Measure and review the scene first.")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        save(stage / "request.json", {"target": target})
        worker("train", stage)
        check_revision(folder, revision)
        for name in ("actor.pt", "run.json"):
            os.replace(stage / name, folder / name)
    return read(folder / "run.json")


def describe(key):
    folder = directory(key)
    scene = current(folder)
    run = read(folder / "run.json") if (folder / "run.json").exists() else None
    return {
        "scene": scene,
        "modified": modified(folder),
        "run": run if run and scene["revision"] == run["revision"] else None,
    }


class Watch:
    def __init__(self):
        self.pending = {}
        self.done = {}
        self.errors = {}

    def ready(self):
        candidates = [
            p
            for p in INBOX.iterdir()
            if p.suffix.lower() in (".spz", ".ply") and not p.name.startswith(".")
        ]
        for p in set(self.pending) - set(candidates):
            self.pending.pop(p, None)
            self.done.pop(p, None)
            self.errors.pop(p, None)
        for path in sorted(candidates):
            try:
                stamp = tuple(fingerprint(p) for p in sources(path))
            except (ValueError, OSError) as exc:
                self.errors[path] = str(exc)
                continue
            if self.pending.get(path) != stamp:
                self.pending[path] = stamp
                self.errors.pop(path, None)
            elif self.done.get(path) != stamp:
                yield path, stamp
