"""Verify the public catalogue. --publish uploads missing hashes via Wrangler and writes the verified index."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ORIGIN = "https://morpheus-models.morpheus-environment.workers.dev"
INDEX = Path("cloudflare/models/verified.json")
SOURCES = ["src/catalog/*.glb", "src/robots/*.glb", "src/hands/*.glb", "output/simready/prepared/*/model.glb"]


def verify(item):
    digest, path = item
    key = "v1/" + digest + ".glb"
    url = Request(ORIGIN + "/" + key, headers={"User-Agent": "MorpheusCatalog/1.0"})
    try:
        response = urlopen(url, timeout=60)
    except HTTPError as error:
        if error.code != 404 or not args.publish:
            raise
        subprocess.run([os.getenv("WRANGLER", "wrangler"), "r2", "object", "put",
                        "morpheus-public-models/" + key, "--remote", "--file", path,
                        "--content-type", "model/gltf-binary"], stdout=subprocess.DEVNULL, check=True)
        response = urlopen(url, timeout=60)
    with response:
        if (response.status != 200 or response.headers.get("Access-Control-Allow-Origin") != "*"
                or response.headers.get_content_type() != "model/gltf-binary"
                or hashlib.sha256(response.read()).hexdigest() != digest):
            raise ValueError(f"Worker returned incorrect data or headers for {path}")
    print(f"Verified {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", *SOURCES]).decode().strip("\0").split("\0")
    models = {}
    for name in paths:
        file = Path(name)
        if file.is_symlink() or not any(file.match(pattern) for pattern in SOURCES):
            raise ValueError(name)
        data = file.read_bytes()
        if data[:8] != b"glTF\x02\0\0\0" or int.from_bytes(data[8:12], "little") != len(data):
            raise ValueError(name)
        models[hashlib.sha256(data).hexdigest()] = name
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(verify, models.items()))
    index = dict(origin=ORIGIN, hashes=sorted(models))
    if args.publish:
        INDEX.write_text(json.dumps(index, indent=2) + "\n")
    elif index != json.loads(INDEX.read_text()):
        raise ValueError("Unpublished models or obsolete index")
    print(len(paths), "files verified,", len(models), "distinct models")
