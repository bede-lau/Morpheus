"""Private Vercel Blob snapshots of the existing visitor file layout."""
import gzip
import json
import os
import re
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DIGEST = re.compile(r"[a-f0-9]{64}")
VISITOR_FILE = re.compile(r"(?:scene\.json|replays/(?:g1|go2|stretch)\.json|rollouts/[a-z0-9-]{1,80}/(?:g1|go2|stretch)\.json)")
MAX_SNAPSHOT = 64 * 1024 * 1024


class SnapshotConflict(Exception):
    pass


def read_files(directory):
    return {str(path.relative_to(directory)): json.loads(path.read_bytes())
            for path in directory.rglob("*.json") if VISITOR_FILE.fullmatch(str(path.relative_to(directory)))}


def restore_files(directory, contents):
    for name, content in contents.items():
        if not VISITOR_FILE.fullmatch(name):
            raise ValueError("Invalid visitor snapshot path")
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, allow_nan=False))


class VisitorBlob:
    def __init__(self, token=None, store_id=None):
        self.token = token or os.environ["BLOB_READ_WRITE_TOKEN"]
        self.store_id = (store_id or os.environ["MORPHEUS_BLOB_STORE_ID"]).removeprefix("store_")
        if not re.fullmatch(r"[a-zA-Z0-9]+", self.store_id):
            raise ValueError("Invalid Blob store ID")

    def headers(self):
        return {"Authorization": "Bearer " + self.token, "x-vercel-blob-store-id": self.store_id}

    @staticmethod
    def pathname(digest):
        if not DIGEST.fullmatch(digest):
            raise ValueError("Invalid visitor digest")
        return f"visitors/{digest}.json.gz"

    def load(self, digest):
        path = self.pathname(digest)
        req = Request(f"https://{self.store_id.lower()}.private.blob.vercel-storage.com/{path}?cache=0",
                      headers=self.headers())
        try:
            with urlopen(req, timeout=15) as response, gzip.GzipFile(fileobj=response) as compressed:
                data = compressed.read(MAX_SNAPSHOT + 1)
                etag = response.headers.get("ETag")
        except HTTPError as exc:
            if exc.code == 404:
                return {}, None
            raise
        if len(data) > MAX_SNAPSHOT or not etag:
            raise ValueError("Invalid visitor snapshot")
        return json.loads(data), etag

    def save(self, digest, contents, etag):
        data = json.dumps(contents, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > MAX_SNAPSHOT:
            raise ValueError("Visitor snapshot exceeds 64 MB")
        headers = {**self.headers(), "x-api-version": "12", "x-vercel-blob-access": "private",
                   "x-content-type": "application/gzip", "x-add-random-suffix": "0", "x-cache-control-max-age": "0"}
        if etag:
            headers.update({"x-allow-overwrite": "1", "x-if-match": etag})
        query = urlencode({"pathname": self.pathname(digest)})
        req = Request(f"https://vercel.com/api/blob?{query}", data=gzip.compress(data, mtime=0), headers=headers, method="PUT")
        try:
            with urlopen(req, timeout=25) as response:
                response.read()
        except HTTPError as exc:
            details = exc.read(8192).decode(errors="replace").lower()
            if exc.code in (409, 412) or not etag and exc.code == 400 and "already exists" in details:
                raise SnapshotConflict from None
            raise
