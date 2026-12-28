"""Optional pinned physics assets. Publish a complete download atomically."""
from pathlib import Path
import tarfile
import tempfile
from urllib.request import urlopen

from .embodiment import CATALOG, MODELS, model_path


def complete(folder):
    return all((folder / model["xml"]).is_file() for model in MODELS.values())


def main():
    first = next(iter(MODELS.values()))
    root = model_path(first).parents[len(Path(first["xml"]).parts)-1]
    if complete(root):
        print("Catalog already available at", root)
        return
    if root.exists():
        raise SystemExit("Incomplete catalog. Set MORPHEUS_MENAGERIE to a new directory.")
    root.parent.mkdir(parents=True, exist_ok=True)
    revision = CATALOG["revision"]
    url = f"https://codeload.github.com/google-deepmind/mujoco_menagerie/tar.gz/{revision}"
    print("Downloading pinned Menagerie robot assets (about 2 GiB extracted)…", flush=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        with urlopen(url, timeout=180) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            tar.extractall(scratch, filter="data")
        folder = Path(scratch) / f"mujoco_menagerie-{revision}"
        if not complete(folder):
            raise ValueError("Incomplete Menagerie catalog.")
        folder.rename(root)


if __name__ == "__main__":
    main()
