"""Fetch pinned local camera assets. Existing verified files need no network."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2] / ".morpheus/assets"
SIGLIP = "https://huggingface.co/google/siglip2-base-patch16-224/resolve/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2/"
MODEL = "https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/"
MODELS = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/"
WEIGHTS = "https://github.com/bede-lau/Morpheus/releases/download/v0.1.0/"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("siglip2","owlv2","manipulation"),help="Only verify or fetch this model's files")
    model = parser.parse_args().model
    for rel, expected in json.loads(Path(__file__).with_name("vision_assets.json").read_text()).items():
        if model is not None and Path(rel).parts[0]!=model:
            continue
        path = ROOT/rel
        if path.exists() and sha(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        base = {"owlv2": MODEL, "siglip2": SIGLIP, "manipulation": WEIGHTS}.get(path.parent.name)
        url = base+path.name if base else MODELS+path.stem+"/glTF-Binary/"+path.name
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder)/path.name
            fetched = subprocess.run(["curl","-fLsS","--retry","2","--max-time","900","-o",str(temp),url],capture_output=True,text=True)
            if fetched.returncode:
                why = (fetched.stderr.strip().splitlines() or ["curl stopped"])[-1]
                raise SystemExit(f"{path.name} could not be downloaded from {url} ({why}).")
            if sha(temp) != expected:
                raise SystemExit(f"{path.name} was not installed, because the file at {url} is not the tested one.")
            if path.parent.name=="manipulation" and path.exists():
                path.replace(path.with_suffix(".replaced"))        # perhaps somebody's own training
            temp.replace(path)
    print(f"Verified {model}." if model else "Verified SigLIP 2, OWLv2, tabletop props and grasp weights.")


if __name__ == "__main__":
    main()
