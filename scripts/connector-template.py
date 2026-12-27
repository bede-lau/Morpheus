"""Morpheus Connect. Run with Python 3.10+ and --cuda, --modal, or --cpu."""
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

PAYLOAD = "__MORPHEUS_PAYLOAD__"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    devices = cli.add_mutually_exclusive_group(required=True)
    for name in ("cpu","cuda","modal"):
        devices.add_argument("--"+name,action="store_const",const=name,dest="device")
    cli.add_argument("--origin", default="https://morpheus-swart.vercel.app")
    cli.add_argument("--install-only",action="store_true")
    cli.add_argument("--local-viewer", action="store_true", help="Serve the public trainer UI on loopback")
    args = cli.parse_args()
    home = Path.home()/".morpheus"/"connect"
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    version = hashlib.sha256(PAYLOAD.encode()).hexdigest()[:16]
    root = home/version
    for rel,content in json.loads(gzip.decompress(base64.b64decode(PAYLOAD))).items():
        path = root/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content,encoding="utf8")
    os.chdir(root)
    def python(folder):
        return folder/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    def run(*cmd):
        subprocess.run(cmd,check=True)
    uv = shutil.which("uv")
    if not uv:
        bootstrap = home/"bootstrap"
        if not python(bootstrap).is_file():
            venv.create(bootstrap,with_pip=True)
        uv = python(bootstrap).with_name("uv.exe" if os.name=="nt" else "uv")
        if not uv.exists():
            run(python(bootstrap),"-m","pip","install","uv")
    env = home/(args.device+"-"+version)
    py = python(env)
    if not py.is_file():
        run(uv,"venv","--python","3.12",env)
    deps = ["-r","requirements-warp.txt" if args.device=="cuda" else "requirements-training.txt"]
    if sys.platform in ("linux","win32"):
        deps+=["--torch-backend","auto" if args.device=="cuda" else "cpu"]
    if args.device=="modal":
        deps+=["modal==1.6.4"]
    run(uv,"pip","install","--python",py,*deps)
    run(py,"-m","pipeline.training.prepare","--so101")
    run(py,"-c","from pipeline.training.connector import bridge; from pipeline.training.so101 import Table; Table(); bridge('https://morpheus-swart.vercel.app','probe',1)")
    if args.install_only:
        return
    os.environ["MORPHEUS_MODAL"]="1" if args.device=="modal" else "0"
    if args.device=="modal":
        if subprocess.run([py,"-m","modal","token","info"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
            run(py,"-m","modal","token","new")
    if args.device=="cuda":
        run(py,"-c","from pipeline.training.compute import choices; import sys; sys.exit(0 if choices()['cuda'] else 'CUDA unavailable. Check your NVIDIA driver or use the browser CPU.')")
    os.execv(str(py),[str(py),"-m","pipeline.training.connector",args.origin,args.device] + (["--local-viewer"] if args.local_viewer else []))


if __name__=="__main__":
    main()
