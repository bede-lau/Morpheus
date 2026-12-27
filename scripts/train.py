"""One-command local setup. Python 3.10+ bootstraps uv if needed. Node 22.12+ required for UI."""
import argparse
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import time
import venv
import webbrowser
from urllib.request import urlopen

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = "Scripts" if os.name == "nt" else "bin"
EXE = ".exe" if os.name == "nt" else ""


def run(*args):
    subprocess.run([str(a) for a in args], check=True, cwd=ROOT)


def install(args):
    uv = shutil.which("uv")
    if not uv:
        bootstrap = ROOT / ".morpheus/training/bootstrap"
        venv.create(bootstrap, with_pip=True)
        run(bootstrap/BIN/("python"+EXE), "-m", "pip", "install", "uv")
        uv = bootstrap/BIN/("uv"+EXE)
    env = ROOT / ".venv-training"
    python = env/BIN/("python"+EXE)
    if not python.exists():
        run(uv, "venv", "--python", "3.12", env)
    deps = ["-r", "requirements-warp.txt" if args.cuda else "requirements-training.txt"]
    if sys.platform in ("linux", "win32"):
        deps += ["--torch-backend", "auto" if args.cuda else "cpu"]
    if args.modal:
        deps.append("modal==1.6.4")
    run(uv, "pip", "install", "--python", python, *deps)
    run(python, "-m", "pipeline.training.prepare", "--so101")
    run(python, "-c", "from pipeline.training.so101 import Table; Table()")
    run(python, "-c", "from pipeline.training.server import app; app()")
    if args.catalog:
        run(python, "-m", "pipeline.training.install_catalog")
    if not (ROOT/"node_modules/vite/bin/vite.js").exists():
        if not shutil.which("npm"):
            raise SystemExit("Install Node.js 22.12+ with npm, then rerun this command.")
        run(shutil.which("npm"), "ci")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-only", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--modal", action="store_true", help="Enable cloud choices with your Modal account")
    parser.add_argument("--catalog", action="store_true", help="Fetch the pinned Menagerie models (about 2 GiB)")
    parser.add_argument("--cuda", action="store_true", help="Install local CUDA simulation dependencies")
    args = parser.parse_args()
    python = install(args)
    if args.install_only:
        return
    env = dict(os.environ, MORPHEUS_MODAL=str(int(args.modal)), MORPHEUS_ARM_PORT="8097",
               MORPHEUS_TRAINING_PORT="8097")
    for port in (8097, 5197):
        with socket.socket() as sock:
            if not sock.connect_ex(("127.0.0.1", port)):
                raise SystemExit(f"Port {port} is already in use. Stop the existing service first.")
    processes = []
    url = "http://127.0.0.1:5197/?view=train&robot=so101"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        for cmd in [[python, "-m", "pipeline.training.server"],
                    ["node", "node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port", "5197", "--strictPort"]]:
            processes.append(subprocess.Popen(cmd, env=env, cwd=ROOT))
        opened = False
        while all(p.poll() is None for p in processes):
            if not opened:
                try:
                    with urlopen("http://127.0.0.1:8097/api/training/compute", timeout=1):
                        pass
                    with urlopen("http://127.0.0.1:5197/api/training/so101/compute", timeout=1) as res:
                        if res.status == 200 and res.headers.get_content_type() == "application/json":
                            print("SO-101 training ready at", url, flush=True)
                            if not args.no_browser:
                                webbrowser.open(url)
                            opened = True
                except OSError:
                    pass
            time.sleep(.4)
        raise SystemExit("Training service stopped. Check that ports 5197 and 8097 are available.")
    except KeyboardInterrupt:
        pass
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
