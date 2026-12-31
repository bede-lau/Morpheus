"""Exercise the gate in a tiny checkout without recursively running the real suite."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/check-dense-perception.py"
CASES = runpy.run_path(str(SCRIPT))["CASES"]


@pytest.mark.parametrize(
    "outcome, status, evidence",
    [
        ("pass", 0, "passed"),
        ("assert False", 1, "1 failed"),
        ("pytest.skip('optional')", 1, "Required smoke checks did not pass"),
        ("pytest.xfail('pending')", 1, "Required smoke checks did not pass"),
        (None, 4, "not found"),
    ],
)
def test_gate_requires_every_parameter(tmp_path, outcome, status, evidence):
    checkout = tmp_path / "candidate"
    (checkout / "scripts").mkdir(parents=True)
    (checkout / "tests").mkdir()
    script = shutil.copy(SCRIPT, checkout / "scripts")
    for node in CASES:
        path, function = node.split("::")
        with (checkout / path).open("a") as module:
            if node != CASES[0]:
                module.write(f"def {function}(): pass\n")
            elif outcome is not None:
                module.write(
                    "import pytest\n"
                    "@pytest.mark.parametrize('second', [False, True])\n"
                    f"def {function}(second):\n"
                    f"    if second: {outcome}\n"
                )

    # A developer's shell options must not turn a run into collection only.
    result = subprocess.run(
        [sys.executable, script],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_ADDOPTS": "--collect-only"},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    log = result.stdout + result.stderr
    assert result.returncode == status, log
    assert evidence in log, log
