"""Run the same checks locally and in CI. Does not submit or upload results."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = {
    **os.environ,
    "PYTHONPATH": str(ROOT / "src"),
    "PYTHONDONTWRITEBYTECODE": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}
for args in (
    ["-m", "unittest", "discover", "-s", "tests", "-v"],
    ["-m", "initlab.analyze", "--check"],
    ["-m", "initlab.sensitivity", "--check"],
    ["scripts/figure.py", "--check"],
    ["scripts/build_page.py", "--check"],
):
    print("+ python", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)
