"""
Runs unit tests inside the image: test_api.py and test_gpu.py need the upstream package, test_engine.py the Python
version there.
"""

import importlib.util
from pathlib import Path

from harness import IMAGE, ROOT, run

# pytest and what it needs, all pure Python, so the installed copies also work with the image's Python
PACKAGES = ["pytest", "_pytest", "pluggy", "iniconfig", "packaging", "pygments"]


def test_units_in_the_image(stack):  # the stack has built the image
    mounts = []
    for name in PACKAGES:
        directory = Path(importlib.util.find_spec(name).origin).parent
        mounts += ["-v", f"{directory}:/pytest/{name}:ro"]
    # A single module that pytest installs next to its package
    mounts += ["-v", f"{importlib.util.find_spec('py').origin}:/pytest/py.py:ro"]
    result = run(
        [
            "docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--user", "10001:10001",
            *mounts, "-v", f"{ROOT / 'tests/unit'}:/repo/tests/unit:ro",
            "-e", "PYTHONPATH=/pytest:/app", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "XDG_CACHE_HOME=/tmp",
            "--entrypoint", "/app/.venv/bin/python", IMAGE,
            "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir=/repo",
            "/repo/tests/unit/test_api.py", "/repo/tests/unit/test_engine.py", "/repo/tests/unit/test_gpu.py",
            "/repo/tests/unit/test_ptbr.py", "/repo/tests/unit/test_worker.py",
        ],
        check=False,
    )  # fmt: skip
    output = result.stdout.decode(errors="replace")
    assert result.returncode == 0, output[-4000:] + result.stderr.decode(errors="replace")[-2000:]
    assert " passed" in output and "skipped" not in output, output[-1000:]
