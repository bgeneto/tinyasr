#!/usr/bin/env bash
# Runs the unit tests and then the integration tests, which start Compose stacks of their own.
# Arguments are passed on to pytest, e.g. scripts/test.sh -m "not slow" or scripts/test.sh tests/unit
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
venv=tests/.cache/venv
requirements=tests/requirements.txt

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "Python 3.10 or newer is required" >&2
    exit 2
fi
if [[ ! -x $venv/bin/pip ]]; then
    python3 -m venv --clear "$venv"
fi
# The copy records what is installed; it is only written after a successful installation.
if ! cmp -s "$requirements" "$venv/installed.txt"; then
    "$venv/bin/python" -m pip install --quiet --disable-pip-version-check -r "$requirements"
    cp "$requirements" "$venv/installed.txt"
fi

exec "$venv/bin/python" -m pytest "$@"
