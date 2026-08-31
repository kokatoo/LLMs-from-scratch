#!/usr/bin/env bash
# Run the test suite with the project's venv python.
set -euo pipefail
cd "$(dirname "$0")"

.venv/bin/python -m pytest -q
