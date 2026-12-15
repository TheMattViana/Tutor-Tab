#!/usr/bin/env bash
# Claude Code cloud environment setup script.
# Set in: cloud environment settings -> Setup script -> `bash scripts/cloud_setup.sh`
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet -r requirements-cloud.txt
python3 -m pip install --quiet -e .
echo "cloud setup complete"
