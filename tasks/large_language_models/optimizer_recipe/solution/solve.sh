#!/bin/bash
# Install the canonical L3 source and declaration; the verifier trains afresh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cp "$HERE/L3/optimizer.py" /app/climb/optimizer.py
# JSON is valid YAML and preserves the exact signed numeric declaration.
cp "$HERE/L3/recipe.json" /app/config.yaml
echo "[oracle] L3 source and config.yaml installed"
