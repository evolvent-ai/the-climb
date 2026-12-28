#!/bin/bash
set -euo pipefail

# Install the qualified reference's complete method payload into a fresh APP.
reference_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/L3" && pwd)"
(
    cd -- "$reference_dir/source"
    sha256sum --check --strict ../SHA256SUMS
)
cp -a "$reference_dir/source/." /app/
# Map the archived entry name to the current public interface.
mv /app/OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/task_tuner.py \
   /app/OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/flow_tuner.py
