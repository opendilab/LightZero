#!/usr/bin/env bash
# Run one restartable experiment in the foreground under any service manager.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 RESULTS_DIRECTORY ARM [SEED]" >&2
    exit 2
fi
root=$(realpath -m -- "$1")
arm=$2
seed=${3:-0}
source_dir=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
py=${LIGHTZERO_PYTHON:-python}
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
cd "$source_dir"
"$py" -m zoo.atari.entry.mspacman.sweep prepare --root "$root" --arms "$arm" --seed "$seed"
exec "$py" -u zoo/atari/entry/mspacman/supervisor.py --job "$root/runs/$arm"
