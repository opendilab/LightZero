#!/usr/bin/env bash
# From the repository root, run bash tools/format.sh <path> [--test].
set -e

if [[ $# -eq 0 ]]; then
  echo 'Usage: bash tools/format.sh <path> [--test]' >&2
  exit 2
fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
YAPF_VERSION="$(yapf --version)"
if [[ "$YAPF_VERSION" != "yapf 0.29.0" ]]; then
  echo "YAPF 0.29.0 is required. Found $YAPF_VERSION." >&2
  exit 1
fi

yapf --in-place --recursive -p --verbose --style "$REPO_ROOT/.style.yapf" -- "$1"

if [[ "${2:-}" == '--test' ]]; then
  if ! git -C "$REPO_ROOT" diff --quiet; then
    echo 'Code style check failed. Run bash tools/format.sh <path> and commit the formatted files.' >&2
    exit 1
  fi
  echo 'Code style test passed!'
fi
