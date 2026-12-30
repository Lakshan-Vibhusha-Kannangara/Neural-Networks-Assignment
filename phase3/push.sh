#!/bin/sh
# Usage: ./push.sh davis|co3d   (adds run_phase3.py to that job's folder and starts it)
set -e
cd "$(dirname "$0")"
build=$(mktemp -d)
cp "$1/kernel-metadata.json" run_phase3.py "$build/"
kaggle kernels push -p "$build" --accelerator NvidiaTeslaT4 -t "${TIMEOUT:-43000}"
rm -r "$build"
