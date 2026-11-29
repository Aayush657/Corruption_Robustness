#!/usr/bin/env bash
# One command: reproduce the main result table, every other table and every figure from the
# committed per-image predictions (CPU only; no images, weights or GPU needed).
#   bash run_all.sh            (uses `python`; set PYTHON=/path/to/python to choose another)
# Output: results/tables/, results/summary.json, results/graphs/, and the log logs/reproduce_log.txt
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
"${PYTHON:-python}" reproduce.py 2>&1 | tee logs/reproduce_log.txt
