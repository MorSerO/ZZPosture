#!/usr/bin/env bash
# Run in WSL after `python pack.py`: send the label arrays to Drive pose69_max/data, then SUMS.json last.
# Colab setup checks every file against SUMS.json, so a partial upload is never used.
set -euo pipefail
cd "$(dirname "$0")"
RCLONE="${RCLONE:-$HOME/.local/bin/rclone}"
DATA="../Flash训练/work/data"
DEST="gdrive:pose69_max/data"
for f in build.json train.npz val.npz test.npz quality_train.npz quality_val.npz calibration_prob.npz calibration_set.npz; do
  "$RCLONE" copyto --checksum "$DATA/$f" "$DEST/$f"
done
"$RCLONE" copyto upload/SUMS.json "$DEST/SUMS.json"
"$RCLONE" lsl "$DEST"
