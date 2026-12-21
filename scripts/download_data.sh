#!/usr/bin/env bash
# Download TUM RGB-D sequences (CC BY 4.0) into data/.
# Usage: scripts/download_data.sh [sequence ...]   (default: freiburg1_desk freiburg1_xyz)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
seqs=("$@")
[ ${#seqs[@]} -eq 0 ] && seqs=(freiburg1_desk freiburg1_xyz)
for s in "${seqs[@]}"; do
  group=${s%%_*}
  name=rgbd_dataset_$s
  if [ ! -d "data/$name" ]; then
    curl -L --retry 5 -C - -o "data/$name.tgz" "https://cvg.cit.tum.de/rgbd/dataset/$group/$name.tgz"
    tar xzf "data/$name.tgz" -C data && rm "data/$name.tgz"
  fi
done
ls data
