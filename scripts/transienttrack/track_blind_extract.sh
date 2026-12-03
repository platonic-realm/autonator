#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=6:00:00
# Extract only the images (NNN/images/*) of the given videos from one TransientTrack archive into data/tracking/raw.
# No annotation members (ctc_files, motm) are extracted. Usage (lab default log folder):
#   sbatch -p train -J trk-x -o $AUTONATOR_LAB_ROOT/runs/logs/%x-%j.out track_blind_extract.sh <archive> <video>...
set -euo pipefail
arc=$1; shift
dest=${AUTONATOR_LAB_ROOT:-/projects/ag-bozek/afatehi/autonator}/data/tracking/raw
mkdir -p "$dest"
pats=()
for v in "$@"; do pats+=("$v/images/*"); done
tar xzf "$arc" -C "$dest" --wildcards "${pats[@]}"
for v in "$@"; do echo "$v $(ls "$dest/$v/images" | wc -l) images"; done
