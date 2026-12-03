#!/bin/bash
# The agent's entry point on a workstation: runs `python -m autonator_lab.histo_miner.cli` on the cluster (batch
# job) and fetches the files it writes.
#   scripts/histo-miner/toolkit.sh zoom SHEET 3 7 12   (see src/autonator_lab/histo_miner/cli.py for all commands)
# Site settings (lab defaults): AUTONATOR_HOST (ssh host of the cluster's login node, default lynk),
# AUTONATOR_LAB_ROOT (project folder there), AUTONATOR_LAB_CODE (this repository there, default $P/code),
# AUTONATOR_PYTHON (default $P/env/bin/python).
# Local JSON inputs (examples spec, prompts) are copied to the workspace first. Fetched files land in
# $AUTONATOR_LOCAL (default scratch/<workspace name>) and are printed as absolute paths.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
P=${AUTONATOR_LAB_ROOT:-/projects/ag-bozek/afatehi/autonator}
H=${AUTONATOR_HOST:-lynk}
CODE=${AUTONATOR_LAB_CODE:-$P/code}
PY=${AUTONATOR_PYTHON:-$P/env/bin/python}
RUN="PYTHONPATH=$CODE/src $PY -m autonator_lab.histo_miner.cli"
WS=${AUTONATOR_WS:-$P/runs/v3/ws}
LOCAL=${AUTONATOR_LOCAL:-$here/scratch/$(basename "$(dirname "$WS")")/$(basename "$WS")}
cmd=${1:?command}
args=()
for a in "$@"; do
  if [[ "$a" == *.json && -f "$a" ]]; then             # local input file -> workspace in/
    b="in/$(date +%s%N)_$(basename "$a")"
    ssh "$H" "mkdir -p $WS/in" && scp -q "$a" "$H:$WS/$b"
    a="$WS/$b"
  fi
  args+=("$(printf %q "$a")")
done
# Launch: sbatch -W on partition train (default; srun and the cpu partition are not available), or the old
# srun path with AUTONATOR_LAUNCH=srun. AUTONATOR_PARTITION overrides the partition.
res="-c 4 --mem 24G"
[[ "$cmd" == segment || "$cmd" == add ]] && res="--gres gpu:1 -c 8 --mem 48G"
[[ "$cmd" == sheets ]] && res="-c 4 --mem 48G"
if [[ "${AUTONATOR_LAUNCH:-sbatch}" == srun ]]; then
  part="-p cpu $res"
  [[ "$cmd" == segment || "$cmd" == add ]] && part="-p infer $res"
  out=$(ssh "$H" "AUTONATOR_WS=$WS srun -Q $part -t 120 -J autonator-$cmd env $RUN ${args[*]}") || { echo "$out"; exit 1; }
else
  out=$(ssh "$H" "mkdir -p $P/runs/logs; log=\$(mktemp -p $P/runs/logs autonator-$cmd.XXXXXXXX); \
    AUTONATOR_WS=$WS sbatch -W -Q -p ${AUTONATOR_PARTITION:-train} $res -t 120 -J autonator-$cmd -o \$log -e \$log.err \
      --wrap \"$RUN ${args[*]}\" >/dev/null; rc=\$?; cat \$log; grep -v Warn \$log.err >&2; rm -f \$log \$log.err; exit \$rc") \
    || { echo "$out"; exit 1; }
fi
files=()
while IFS= read -r line; do
  if [[ "$line" == FILE\ * ]]; then files+=("${line#FILE }"); else echo "$line"; fi
done <<< "$out"
if ((${#files[@]})); then
  mkdir -p "$LOCAL"
  printf '%s\n' "${files[@]}" | rsync -a --files-from=- "$H:$WS/" "$LOCAL/"
  for f in "${files[@]}"; do echo "$LOCAL/$f"; done
fi
