#!/bin/bash
# The autonator MCP server as a Slurm job on one GPU node.
#   sbatch deploy/slurm/autonator-server.sbatch
# Adapt the #SBATCH lines to your cluster (partition name, GPU request, time limit) and set the variables below,
# or export them before sbatch (sbatch passes the environment on by default).
#SBATCH --job-name=autonator-server
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=autonator-server-%j.out
set -euo pipefail

# Where the checkout lives, the Python environment holding its dependencies (uv sync --extra sam), the tasks
# folder (task data, labels, logs and recipes persist here) and the folder where this job writes its node and
# port for scripts/mcp_tunnel.sh.
AUTONATOR_CODE=${AUTONATOR_CODE:-$HOME/autonator}
AUTONATOR_PYTHON=${AUTONATOR_PYTHON:-$AUTONATOR_CODE/.venv/bin/python}
AUTONATOR_ROOT=${AUTONATOR_ROOT:-$HOME/autonator-tasks}
AUTONATOR_STATE=${AUTONATOR_STATE:-$AUTONATOR_ROOT/_server}
AUTONATOR_PORT=${AUTONATOR_PORT:-8765}
# Optional: a model cache shared by jobs, and local model copies for nodes without internet access.
# export HF_HOME=/path/to/huggingface-cache
# export AUTONATOR_SAM2_MODEL=/path/to/sam2.1-hiera-large AUTONATOR_SAM3_MODEL=/path/to/sam3

mkdir -p "$AUTONATOR_STATE"
hostname > "$AUTONATOR_STATE/node"
echo "$AUTONATOR_PORT" > "$AUTONATOR_STATE/port"
cd "$AUTONATOR_CODE"
# 0.0.0.0: the tunnel reaches the node from the login host. The server has no authentication; the cluster's
# internal network must be trusted (see deploy/README.md).
exec "$AUTONATOR_PYTHON" -m autonator.server --root "$AUTONATOR_ROOT" --port "$AUTONATOR_PORT" --host 0.0.0.0
