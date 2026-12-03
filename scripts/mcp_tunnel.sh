#!/bin/bash
# Forward localhost:PORT to the cluster node running the autonator server, through an SSH login host.
#   scripts/mcp_tunnel.sh LOGIN_HOST STATE_DIR [LOCAL_PORT]
# LOGIN_HOST: an ssh destination (host or ~/.ssh/config alias) that can reach the compute nodes.
# STATE_DIR: the folder on the cluster where deploy/slurm/autonator-server.sbatch wrote `node` and `port`.
# LOCAL_PORT: default the server's port. Runs in the background; an older tunnel on the same port is replaced.
set -euo pipefail
if [ $# -lt 2 ]; then
    sed -n '2,6p' "$0"
    exit 1
fi
login=$1
state=$2
node=$(ssh "$login" cat "$state/node")
port=$(ssh "$login" cat "$state/port")
local_port=${3:-$port}
pkill -f -- "-L $local_port:" 2>/dev/null || true
ssh -f -N -o ExitOnForwardFailure=yes -L "$local_port:$node:$port" "$login" </dev/null >/dev/null 2>&1
echo "MCP: http://localhost:$local_port/mcp   web view: http://localhost:$local_port/"
