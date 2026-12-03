#!/bin/bash
# The agent's own cornea examples on naive eyes: SAM 2 prompts -> close -> fill holes -> largest -> accept -> view.
#   cornea_agent_label.sh PLANE 'POS_JSON' 'NEG_JSON'      (points [[row, col], ...] at 1/16 scale)
set -euo pipefail
cd "$(dirname "$0")/../.."
z=$1; pos=$2; neg=$3; reg=${4:-[0,0,589,627]}
pts=$(python3 -c "import json,sys; p=json.loads(sys.argv[1]); n=json.loads(sys.argv[2]); print(json.dumps({'pts':p+n,'lab':[1]*len(p)+[0]*len(n)}))" "$pos" "$neg")
P=$(echo "$pts" | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['pts']))")
Lb=$(echo "$pts" | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['lab']))")
c=$(python3 scripts/mcp_call.py segment "{\"task\":\"cornea16b\",\"axis\":\"z\",\"index\":$z,\"region\":$reg,\"points\":$P,\"point_labels\":$Lb,\"n_candidates\":1}" | grep -o "candidate [0-9]*" | head -1 | cut -d' ' -f2)
c=$(python3 scripts/mcp_call.py morph "{\"task\":\"cornea16b\",\"candidate\":$c,\"op\":\"close\",\"radius\":6}" | grep -o "candidate [0-9]*" | cut -d' ' -f2)
c=$(python3 scripts/mcp_call.py morph "{\"task\":\"cornea16b\",\"candidate\":$c,\"op\":\"fill_holes\"}" | grep -o "candidate [0-9]*" | cut -d' ' -f2)
c=$(python3 scripts/mcp_call.py morph "{\"task\":\"cornea16b\",\"candidate\":$c,\"op\":\"largest\"}" | grep -o "candidate [0-9]*" | cut -d' ' -f2)
python3 scripts/mcp_call.py accept "{\"task\":\"cornea16b\",\"candidate\":$c,\"class_name\":\"cornea\"}"
