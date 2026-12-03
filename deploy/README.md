# Running the server

The autonator server is one long-running process: an MCP server over streamable HTTP at `/mcp` and a read-only
web view at `/`, on the same port. It needs a GPU for the SAM-family models and fine-tuning; everything else
(views, editable shapes, labels, critic rounds, recipes) also runs on a CPU.

## Security first

The server has **no authentication**, and its tools read and write files with the permissions of the user
running it (task images, label imports and exports are paths on the server). Do not expose the port to an
untrusted network. By default it listens on 127.0.0.1 only; on a cluster node, listen on 0.0.0.0 only when the
cluster's internal network is trusted, and reach it from your machine through an SSH tunnel.

## Install

On the machine that will run the server, from a checkout of this repository:

```
uv sync --extra sam            # SAM 2.1 and SAM 3 through transformers (pulls torch)
uv sync --extra sam --extra cellpose --extra preview   # everything
```

The CUDA build of torch must match the node's driver; if the default wheel does not, add a
`[[tool.uv.index]]` for the matching PyTorch wheel index to your local configuration. SAM 3 is a gated model
on Hugging Face: accept its licence and log in (`hf auth login`) once, or point
`AUTONATOR_SAM3_MODEL` at a local copy. Models are downloaded on first use; set `HF_HOME` to a shared cache.

## Run directly

```
uv run autonator-server --root /path/to/tasks --port 8765
# or: python -m autonator.server --root /path/to/tasks --port 8765 [--host 0.0.0.0]
```

`--root` (or `AUTONATOR_ROOT`) is the tasks folder: one subfolder per task (labels, edits for undo, shapes,
critic rounds, trained models), `_recipes/` for saved recipes, `_datasets/` for datasets with their toolsets
and releases, and `_log/` for the activity log the web view shows. It persists across restarts; restart the
server on the same root to continue.

Toolsets record the server's git commit, read from the checkout the server runs from. When the code is copied
without `.git`, set `AUTONATOR_COMMIT` to the commit it was copied from; a deployment that gives the agent an
instruction file other than the one shipped with the server names its version in
`AUTONATOR_INSTRUCTIONS_VERSION` (default: the server's version).

To keep it running on a workstation, start it under any process supervisor you already use (a systemd user
service, `tmux`, `nohup`); no container is needed.

## Run on a Slurm cluster

1. Copy `deploy/slurm/autonator-server.sbatch`, adapt the `#SBATCH` lines (partition, GPU request, time limit) and
   the variables at the top (checkout, Python environment, tasks folder, state folder, port).
2. `sbatch deploy/slurm/autonator-server.sbatch`. The job writes the node name and port into the state folder.
3. On your own machine: `scripts/mcp_tunnel.sh <login host> <state folder>` forwards `localhost:<port>` to the
   node through the login host (compute nodes are usually not reachable directly).
4. Connect the harness to `http://localhost:<port>/mcp`; open `http://localhost:<port>/` for the web view.

Long annotation sessions need long jobs; trained models and all task state are on disk, so a job that ends can
be resubmitted on the same tasks folder.

## Connect a harness

Any MCP client that speaks streamable HTTP can use the server. Configure a server entry with type `http` (some
clients call it `streamable-http`) and URL `http://localhost:8765/mcp`, then load `docs/instructions.md` as
the agent's instructions for the annotation work. For a quick manual check without a harness:

```
python scripts/mcp_call.py --list
python scripts/mcp_call.py list_tasks
```
