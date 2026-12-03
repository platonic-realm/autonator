# autonator

autonator lets an LLM agent annotate bio-images without a human in the loop. It is an MCP tool server (views of
2D images and 3D volumes, SAM 2.1 and SAM 3 segmentation, Cellpose-SAM instances, editable outlines snapped to
image features, label editing with undo, fine-tuning on the user's examples, critic rounds, and recipes the
agent saves as new tools) plus an instruction file that tells the agent how to work: read the user's brief,
research the literature, study the examples, find and measure a method, annotate everything, let independent
critics score the result until it is clean, and deliver annotations in the dataset's own format with a preview
and a report. The server knows no biology and depends on no particular model or harness; any agent that speaks
MCP over streamable HTTP can use it.

Status: research software, under active development. Licence: BSD-3-Clause ([LICENSE](LICENSE)).

## Install

With [uv](https://docs.astral.sh/uv/), from a checkout:

```
uv sync                                   # the server without models (views, shapes, labels, critics, recipes)
uv sync --extra sam                       # + SAM 2.1 / SAM 3 and fine-tuning (torch, transformers); needs a GPU
uv sync --extra sam --extra cellpose --extra preview --extra dev   # everything, with test tools
```

Python 3.12 or newer. SAM 3 is a gated model on Hugging Face: accept its licence and log in once, or point
`AUTONATOR_SAM3_MODEL` at a local copy (likewise `AUTONATOR_SAM2_MODEL`).

## Run

```
uv run autonator-server --root /path/to/tasks --port 8765
```

MCP endpoint: `http://localhost:8765/mcp`; web view (tasks, critic scores, an image viewer, the activity log):
`http://localhost:8765/`. The tasks folder holds everything the server writes and persists across restarts.
The server has no authentication and its tools read and write files: keep it on localhost or a trusted
network. Running it on a GPU node of a Slurm cluster and reaching it through an SSH tunnel:
[deploy/README.md](deploy/README.md).

## Connect a harness

Add an MCP server of type streamable HTTP with the URL `http://localhost:8765/mcp` to the agent's harness, and
give the agent [docs/instructions.md](docs/instructions.md) as its instructions for the work. Every tool is
described in [docs/tools.md](docs/tools.md). For a quick check without a harness:
`python scripts/mcp_call.py --list` (set `AUTONATOR_MCP_URL` for another address).

## Standards

- **Input: `brief.md`** per dataset, with fixed headings: Data (raw path, any format; annotated samples,
  optional but preferred), Imaging (modality, channels or stains, pixel size, 2D/3D/time), What to annotate,
  Literature (DOIs, links, papers), Output (format wanted; default as the samples), Notes.
  [docs/standards/brief.md](docs/standards/brief.md)
- **Output: one folder per dataset**: `annotations/` in the dataset's own format, `preview/`, `report.md`
  (definition used, method, tools made, critic scores, comparison with ground truth, known weaknesses),
  `manifest.json` (item -> files, status, confidence, critic score) and `brief.md` as received. Originals are
  referenced by path. [docs/standards/output.md](docs/standards/output.md)
- **Preview**: a seeded random sample with fixed minimum views per data family (2D; 3D volume; time-lapse; very
  large images), drawn by `python -m autonator.preview`. [docs/standards/preview.md](docs/standards/preview.md)
- **Versions**: each delivery is an immutable release `<dataset name>/v<N>/` with `version.json` (parent,
  changes, feedback used, server and instruction versions, annotating model, checksums); the server is tagged
  with semantic versions. [docs/standards/versioning.md](docs/standards/versioning.md)
- **Toolsets**: tasks are grouped into datasets; per dataset the server keeps numbered, immutable toolsets
  (versions, recipes, models and parameters, with hashes), stamps every edit and export with dataset, toolset
  and tool, and `release_record` writes the toolset into each release's `version.json`.
- **Feedback**: free-form notes in `feedback/<date>_<dataset name>_v<N>/<item id>/`; the agent answers in
  `response.md` and turns notes into dataset-wide rules. [docs/standards/feedback.md](docs/standards/feedback.md)

## Repository layout

```
src/autonator/            store (tasks, labels, undo), datasets (toolsets, provenance), render (views), shapes,
                          models (segmentation backends), learn and finetune (training)
src/autonator/server/     the MCP server: core, one module per group of tools, web view
src/autonator/preview/    preview renderer per data family
docs/                     instructions.md (for the annotating agent), tools.md (tool reference), design.md,
                          standards/ (brief, output, preview, feedback, versioning)
deploy/                   running the server, Slurm batch script
scripts/                  mcp_call.py (a minimal client), mcp_tunnel.sh, tool_reference.py
tests/                    pytest; no GPU or model weights needed
```

## Development

```
uv run pytest
uv run ruff check .
python scripts/tool_reference.py      # after changing a tool's signature or docstring
```

## Branches

- `main`: the raw server: generic tools, the instruction file, the standards, the preview renderer and tests,
  with nothing specific to any dataset.
- `bozeklab`: `main` plus what was built while annotating the Bozek lab's datasets (corneal flatmounts, glomerular basement
  membrane, mitochondrial cristae, cell tracking, H&E nuclei and tumour regions): dataset tools, recipes, briefs
  and reports, and the paper. Data, models and results are not in git.

On this branch (`bozeklab`): per-dataset pipelines in `scripts/<dataset name>/`, the Histo-Miner toolkit in
`src/autonator_lab/histo_miner/`, the lab's data locations in `src/autonator_lab/paths.py`, and per-dataset
briefs, reports and protocols in [docs/datasets/](docs/datasets/README.md).
