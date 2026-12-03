# Notes for coding agents working on this repository

These notes are for any coding assistant (and any person) changing the code. The instructions for the agent
that *annotates* data with the server are in `docs/instructions.md`, not here.

## Layout
- `src/autonator/`: library modules without MCP: `store` (tasks, label layers, edits, undo), `datasets`
  (datasets, toolset versions, provenance stamps, releases), `render` (views), `shapes` (editable shapes),
  `models` (segmentation backends, imported lazily), `learn`, `finetune`.
- `src/autonator/server/`: the MCP layer. `core` holds the server object, state, the `tool` decorator, candidates
  and plane rendering; tools live in one module per topic (`tasks`, `segmentation`, `labels`, `drawing`,
  `learning`, `critics`, `recipes`, `datasets`); `web` is the read-only web view; `app` is the entry point.
- `src/autonator/preview/`: preview renderer, one module per data family.
- `docs/tools.md` is generated: run `python scripts/tool_reference.py` after changing any tool's name,
  signature or docstring (a test fails otherwise).

## Commands
- Tests: `uv run pytest` (or `PYTHONPATH=src python -m pytest -q`). Tests need no GPU and no model weights;
  tools that call a model are tested with the model function replaced (`monkeypatch` on `autonator.models`).
- Lint: `uv run ruff check .`
- Server: `uv run autonator-server --root <tasks folder>`

## Style
- Python 3.12, src layout, uv, ruff (line length 120), pytest. Plain, readable code: small functions,
  descriptive names, type hints, few layers. Comments explain why, not what.
- No new frameworks or dependencies without a clear need; model libraries stay optional extras and are
  imported where used.
- A tool's docstring is what the annotating agent reads: say what it does, every parameter's meaning and units,
  and what it returns. Keep tool names and signatures stable; they are the interface.
- The server knows no biology: no dataset- or tissue-specific code on `main` (that belongs on the `bozeklab` branch).
- No site-specific paths, host names or secrets in the code; use arguments or environment variables with
  documented defaults.
