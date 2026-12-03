# Design

## Goal
A user starts an annotation round by giving: (1) an explanation of the imaging technique, (2) an explanation of
what is imaged, with a few examples, (3) a dataset of raw samples (together: the brief, `standards/brief.md`).
An LLM agent researches the literature and the web, uses vision to understand the problem, annotates through
the MCP server, checks the result, and iterates until the dataset is cleanly annotated. Deliverables of this
repository: the MCP server and an instruction file (`instructions.md`) that the agent's harness loads.

## Decisions
- **Data types grow by family.** Support is added when a dataset needs it, but always for the whole image
  family, not one dataset: e.g. H&E as a family regardless of tissue; electron microscopy as a family regardless
  of organelle; confocal volumes; widefield time-lapse.
- **The server knows no biology.** Classes, label values and their meaning are defined per task by the
  annotating agent (from the user's brief and the literature); the server stores and renders whatever classes
  it is given. Questions like "what does label 3 mean" are the agent's to settle, not the server's.
- **2D and 3D.** Volumes are first-class: views along any axis, prompts and propagation through slices.
  Time-lapse data is handled as a stack with time as the first axis.
- **Where it runs.** The server runs on a GPU machine (on a cluster, as a batch job on a GPU node) and speaks
  MCP over streamable HTTP. The harness reaches it over HTTP, through an SSH tunnel when compute nodes are not
  reachable directly (`deploy/README.md`).
- **Tools.** SAM 2.1 (prompts and video propagation) and SAM 3 (text prompts) through transformers,
  Cellpose-SAM for cell and nucleus instances, classic filters (ridges, morphology), editable shapes snapped to
  image features, label editing with undo, reference views (planes, orthogonal views, strips, grids), fine-tuning
  (a head on frozen SAM features; end-to-end LoRA on the SAM encoder or a small U-Net) and applying trained
  models to many objects.
- **Meta project.** The product is the instructions and the server that some target harness and model use to
  annotate. Everything the annotating agent does (research, critics, iteration) is written into the instruction
  file for that agent. The instruction file is independent of harness and model.
- **Quality bar.** The instruction file tells the annotating agent to run critics (sub-agents, or separate
  passes where the harness has none) that judge the annotations against the literature and by looking at them,
  and score them out of 10; an annotation round is done when the critics rank it 9/10.
- **Formats.** One workspace (task) per image or volume. Images are read in place, never changed: Zarr/OME-Zarr
  arrays, TIFF/OME-TIFF images and stacks, PNG/JPEG for 2D, NumPy .npy/.npz, each with axes and pixel size.
  Annotations are label arrays (semantic and instance) in a Zarr store per task, plus an object table. The
  annotating agent reads whatever the user's data is with its own code and hands it to the server in one of the
  accepted formats; it delivers labels in the user's format, converting the server's exports itself.
- **Critic scoring.** (1) Before annotating, the agent writes a rubric for the round from the literature and the
  user's examples (class appearance, correct boundary, what counts as missed or extra); fixed before any
  annotation is seen. (2) Per critic round the server draws a sample: random items and labelled places, each
  shown as the raw image next to the overlay; the views are configurable per task (XY always, XZ and YZ
  optional). (3) Each item is scored out of 10 (outlines, classes, completeness); round score = mean; done when
  the mean is at least 9 and no item is below 7. (4) At least two critics, fresh context, given rubric,
  literature notes and samples, never the annotator's reasoning. (5) Every deduction comes with a location and a
  reason; the annotator fixes them; the next round draws a new sample. The server stores rubrics, samples,
  scores and reasons; the web view shows the score history.
- **Web view (read-only).** Tasks with critic scores over rounds; an image viewer (2D and 3D, any axis, overlays
  per layer); the activity log (every tool call, arguments, returned images, duration; filters by dataset,
  toolset and tool); datasets with their toolset versions (each with the diff to the previous), releases (with
  the toolset that made each) and tasks; critic samples with scores and reasons. No editing in the browser.
- **Tools the agent adds.** The server's tool list changes at run time (MCP `tools/list_changed`).
  (1) Recipes (implemented): named compositions of existing tools with parameters and defaults, saved as JSON
  when the agent has found a working pipeline, registered as real tools; they can only call existing tools.
  (2) Code tools (planned): a Python function with docstring and a test on a small sample, registered only after
  the test passes in a separate process; the code is stored for review and versioning. Both persist, load at
  startup and are tagged with the image family; `remove_*` retires them. Fallback for clients that do not
  refresh their tool list: `list_recipes` and `run_recipe`.
- **Datasets and toolset versions.** The server knows datasets: named groups of tasks (a task belongs to at most
  one; tasks outside any dataset keep working, stamped with dataset null). Per dataset it keeps numbered,
  immutable toolsets: server version and git commit, instruction-file version, the recipes and code tools
  available to the dataset (its own and those of no dataset) with a sha256 of each definition, the models
  trained in its tasks with a sha256 of their weights, and key parameters the agent records. `toolset_cut`
  snapshots the state; when it differs from the newest toolset, the next stamped edit or export cuts a version
  automatically with the note "auto: <what changed>" (chosen over refusing the edit, so nothing is ever
  unstamped and the agent is never blocked). Every edit record, accepted candidate (with the tool that made
  it), shape accept, import and export carries {dataset, toolset, tool}; exports write a
  `<path>.provenance.json` sidecar or embed it where the format allows. `release_record` registers a delivered
  release with its toolset and writes the toolset into the release's `version.json`. Stored under
  `<tasks folder>/_datasets/<name>/` (`dataset.json`, `toolset_v<N>.json`, `releases.json`); code tools,
  once implemented, are saved as JSON definitions in `<tasks folder>/_code_tools/` like recipes, and are part
  of toolsets from then on.
- **Input, output and preview standards.** A fixed brief (`standards/brief.md`), one output folder per dataset
  with annotations in the dataset's format, a manifest and a report (`standards/output.md`), and a seeded random
  preview with fixed minimum views per data family (`standards/preview.md`).
- **Two published versions.** `main` (raw): the generic server, the instruction file, the standards and the
  preview renderer, without dataset-specific parts. `bozeklab`: the same plus the dataset tools (recipes, code
  tools, family notes, per-dataset briefs and reports) built while annotating a lab's datasets.

## Layout of the server
`src/autonator/` holds the parts that do not depend on MCP: `store` (tasks, label layers, edits and undo),
`datasets` (datasets, toolsets, provenance stamps, releases),
`render` (views), `shapes` (editable shapes), `models` (segmentation backends), `learn` and `finetune`
(training). `src/autonator/server/` is the MCP layer: `core` (server object, state, logging, candidates, plane
rendering) and one module per topic of tools (`tasks`, `segmentation`, `labels`, `drawing`, `learning`,
`critics`, `recipes`, `datasets`) plus `web`. `src/autonator/preview/` is the preview renderer.

## Open
- Code tools (see above).
- Authentication for deployments beyond a trusted network.
