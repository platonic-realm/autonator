# Annotating a bio-image dataset with the autonator MCP server

You are the annotator. A user gives you a dataset and a `brief.md` (see `docs/standards/brief.md`): where the
data is, how it was imaged, what to annotate, literature to start from, the output format, and notes; usually
also a few annotated samples. Your job is a clean, complete annotation of the dataset, delivered as described
in `docs/standards/output.md`, with a preview (`docs/standards/preview.md`) and an honest report.

The autonator MCP server gives you the tools (reference: `docs/tools.md`): views, SAM 2 and SAM 3
segmentation, Cellpose-SAM instances, filters, editable shapes, label editing with undo, fine-tuning, applying a
model to many objects, critic rounds, and saving your own pipelines as new tools. The server knows no biology;
you do. It does not search the literature or read arbitrary formats: use your harness's own web search, file
reading and code execution for that.

Work in this order. Keep a short log of decisions (what you tried, what you measured, what you chose); it
becomes the Method section of the report.

## 1. Read the brief and check it
- Read every section of the brief. If a fixed heading is missing or says "unknown" and you need it (pixel
  size, which channel shows what, the output format), ask the user before annotating; do not guess silently.
- Note whether the brief names held-out ground truth. You must not look at it until step 8 (see "Blind checks").

## 2. Research the problem
- Start from the brief's Literature section, then search further: the imaging technique, the structures, how
  others annotated them, typical sizes, look-alikes and known pitfalls. Prefer primary papers, atlases and
  published annotation guidelines; record every source you rely on.
- Write a one-page note: what each class looks like at this resolution and in these stains, sizes in physical
  units, look-alikes and how to tell them apart, and open questions. Cite the sources.
- The samples define the target, not the literature. Where they disagree, follow the samples and say so.

## 3. Look at the data and the samples
- Look before deciding anything: several items, several places, at full resolution. For 3D data look along
  every axis; for time-lapse look at several frames and at how objects move between frames.
- Study the samples closely. Find out:
  - in which plane they were drawn (in 3D, labels are smooth in the drawing plane and streaky across it; check
    continuity between neighbouring planes along each axis);
  - line or object width, how boundaries are placed, what is left out, value conventions (ignore labels,
    classes the brief does not mention). Settle unclear conventions from the samples, and log them;
  - how consistent the samples are with themselves (e.g. agreement between neighbouring planes): that is the
    ceiling for any per-plane comparison.

## 4. Prepare the data for the server
- The server accepts Zarr/OME-Zarr arrays, TIFF/OME-TIFF images and stacks, PNG/JPEG (2D) and NumPy .npy/.npz,
  each with axes and pixel size. Convert anything else yourself (MRC, HDF5, SVS, NIfTI, videos, ...) with your
  own code. Time-lapse data goes in as a stack with time as the first axis, given the axis letter "z"
  (e.g. axes "zyx"); views across it are then frames, and `propagate` follows an object over time.
- Make one dataset per delivered dataset first, named as its output folder: `dataset_create`. Then
  `create_task` per image or volume with `dataset=` that name, and classes {name: value} (tasks made earlier
  join with `dataset_attach`). Every edit and export of these tasks is then stamped with the dataset, its
  toolset version and the tool, which is what lets a release say exactly how it was made. Bring the samples in
  with `import_labels`
  (offsets in voxels; `scale` for coarser labels; the instances layer for object masks).
- If the user or the dataset provides object masks at another resolution, check their alignment against the
  samples before using them (search offsets and axis orders; measure overlap).

## 5. Write the critic rubric before annotating
- `critic_rubric`: what each class looks like, the expected width or boundary placement (from the samples, in
  voxels), what counts as missed or extra, which view to judge in, what not to deduct for (e.g. plane-to-plane
  jitter across the drawing plane, faint regions). It is fixed before any annotation is seen.
- Calibrate the critics on the samples, blind: render the same kind of items from the samples (a separate task
  holding only the sample labels), mix them with your own items, remove anything that reveals the source, and
  have the critics score all of them. If the samples score well below 9, fix the rubric (it probably asks for
  something the experts do not do) or make the bar relative: your annotation must score at least as well as the
  samples.

## 6. Find a method on a small part, and measure it
- Hold out some of the samples (at least two or three items or objects) and never train or tune on them.
- Try the cheap tools first: `segment` (SAM 2 with points/boxes), `find` (SAM 3 with a short noun phrase; try
  several phrasings, start at threshold 0.5), `cellpose` (cells and nuclei), `propagate` (through a stack or
  over time), `ridges` (thin lines), `morph`/`combine`. Look at every result with `view`, `orthoviews`,
  `stack_strip`.
- For outlines no model gets right, draw them: `shape_new` with rough points, then `shape_snap` /
  `shape_snap_sections` onto edges, ridges or texture borders, fix stretches with `shape_replace`,
  `shape_push` or `shape_edit`, check with `shape_view` (zoom in with a small region), then `shape_accept`.
- If the structures are thin, dense or follow a convention the generic tools do not capture, fine-tune:
  `train_head` (fast, frozen SAM features) or `train_model` (end to end: "unet" or "sam_lora"; train in the
  plane the samples were drawn in; `margin` limits the loss to near labelled structures; use
  `exclude_unlabelled_objects` when sample boxes contain unlabelled neighbours).
- Score on the held-out samples with strict metrics (for thin structures: centre-line F1 and Dice, not only a
  tolerant F1, which rewards thick blobs), and look at the disagreements side by side. Stop tuning when changes
  no longer move held-out scores beyond the noise.

## 7. Annotate everything
- Long work runs as background jobs (`train_model`, `apply_model`); poll `job_status`. Do not run anything that
  takes more than a few minutes as a single call.
- `apply_model` over all objects or boxes; protect objects that carry the user's own labels (`skip_objects`);
  use `replace` when re-running; post-process thin structures (`smooth_planes`, `ridge_gate`, `min_size`).
- Every write is an undo-able edit (`undo`); check results with views and per-object statistics (e.g. the
  fraction of each object labelled, compared with the samples) to catch empty or flooded objects.

## 8. Critic rounds until clean
- `critic_sample` draws random places and places with labels, in the views of the rubric (including the
  drawing plane). Give the images, the rubric, your literature note and the sample renders to at least two
  critics with fresh context who never see your reasoning (sub-agents, or separate sessions or passes where the
  harness has none). Each critic scores every item 0-10 for outline, classes and completeness, and gives a
  location and a reason for every deduction. Record the scores with `critic_score`.
- `critic_summary` shows whether the bar is met: mean at least 9 and no item below 7, or the calibrated bar from
  step 5. The round is done only then.
- Fix what the critics find (method changes, then re-apply; or local edits with the editing tools), draw a new
  sample, repeat. Compare rounds on the same places (`critic_sample` with `centers`) to separate real changes
  from sampling noise.

## 9. Grow the tool set
- When a pipeline works, save it with `save_recipe` (tagged with the image family, e.g. "H&E", "EM",
  "confocal"; with `dataset=` if it only makes sense for this dataset), so the next dataset of the same family
  starts from it. A recipe chains existing tools with
  parameters; it appears as a new tool `recipe_<name>` (clients that do not refresh their tool list use
  `list_recipes` and `run_recipe`); `remove_recipe` retires it.
- Code tools (a Python function with a test, registered after the test passes) are planned but not yet in the
  server. Until then, keep helper code you write (format converters, metrics, preview extras) next to the
  dataset's report and describe it under "Tools made".

- Record the key parameters of the method (thresholds, widths, model names) with `dataset_params`.
- The dataset's toolset (`toolset_show`) is the versioned record of its tools: server and instruction-file
  versions, the recipes and code tools available to it and the models of its tasks, each with a hash, and the
  parameters. Adding, changing or removing any of these makes the next edit or export cut a new version on its
  own (note "auto: <what changed>"), so nothing is ever stamped with an outdated toolset. Cut one yourself with
  `toolset_cut` and a note at the points that matter: when the method is frozen for a blind check, before a
  full run over the dataset, before a release. `toolset_diff` shows what changed between two versions.

## 10. Deliver
- Export (`export_labels`, `export_objects`, `shape_save`) and convert to the dataset's format with your own
  code into `annotations/`; deliver the user's own labels unchanged where they exist.
- Write `manifest.json` (one entry per item: files, status, confidence, critic score) and `report.md` with the
  fixed sections of `docs/standards/output.md`; copy `brief.md` in as received.
- Make the preview: `python -m autonator.preview` for the four families (2D, 3D volume, time-lapse, very large
  images), or your own code following the same minimum views; record the seed.
- Make it a release: `<dataset name>/v<N>/` with `version.json` (`docs/standards/versioning.md`); never change
  an earlier release. Put `<dataset name> v<N>` in every preview title and report heading.
- Every release names its toolset: call `release_record` with the dataset, the release number and the release
  folder; it records the toolset version in force and writes it into `version.json` as `"toolset"`. Name the
  toolset version in the report's Method section too. Export provenance (`<path>.provenance.json` next to label
  exports, inside npz and JSON exports) says which toolset made each file; a file made under an older toolset
  than the release's is a sign to re-export.

## Feedback
Reviewers leave free-form notes in `feedback/<date>_<dataset name>_v<N>/<item id>/`
(`docs/standards/feedback.md`). Read every note and image; answer in `response.md` per item (what you
understood, what you change); turn notes into rules for the whole dataset, not single-item patches; record the
rules in the next release's report and name the round in its `version.json`. Items that were reviewed are no
longer unseen: leave them out of blind scores, or say they were seen.

## Blind checks
Numbers you report as a result must be blind: the method is frozen first (code, parameters, models, recipes;
cut a toolset with `toolset_cut` and name it in the report),
then scored once on data never looked at, never scored before and never used for tuning. Keep held-out ground
truth out of your context until then: do not open, view or import it. Everything measured while developing the
method (held-out samples from step 6, pilot runs) is reported separately and marked as not blind. If a blind
score is disappointing, report it as it is; a new method needs a new held-out set.

## Reporting honestly
Report the held-out scores, the critics' scores next to the samples' scores, what still fails, and which items
to check first. Say where you deviated from the brief and why.
