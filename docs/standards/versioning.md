# Versioning standard

## Annotation releases
`<dataset name>/v<N>/`, N = 1, 2, ...; a release is never changed after it is made (a fix is a new release).
`<dataset name>/latest` points to the newest. Every release holds the output standard's files plus
`version.json`:

```json
{
  "dataset": "histo-miner",
  "version": 2,
  "parent": 1,
  "date": "2026-12-04",
  "changes": "rules from feedback: outline nuclei not cells; plasma cells only with their cues; artifacts flagged",
  "feedback": ["2026-12-03_histo-miner_v1"],
  "server": {"version": "0.3.0", "commit": "69f0df4"},
  "instructions": "0.3.0",
  "toolset": {"dataset": "histo-miner", "version": 4},
  "annotator": {"model": "<model id>", "harness": "<harness name and version>"},
  "files": {"annotations/...": "<sha256>"}
}
```

`toolset` names the server-side toolset that made the release: the dataset (as named on the server with
`dataset_create`) and the toolset version in force when the release was recorded. `release_record` writes this
field (and creates `version.json` if it is missing). The toolset itself, `_datasets/<dataset>/toolset_v<N>.json`
in the server's tasks folder, lists the server version and commit, the instruction-file version, the recipes and
code tools with a sha256 of each definition, the trained models with a sha256 of their weights, and the key
parameters; `toolset_diff` shows what changed between two versions.

Previews and reports print `<dataset name> v<N>` in every image title and heading, so a picture always says
which release it shows.

## Server and instruction file
Semantic version tags on this repository (`v0.1.0`, ...): a new tool or a new standard is a minor version, a
fix is a patch, a change that breaks a tool's arguments or a standard's layout is a major version (minor while
below 1.0). The instruction file carries the version of the repository it ships with.

## Toolsets
Per dataset the server keeps numbered toolsets v1, v2, ...; a toolset is never changed after it is cut (its file
is read-only). The agent cuts one with `toolset_cut` and a note; adding, changing or removing a recipe, code tool
or model of the dataset, changing its parameters, or upgrading the server makes the next stamped edit or export
cut one automatically with the note `auto: <what changed>`, so no edit or export is ever stamped with a toolset
that no longer describes the tools. Every edit record carries `{"dataset", "toolset", "tool"}` (and `"via"` when a
recipe called the tool); every label export carries the same, with the task, layer and newest edit, in
`<path>.provenance.json` (also in a zarr export's attributes, in each npz of `export_objects` and in the JSON of
`shape_save`). Tasks outside any dataset are stamped with `"dataset": null, "toolset": null`.

## Feedback rounds
`<date>_<dataset name>_v<N>`: the date of the round and the release it reviewed (see feedback.md).
