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
  "server": {"version": "0.1.0", "commit": "69f0df4"},
  "instructions": "0.1.0",
  "annotator": {"model": "<model id>", "harness": "<harness name and version>"},
  "files": {"annotations/...": "<sha256>"}
}
```

Previews and reports print `<dataset name> v<N>` in every image title and heading, so a picture always says
which release it shows.

## Server and instruction file
Semantic version tags on this repository (`v0.1.0`, ...): a new tool or a new standard is a minor version, a
fix is a patch, a change that breaks a tool's arguments or a standard's layout is a major version (minor while
below 1.0). The instruction file carries the version of the repository it ships with.

## Feedback rounds
`<date>_<dataset name>_v<N>`: the date of the round and the release it reviewed (see feedback.md).
