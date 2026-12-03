# Output standard: one folder per dataset

The annotating agent delivers one folder per dataset, named after the dataset (its own published name where it
has one, e.g. `histo-miner`), holding one immutable folder per release:

```
<dataset name>/
  latest -> v<N>    the newest release
  v<N>/             one immutable release (see versioning.md); inside it:
  brief.md          the brief as received (unchanged)
  annotations/      the annotations, in the dataset's own format (as the samples, or as the brief's Output asks)
  preview/          a random sample drawn for checking by eye (see preview.md), with index.html and the seed
  report.md         how the annotations were made, and how good they are
  manifest.json     one entry per annotated item
  version.json      the release record (see versioning.md), naming the toolset that made the release
```

Originals are referenced by path, not copied, unless the user asks for a copy. Nothing in `annotations/`
depends on the server: the agent converts the server's label exports into the dataset's format itself.

## version.json

As in versioning.md; the `toolset` field says which server-side toolset made the release, so its tools (recipes,
models, parameters, with hashes) can be looked up and diffed:

```json
{
  "dataset": "glomeruli-3d",
  "version": 2,
  "parent": 1,
  "toolset": {"dataset": "glomeruli-3d", "version": 5}
}
```

`release_record` writes the `toolset` field. The report's Method section names the same toolset version.

## annotations/

The same layout, file names, file format, label values and coordinate conventions as the annotated samples
(or as the brief's Output section asks). Where the user's own labels exist for an item, they are delivered
unchanged, and the manifest says so.

## manifest.json

```json
{
  "dataset": "glomeruli-3d",
  "brief": "brief.md",
  "created": "2026-12-03",
  "classes": {"GBM": 1},
  "items": [
    {
      "item": "sample_017",
      "source": ["/data/glomeruli/raw/sample_017.tif"],
      "annotations": ["annotations/sample_017.tif"],
      "status": "automatic",
      "confidence": 0.82,
      "critic_score": 9.1,
      "notes": "lower third dim; outline there less certain"
    }
  ]
}
```

| field | meaning |
|---|---|
| `dataset`, `brief`, `created` | name, the brief's path inside the folder, date of delivery |
| `classes` | class name -> label value used in `annotations/` (omit for pure instance or track labels) |
| `items[].item` | the item's name, as in the dataset |
| `items[].source` | path(s) of the original data the annotation belongs to |
| `items[].annotations` | file(s) in `annotations/`, relative to the dataset folder |
| `items[].status` | `automatic` (made by the agent), `edited` (agent-corrected after critics or review), `user` (the user's own labels, delivered unchanged), `skipped` (not annotated; say why in `notes`) |
| `items[].confidence` | 0..1, the agent's own estimate (e.g. from model probabilities or agreement between methods); `null` if none |
| `items[].critic_score` | mean critic score (0..10) of this item if it was in a critic sample, else `null` |
| `items[].notes` | free text: known problems of this item |

## report.md

Sections, in this order:

1. **Task**: the dataset and what was annotated, in one paragraph.
2. **Definition used**: what each class is, as settled from the brief, the literature (with references) and the
   samples; conventions taken from the samples (boundary placement, line width, what is left out).
3. **Method**: the tools and parameters that made the annotations, models trained (on what, how long),
   post-processing, and the toolset version (as in `version.json`); enough to repeat it.
4. **Tools made**: recipes and other tools created for this dataset, what each does, where it is saved.
5. **Critic scores**: the rubric, the rounds (sample size, mean, lowest item, bar met or not), the main
   deductions and what was done about them; scores of the user's samples under the same rubric if calibrated.
6. **Comparison with ground truth**: metrics against held-out labels, if any exist, with how they were held out;
   say clearly which numbers are blind (frozen method, scored once on data never looked at) and which are not.
7. **Known weaknesses**: where the annotations are wrong or uncertain, and which items to check first.
