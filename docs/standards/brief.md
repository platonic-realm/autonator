# Input standard: `brief.md`

Every dataset handed to the annotating agent comes with one `brief.md`. The headings below are fixed (copy this
file and keep them, in this order); the text under each is free. Write what you know; leave a heading with
"unknown" rather than deleting it. The agent asks about anything it cannot settle from the brief, the
literature and the data.

---

```markdown
# Brief: <dataset name>

## Data
Where the raw data is (a path the agent can read; any format, e.g. TIFF stacks, OME-Zarr, SVS slides, MRC,
HDF5, videos as image sequences), how many items, how they are named.
Annotated samples (optional but strongly preferred): where they are, how many, and who made them. Samples
define the target better than any description: format, conventions, what is left out.

## Imaging
Modality (e.g. confocal, widefield time-lapse, FIB-SEM, H&E brightfield), channels or stains and what each
shows, pixel size per axis with unit, dimensionality (2D, 3D, time, very large images), known artefacts.

## What to annotate
In your own words: the structures, their classes, what counts as one object, what to leave out, how precise
the boundaries must be.

## Literature
Sources for the agent's literature review: DOIs, links to papers, protocols, atlases, earlier annotation
guidelines, the paper the data comes from. Two or three good sources are worth more than many.

## Output
The format you want the annotations in. Default: the same format as the annotated samples. Also: label values
or class names, file naming, coordinate conventions (e.g. [x, y] or [row, col]), anything a downstream tool
needs.

## Notes
Pitfalls you know of, look-alike structures, corrections experts made before, items to skip, deadlines, and
whether there is held-out ground truth the agent must not see (for a blind check).
```
