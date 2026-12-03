# Decisions: first experiment, Histo-Miner (Zenodo 15973142), an LLM agent as the annotator

Recorded 2026-11-14. The annotating agent (a frontier LLM in an agent harness) took these decisions itself, as asked ("start and
continue until you are done"); each can be revisited.

## Scope
- Annotate **NucSeg (original format)**: 1,706 patches of 256x256 px (Zenodo says 1,707; 1,494 Train + 212 Val
  on disk), from 91 regions of 21 slides; nucleus instances + 5 classes (granulocyte, lymphocyte, plasma,
  stromal, tumor).
- Annotate **TumSeg**: 144 slide thumbnails at 1.25x (115 Train + 29 Val); binary tumour region.
- Not annotated: `NucSeg.zip` (the same nuclei as overlapping 560 px HoVer-Net tiles) and `UncuratedSCC`
  (noisy pre-training data).
- The Train/Val split is irrelevant to annotation; both are annotated and scored, and reported separately.

## Blind protocol
- Ground-truth maps (`InstanceMaps`, `ClassMaps`, TumSeg `annotations`) and the TumSeg `Tumor` column of the
  patient CSV are never read while annotating. They are read only by `autonator.evaluate`, after the annotation
  is frozen (a git tag marks the frozen state).
- Banned: Histo-Miner's own models (SCC-HoVer-Net, SCC-Segmenter) and anything trained on this dataset, and the
  TumSeg test-set predictions in Zenodo 17709188.
- Allowed inputs: the raw images; the magnification column of `NucSeg_PatientID.csv` (acquisition metadata,
  not a label); public literature; public models trained on other data.

## What the agent does (run 2, from 2026-11-14 afternoon)
- Arash: no classifier; the annotations themselves are the product. The agent annotates every nucleus and
  every slide itself, using segmentation tools (CellViT++ instances, Cellpose-SAM, SAM 2) but no model
  trained on its labels and no off-the-shelf class outputs.
- Nucleus instances: unchanged from run 1. NucSeg tiles stitched back into their 91 regions (row-major
  grids, verified by edge continuity); 20x regions upscaled x2 to ~0.25 um/px; CellViT++ SAM-H instances
  (only the masks) plus non-overlapping Cellpose-SAM nuclei. SAM 2.1 automatic masks were tried and
  dropped (false masks on lumens, cytoplasm, white space).
- Nucleus classes: every tile is rendered with its nuclei outlined and numbered, next to the same tile
  with surrounding context; a labelling agent gives one label per number (T S L P G X) following
  docs/annotation-protocol.md. X removes the outline. Adjacent G fragments are merged into one nucleus
  (a fixed geometric rule, lobes of one granulocyte).
- Tumour regions: the agent places SAM 2 prompts (boxes, positive and negative points) on each slide
  thumbnail, inspects the SAM masks overlaid on the slide, and corrects them in a second pass.
- Class convention from the literature: "tumor" covers every keratinocyte nucleus, normal epidermis
  included; cells outside the 5 classes (macrophages, mast cells, melanocytes, endothelium) are stromal.

## Not blind any more
Run 1 (cluster labels propagated by classifiers) was frozen (tag annotation-frozen-v1, kept in history),
scored, and then discarded on Arash's request together with its classifiers, outputs, report and paper.
The main agent has therefore seen run 1's scores and its error pattern. To limit leakage, the labelling
subagents get the protocol exactly as written before any ground truth was read (docs/annotation-protocol.md,
unchanged since commit 3e4a46c), no scores and no ground truth; the prompts are recorded in the repository.

## Frozen annotation, run 2 (tag annotation-frozen-v2, before run 2 was scored)
- Nuclei: `runs/nuclei/annotation` (instances from CellViT++ + Cellpose-SAM; every class set by the agent on
  2,104 per-tile sheets; X removed; granulocyte fragments merged; 23 objects never shown dropped).
- Tumour regions: `runs/tumour/sam_final` -> masks (agent prompts pass 1, agent review and corrections pass 2,
  SAM 2.1 masks clipped to tissue). Pass-1 masks are kept as the before-review comparison.

## Run 3 pilot (212 Val tiles, 2026-11-14 evening): tools, and what helped
Not blind: the main agent had seen run 2's scores and used the pilot's scores to choose changes.
Same outlines in all variants (run 2's CellViT + Cellpose-SAM instances).

| variant | class agreement | mean F1 | mPQ |
|---|---|---|---|
| run 2 (sheets only) | 67.9% | 0.59 | 0.42 |
| run 3: epithelium regions + reference sheet + measure/zoom | 72.1% | 0.66 | 0.48 |
| + self-review with labels drawn in (35 changes) | 72.3% | 0.66 | 0.48 |
| + lobe-merge rule off | **72.4%** | **0.68** | **0.50** |
| run 3b: relabel with tumour_area rule, contrast reference, add | 70.8% | 0.64 | 0.47 |

- Kept: epithelium regions, reference sheet, measure/zoom, no lobe merging.
- Self-review: 1.5M tokens for +0.2 points; dropped.
- tumour_area ("single atypical cells in the infiltrative front are T"): tumour called stromal fell from
  11% to 5%, but stromal called tumour rose from 6% to 18% and plasma called tumour from 10% to 21%; the
  agents drew many tumour areas over whole images. Net loss; dropped.
- add (SAM point prompts on missed nuclei): 86 nuclei added against 551 missed; no measurable change in
  detection. Most clicks were rejected by the size/shape checks. Kept as a tool, not worth a pass.
- Best configuration so far: run 3 with lobe merge off (`runs/v3/annotation_pilot_nomerge`).
