# Report: histo-miner

## Definition used
Five nucleus classes as in the Histo-Miner paper, settled from the literature before any ground truth was read
(`annotation-protocol-run2.md`): tumour = every keratinocyte nucleus (normal epidermis included); stromal =
fibroblasts, endothelium, smooth muscle, nerve and cells without a class of their own (histiocytes, mast cells,
melanocytes); lymphocyte; plasma cell (only with visible eccentric cytoplasm); granulocyte (a lobe fragment of a
lobed nucleus is also a granulocyte); X = not a nucleus (outline removed). Run 3 judges the cell first and the
place second, with the squamous epithelium drawn as a region (`annotation-protocol-run3.md`). Tumour region: the
tumour tissue on the 1.25x thumbnail. Decisions and the blind protocol: `decisions.md`.

## Method
1. Nucleus outlines (no ground truth read): NucSeg tiles stitched back into their 91 regions (row-major grids,
   verified by edge continuity); 20x regions upscaled x2; CellViT++ SAM-H instances (masks only, class outputs
   unused) plus Cellpose-SAM nuclei that overlap no CellViT nucleus by more than 20 %.
2. Classes: every tile rendered as a sheet (context on the left, numbered outlines on the right); labelling
   agents give one label per number following the protocol. Run 3 adds an epithelium region per image (SAM 2.1
   from the agent's prompts, checked by the agent), a reference sheet of examples, and zoom/measure tools.
3. Tumour regions: the agent places SAM 2.1 prompts (boxes, positive and negative points, in percent of the
   thumbnail) on a gridded thumbnail, inspects the masks, corrects them in a second pass; masks clipped to tissue.
4. Export to NucSeg/TumSeg format; freeze; score once with `evaluate`.

## Tools made
- `src/autonator_lab/histo_miner/`: dataset access, region stitching (`regions`), nucleus back-ends
  (`segment`, `cellvit_run`), tumour tissue masks (`tumseg`), drawing (`viz`), the annotation workspace
  (`toolkit`: sheets, zoom, measure, reference examples, percent grid, SAM 2 regions, add/unadd missed nuclei,
  review with labels drawn in) and its command line (`cli`), scoring (`evaluate`).
- `scripts/histo-miner/`: `run_nuclei_models.py` (outlines), `render_label_sheets.py`,
  `collect_nucleus_labels.py`, `apply_nucleus_labels.py` (labels -> NucSeg maps; X removes, `--merge-lobes`
  is the run-2 granulocyte rule), `hm_workspace.py` (run-3 workspace), `regions_to_tiles.py`,
  `render_slide_grid.py` + `sam_tumour.py` + `export_tumour_masks.py` (tumour regions), `evaluate_all.py`,
  `compare_pilot.py` (score after freezing), renderers for checking (`render_nuclei.py`, `render_tiles.py`,
  `render_tumour_final.py`, `check_regions.py`), `toolkit.sh` (runs the toolkit on the cluster from a workstation).

## Scores so far
| run | tiles | class agreement | mPQ | tumour IoU | blind? |
|---|---|---|---|---|---|
| run 2 (sheets only), frozen as tag annotation-frozen-v2 | all 1,706 | 68.4 % | | 0.69 | not tuned on ground truth, but the main agent had seen run 1's scores (run 1 discarded) |
| run 2 on the pilot tiles | 212 Val | 67.9 % | 0.42 | | not blind |
| run 3 pilot (regions + reference sheet + measure/zoom, lobe merge off) | 212 Val | 72.4 % | 0.50 | | NOT BLIND (variants chosen on these scores) |
| run 3 + feedback rules (release 2) | 1,494 Train | pending | pending | pending | to be BLIND: frozen, scored once, reviewed items excluded |

Pilot variants that did not help (not blind, `decisions.md`): self-review with labels drawn in (+0.2 points for
1.5M tokens), the `tumour_area` rule (net loss: stromal and plasma cells called tumour), the add pass for missed
nuclei (86 added against 551 missed, no measurable change).

## Known weaknesses
- Nucleus vs cell: an odd-shaped nucleus of a cell is sometimes classed by the cell's look (reviewer).
- Plasma cells are over-called in places; detached cells lying on top of tissue are labelled as if in place.
- Some tiles cannot be decided without wider context (also hard for a human annotator).
- Tumour regions: one large slide's region too large (reviewer); good tissue-structure understanding otherwise
  (4 of 5 reviewed slides judged good).
- Granulocytes: CellViT outlines split lobed nuclei; the run-2 lobe-merge rule hurt in the pilot.

## Releases
- Release 1 (before the versioning standard; reviewed by a dermatologist): Val nuclei from run 3 (pilot, best
  recipe, `runs/v3/annotation_pilot_nomerge`), Train nuclei and all tumour regions from run 2
  (`runs/frozen-v2/{nuclei,tumour}`); built by `scripts/build_views.py dataset histopathology` into
  `results/dataset/histopathology/`. Feedback round: per-item notes on 6 nucleus tiles and 5 slides.
- Release 2 (in progress): run 3 with the feedback generalised into rules on the 1,494 Train tiles, refined
  tumour regions; scored blind on Train excluding the reviewed items.
