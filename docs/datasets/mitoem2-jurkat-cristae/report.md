# Report: mitoem2-jurkat-cristae

## Definition used
Mitochondrial membranes (outer, inner boundary and cristae) as one class, per MitoEM 2.0 mitochondrion, with
the expert's line width (10-15 voxel bands, drawn in x-z planes). Every membrane voxel belongs to exactly one
mitochondrion; touching neighbours are separate instances.

## Method
1. Server tools (MCP): the block as a task; MitoEM 2.0 labels placed in the block (`em_me2_labels.py`, found by
   matching to the expert boxes) and upscaled x4 as instances; detached pieces of each object removed
   (`em_clean_objects.py`).
2. Models fine-tuned through the server on the 8 x-z expert mitochondria: a 2.5D U-Net and SAM 2.1 + LoRA,
   probabilities averaged, smoothed over +-2 planes, applied in x-z planes within 8 px of the mitochondrion mask,
   threshold 0.5, components under 15 px removed (round 3; held-out Dice 0.71 -> 0.74).
3. Instances (`em_instances.py`): each membrane voxel to the nearer mitochondrion (117 touching pairs).
4. Refinement (`em_refine.py`): mitochondria mostly outside the block dropped; gaps closed per x-z plane
   (radius 2) and pieces under 2000 voxels removed (3.7 instead of 5.7 pieces per plane per mitochondrion).
5. Detached dark blobs removed (`em_drop_blobs.py`), whole pieces kept with the neighbour that owns most of them.
6. Delivery per mitochondrion in the received npz format (`em_deliver_instances.py`; expert files copied),
   sanity statistics (`em_annotation_stats.py`).

## Tools made
`scripts/mitoem2-jurkat-cristae/`: the seven scripts above. Server-side tools first exercised on this dataset:
`train_head`/`predict_head` on SAM 2 features, end-to-end fine-tuning (U-Net, SAM 2 + LoRA), `apply_model` over
objects, ridge detection, critic rounds with calibration. Development checks left out of this branch (in the
development repository): `em_tool_eval*.py`, `em_finetune_eval*.py`, `em_ensemble_eval.py`,
`em_round3_eval.py`, `em_interannotator.py`, `em_label_noise.py`, `em_expert_centres.py`, `em_case.py`,
`em_compare_view.py`, `em_peek.py`, `em_pair_render.py`, the round-1 converter `em_deliver.py` and a transfer
script; their results are in `tool-check.md`.

## Scores so far
All NOT BLIND (the 9 expert mitochondria were used for tuning or calibration; details in `tool-check.md`):
- Tools without training, membrane F1 at 2 px: SAM rim 0.44; rim + ridges 0.81; second annotator vs expert
  0.95-0.97 (human reference).
- Fine-tuned ensemble, held-out expert mitochondria: Dice 0.71 (round 2 settings) -> 0.74 (round 3).
- Critics: round 1 mean 6.6/10, round 2 6.2; calibrated rubric, blind mix of expert and ours: expert 6.3, ours
  6.8 on places with a mitochondrion (a 9 is not reached by the expert labels either).

## Known weaknesses
- Seams between touching mitochondria follow the blocky 16 nm MitoEM 2.0 masks (straight cuts).
- Lines thicker than the expert's in places; some matrix blobs; labels on ER or neighbouring membranes near the
  mask edge; x-z and x-y views disagree in places.
- A few MitoEM 2.0 objects are not mitochondria (e.g. id 101); mitochondria missing from MitoEM 2.0 are not
  labelled.

## Releases
- Release 1 (before the versioning standard, final update 3): 137 files (12 mitochondria mostly outside the
  block skipped; 9 expert files copied unchanged), plus Zarr views (`em.zarr`, `membranes.zarr`,
  `membrane_instances.zarr`, `mitochondria.zarr`); `$AUTONATOR_LAB_ROOT/runs/views_src/jurkat_cristae_autonator`,
  view in `results/dataset/mitochondria/` (`scripts/build_views.py dataset mitochondria`). Readme:
  `delivery-readme.md`.
