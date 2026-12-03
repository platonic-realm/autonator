# Lab datasets

What the lab annotated with the autonator server and an LLM agent, one folder per dataset (its own published
name), each with `brief.md` (input standard, written after the fact for these first datasets), `report.md`
(definition, method, tools made, scores marked blind or not blind, weaknesses, releases) and the protocols and
rules the annotating agents followed.

| dataset | what | items | folder | code |
|---|---|---|---|---|
| histo-miner | H&E nuclei (5 classes) and tumour regions, cSCC | 1,706 tiles, 144 slides | [histo-miner/](histo-miner/) | `src/autonator_lab/histo_miner/`, `scripts/histo-miner/` |
| transienttrack | nuclei, tracks, divisions, deaths in widefield time-lapse | 309 videos x 234 frames | [transienttrack/](transienttrack/) | `scripts/transienttrack/` |
| gbm-seg | glomerular basement membrane, 3D confocal | 62 volumes | [gbm-seg/](gbm-seg/) | `scripts/gbm-seg/` |
| mitoem2-jurkat-cristae | mitochondrial membranes per mitochondrion, FIB-SEM | 149 mitochondria | [mitoem2-jurkat-cristae/](mitoem2-jurkat-cristae/) | `scripts/mitoem2-jurkat-cristae/` |
| cornea-flatmounts | cornea outline and blood vessels on corneal flatmounts | 406 eyes | [cornea-flatmounts/](cornea-flatmounts/) | `scripts/cornea-flatmounts/` |

Data, models and results are not in git. They live on the lab's Slurm cluster (Lyn) in one project folder,
`$AUTONATOR_LAB_ROOT` (default `/projects/ag-bozek/afatehi/autonator`); every path in the code comes from
`src/autonator_lab/paths.py`, which reads that variable (and `AUTONATOR_MITO_EM_ROOT` for the shared EM data).

## Where things live (cluster)

| what | path under `$AUTONATOR_LAB_ROOT` |
|---|---|
| raw data, per dataset | `data/histominer`, `data/tracking/raw`, `data/gbm`, `data/em` (+ `$AUTONATOR_MITO_EM_ROOT`), `data/cornea` |
| working copies (stacks, slices, indices) | `data/cornea/work`, `data/gbm/work2` |
| server tasks (labels, edits, trained models, critic rounds) | `runs/mcp/tasks/<task>/` (e.g. `jurkat_cristae`, `cornea16b`, `cornea33_*`) |
| trained models | in each task's `models/`; vessels `runs/vessels_v2/vessel_unet_v2.pt`; cornea 1/8-scale model under `runs/cornea/x2` |
| per-dataset runs | `runs/v3`, `runs/nuclei`, `runs/tumour`, `runs/frozen-v2` (histo-miner); `runs/tracking`; `runs/gbm`; `runs/em`; `runs/cornea`, `runs/vessels_v4` |
| deliveries | `runs/frozen-v2`, `runs/v3/annotation_pilot_nomerge`; `data/tracking/delivery_pilot3`; `data/gbm/delivery3d_v4`; `runs/views_src/jurkat_cristae_autonator`; `runs/views_src/cornea_vessels` |
| result views (dataset format + previews) | `results/dataset/<view>`, `results/preview/<view>` (built by `scripts/build_views.py`) |
| evaluations | `runs/eval/` (e.g. `runs/eval/gbm/metrics.csv`), `runs/cornea33_compare.json` |
| tools (third-party checkouts) | `tools/CellViT-plus-plus` |
| logs | `runs/logs/` |

The deliveries so far predate the versioning standard (`docs/standards/versioning.md`); each report lists them
as release 1. New releases go to `<dataset name>/v<N>/` with `version.json`.

## Running the code
Everything that computes runs on the cluster: copy the repository there, then run with the project environment,
for example

```
sbatch -p train --wrap "cd $AUTONATOR_LAB_ROOT/code && PYTHONPATH=src $AUTONATOR_LAB_ROOT/env/bin/python \
    scripts/gbm-seg/gbm_3d.py <work dir> <choices.json> <out dir> 0 62"
```

Each script's docstring gives its arguments. Scripts that call the server's library use `autonator.finetune`
and `autonator.models` from this repository; the ones marked as driving the server (`cornea_agent_label.sh`)
need a running server (`deploy/README.md`).

## Reproducing each release

### histo-miner (release 1)
1. `scripts/histo-miner/run_nuclei_models.py` (GPU): CellViT++ + Cellpose-SAM outlines per region -> `runs/nuclei/models`.
2. Run 2: `render_label_sheets.py` -> labelling by the agents (protocol `annotation-protocol-run2.md`) ->
   `collect_nucleus_labels.py` -> `apply_nucleus_labels.py --merge-lobes` -> `runs/frozen-v2/nuclei`.
   Tumour: `render_slide_grid.py` -> agent prompts -> `sam_tumour.py` -> review pass -> `export_tumour_masks.py`.
3. Run 3 (Val): `hm_workspace.py` -> `toolkit.sh segment` (epithelium regions), `toolkit.sh sheets`, labelling with
   `zoom`/`measure`/`examples` (protocol `annotation-protocol-run3.md`) -> `apply_nucleus_labels.py --ws`.
4. Freeze, then `evaluate_all.py` / `compare_pilot.py`; `scripts/build_views.py dataset histopathology <out>`.

### transienttrack (release 1, videos 001-010)
`track_cellpose.py run` (full and half resolution) -> `track_recover.py` -> `track_link.py` ->
`track_cand_strips.py` + `track_blind_sheets.py` (eye review) -> `track_blind_decide.py` -> `track_link.py` with
the decisions -> `track_assemble.py` -> `track_overview.py`; then `scripts/build_views.py dataset tracking <out>`.
Blind runs extract unseen videos with `track_blind_extract.sh` (images only).

### gbm-seg (release 1)
`gbm_build.py` (representative slices -> `data/gbm/work2`) -> `gbm_lumens.py sheets` -> eye review (choices JSON;
the one used is `code/scratch/gbm/choices_review.json`) -> `gbm_lumens.py build` -> `gbm_3d.py` ->
`gbm_deliver.py` -> `data/gbm/delivery3d_v4`; checks with `gbm_gap_view.py`, comparison with `gbm_vs_experts.py`.

### mitoem2-jurkat-cristae (release 1)
`em_me2_labels.py` -> server task `jurkat_cristae` (import, fine-tuning, `apply_model` over objects, critic
rounds) -> `em_clean_objects.py` -> `em_instances.py` -> `em_refine.py` -> `em_drop_blobs.py` ->
`em_deliver_instances.py` -> `em_annotation_stats.py`.

### cornea-flatmounts (release 1)
`cornea_download.py` -> `cornea_prepare.py` -> `cornea_stack.py` -> `cornea_train_x2.py` ->
`cornea_annotate_x2.py` (+ `cornea_naive_region.py` for naive eyes) -> review and hand correction in the server
(`cornea_sheets.py`, `cornea_naive_sheets.py`, `cornea_view.py`) -> `cornea_x2_to_polys.py` ->
`cornea_trim_dark.py` -> redraw by the author's rules with the shape tools -> `cornea_deliver.py`;
vessels `vessel_v2.py` (network) -> `vessel_v4.py`; per-sample package `cornea_package.py`; then
`scripts/build_views.py dataset cornea_vessels <out>`. Shape-tool check: `cornea33_compare.py`.
