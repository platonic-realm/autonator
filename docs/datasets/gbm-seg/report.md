# Report: gbm-seg

## Definition used
From the biology (`convention.md`): the GBM lies between the fenestrated endothelium (capillary lumen) and the
podocyte foot processes; collagen IV shows it as a thin line at the lumen edge, nephrin as a punctate line just
outside. Layer order outward from a capillary: lumen, GBM, nephrin, podocyte, urinary space. Mesangial matrix
and Bowman's capsule (collagen IV without foot processes) are excluded.

## Method
1. Representative slices (1/4, 1/2, 3/4 of the depth of each of the 62 volumes, 186 slices) stacked for review
   (`gbm_build.py`).
2. Candidate lumens: dark compact regions in all three stains; each called a capillary lumen by layer order
   (collagen IV first, then nephrin, around its edge) (`gbm_lumens.py`, helpers from `gbm_rule.py`).
3. Eye review of the calls on every representative slice (`gbm_lumens.py sheets`, `gbm_sheets.py`): tubules,
   nuclei, Bowman's and urinary space and mesangial holes removed, missed lumens added.
4. GBM = an ~8 px band at the edge of each chosen lumen, grown to the collagen/WGA ridge, kept where nephrin lies
   outside within 1.6x the slice's typical wall-to-nephrin distance (14-45 px).
5. 3D (`gbm_3d.py`): lumens linked through z into tubes, one decision per tube (reviewed slices decide their
   tubes, others the majority of automatic calls); single-slice gaps filled, single-slice specks removed; gaps
   bridged along walls outside the mesangium; short in-plane wall breaks closed.
6. Delivery (`gbm_deliver.py`): full TIFFs like `ds_train`, label-only TIFFs, PNG overlays; gap check
   (`gbm_gap_view.py`).

## Tools made
`scripts/gbm-seg/`: `gbm_rule.py` (stain helpers, tuft and Bowman limits; its own podocyte-edge rule was
abandoned), `gbm_build.py`, `gbm_lumens.py`, `gbm_sheets.py`, `gbm_3d.py`, `gbm_deliver.py`,
`gbm_gap_view.py`, `gbm_vs_experts.py` (comparison with the three experts on their crops).
Tried and left out of this branch (in the development repository): a U-Net trained on the 12 expert
volumes (`gbm_train.py`), rule variants scored against the experts (`gbm_variants.py`, `gbm_stats.py`,
`gbm_redraft.py`), a continuous membrane-ridge tracer (`gbm_nephrin_line.py`, "GBM v4", not used), and
diagnostics (`gbm_inspect.py`, `gbm_peek.py`, `gbm_profile.py`, `gbm_mesdens.py`, `gbm_coverage.py`,
`gbm_stain_levels.py`, `gbm_locate_*.py`, `gbm_ckm105_view.py`, `gbm_expert_label_stats.py`).

## Scores so far
Delivered labels (`delivery3d_v4`) vs each expert on the expert crops, 3D Dice over 6 slices
(`runs/eval/gbm/metrics.csv`, computed 2026-12-03; the CKM105 crop could not be located in our volumes):

| volume | ours vs Chris | ours vs David | ours vs Robin | expert pairs (range) |
|---|---|---|---|---|
| AUY380.Series004 | 0.59 | 0.41 | 0.56 | 0.58-0.71 |
| BDP669.Series008 | 0.26 | 0.22 | 0.27 | 0.63-0.74 |
| pooled | 0.42 | 0.31 | 0.41 | 0.61-0.73 |

Blind status: the method was frozen before this comparison and not changed after it, but the expert crops had
been looked at and used to score early rule variants and the U-Net during development (abandoned since), so
these numbers are NOT STRICTLY BLIND. BDP669 is a podocin-mutant volume: lumens without nephrin get no GBM by the
definition, which explains most of its low score.

## Known weaknesses
- 1-2 % short breaks along walls remain.
- Podocin-mutant (BDP) lumens without nephrin get no GBM.
- Representative slices are eye-reviewed; all other slices rely on the automatic calls and the tube decisions.

## Releases
- Release 1 (before the versioning standard): all 62 volumes, every slice;
  `$AUTONATOR_LAB_ROOT/data/gbm/delivery3d_v4/{full_tif,label_tif,png}`; view in `results/dataset/gbm/`
  (`scripts/build_views.py dataset gbm`).
