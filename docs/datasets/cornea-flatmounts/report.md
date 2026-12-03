# Report: cornea-flatmounts

## Definition used
Cornea = everything inside the limbus; its outline is made of limbus arcs (one per petal, roughly concentric) and
cut edges (petal sides and notches, followed to their tips; black excluded). Rules from the author's corrections
(`outline-rules-from-author.md`): the outer band has a constant width within an eye; never stop at brightness or
vessel-density changes; in Ly eyes the limbus is a texture change (round dots -> elongated bright cells).
First convention, before the corrections: `outline-convention-first.md`. Blood vessels: the new vessels inside
the cornea, connected to the limbus, as in the author's `ground_trues`.

## Method
Cornea outline:
1. Per-eye images (channels contrast-stretched, maximum), stacks at 1/4, 1/8 and 1/16 scale, the author's
   examples as label stacks (`cornea_prepare.py`, `cornea_stack.py`).
2. A U-Net at 1/8 scale trained only on the author's examples, with flip/rotation averaging
   (`cornea_train_x2.py`, `cornea_annotate_x2.py`); naive eyes from the image (tissue minus the bright speckled
   band, `cornea_naive_region.py`); the agent's own SAM 2 examples on naive eyes (`cornea_agent_label.sh`).
3. Every eye looked at at full size with a coordinate grid and corrected by hand through the server
   (`cornea_sheets.py`, `cornea_naive_sheets.py`, `cornea_view.py`); polygons from the corrected labels
   (`cornea_x2_to_polys.py`); dark pockets trimmed (`cornea_trim_dark.py`).
4. After the author's corrections: 254 of 373 outlines redrawn by the rules, with the server's editable shape
   tools (splines with corners, section snapping to edges, ridges, texture and the tissue border, band = tissue
   edge minus width).
5. Delivery as LabelMe JSON per image (`cornea_deliver.py`) and per sample (`cornea_package.py`).
Vessels (v4, `vessel_v4.py`): the v2 network (`vessel_v2.py`, a 2D U-Net at half resolution on the author's
Dataset labels) applied to several renderings (as trained, square-root brightened, background removed, both)
fused by maximum; hysteresis growing; pieces connected to the limbal band, others joined by the cheapest path
within a budget or removed; restricted to the (widened) cornea; air-bubble arcs removed.

## Tools made
`scripts/cornea-flatmounts/`: all `cornea_*` scripts (preparation, training and evaluation of the outline
models, naive-eye regions, review sheets, critic sets, flagging, SAM fallback, viewer/editor, trimming, delivery,
packaging), `cornea33_compare.py` (shape-tool outlines vs the author's), `vessel_v2.py` (network) and
`vessel_v4.py` (final vessels). Server tools grown on this dataset: editable shapes, display gamma, section
snapping, band/limbus, copy between tasks, two-channel view. Earlier vessel versions (`vessel_train.py`,
`vessel_v3.py`, `vessel_apply.py`, `vessel_peek.py`) stay in the development repository.

## Scores so far
| check | result | blind? |
|---|---|---|
| 33 author-annotated eyes, drawn by 3 agents with the shape tools without seeing the author's outlines | mean IoU 0.890, median 0.897, Dice 0.942, mean boundary distance 54 px (images ~3800 px); per series IoU: Dataset 0.906, E13 0.922, E24 0.914, E22 0.861, E27 0.864, E28 0.849; 27/33 larger than the author's | NOT FULLY BLIND: these eyes had been examples earlier |
| vessels v4 vs the author's held-out masks | recall 0.93 (v3 0.87), precision 0.79 (v3 0.85) | NOT BLIND (used to choose v4) |
| held-out vessel masks, frozen method | pending | BLIND |

## Known weaknesses
- The limbus is placed too far out on most eyes compared with the author (27/33 outlines larger).
- Plane 395 (folded, torn naive specimen) is a best estimate.
- Vessel precision fell with v4 (more faint false vessels); the author's labels themselves are imperfect.
- Lymphatic vessels (C0002, C0003, naive Ly eyes) are not yet annotated.

## Releases
- Release 1 (before the versioning standard): 373 eyes with the agent's cornea outline (the author's 33 eyes
  left out of the delivery), blood vessels on 81 eyes; per-sample package in
  `$AUTONATOR_LAB_ROOT/runs/views_src/cornea_vessels`, view in `results/dataset/cornea_vessels/`
  (`scripts/build_views.py dataset cornea_vessels`); vessel masks `runs/vessels_v4/masks`. Readmes:
  `delivery-readme-cornea.md`, `delivery-readme-vessels.md` (the latter describes v3; v4 replaced it).
