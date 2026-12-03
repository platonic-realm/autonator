# Report: transienttrack

## Definition used
`convention.md`: the object is the nucleus as its real outline (union of the three reporters); one id per cell
with no gaps (a loss of one or two frames keeps the id); division = mother ends at the last frame before two
separate daughters, which start in the next frame with parent_label = mother (CTC rule; exactly two daughters,
a pair that fuses back is no division); death = first frame of apoptosis (shrinkage and collapse, bright
condensed or fragmented nucleus, loss of motion), dead stays dead; entering or leaving the field is no event.
Cues from the literature (`literature.md`): rounding and condensation before mitosis, Geminin high in S/G2 and
dropping at mitosis, two half-size daughters; p53 high before death.

## Method
1. Nuclei: Cellpose-SAM with the three reporters as input channels, at full and at half resolution (the
   half-resolution pass recovers blurred and dim nuclei), plus compact bright blobs Cellpose missed
   (`track_recover.py`, own Otsu threshold each) and halo trimming.
2. Linking (`track_link.py`): Hungarian matching by IoU, then by distance (max 40 px); gap closing (2 frames,
   40 px, similar size); contrast filter and debris handling; division candidates (two new tracks next to an
   ending one, half to full size, both persisting at least 3 frames); deaths from lasting collapse or
   fragmentation.
3. Every division candidate judged by eye on filmstrips (`track_cand_strips.py`, `track_blind_sheets.py`),
   decisions written back (`track_blind_decide.py`), linking rerun with the decisions.
4. Assembly in the dataset's formats (`track_assemble.py`) and overview renders (`track_overview.py`).

## Tools made
`scripts/transienttrack/`: segmentation (`track_cellpose.py`, `track_segment.py` threshold+watershed baseline
and the noise-scaled signal reused by `track_recover.py`), linking and events (`track_link.py`), eye review
(`track_cand_strips.py`, `track_blind_sheets.py`, `track_blind_decide.py`, `track_events.py`,
`track_dispute.py`), audits against the human centroids (`track_compare.py`, `track_identity.py`,
`track_cand_cover.py`, `track_death_offset.py`, `track_drop_check.py`, `track_segtest.py`, `track_render.py`,
`track_cp_variants.py`, `track_split_ann.py`), delivery (`track_assemble.py`, `track_overview.py`), image-only
extraction of unseen videos (`track_blind_extract.sh`).

## Scores so far
| check | videos | result | blind? |
|---|---|---|---|
| missed nuclei vs human centroids | 001-010 (pilot) | 13.4 % -> 5.1 % after the half-resolution pass | NOT BLIND |
| divisions vs human divisions | 001-010 | 151 found, 134 match a human division; 40 human divisions without a candidate (daughters too dim) | NOT BLIND (a bug losing second-generation divisions was found here: 87 -> 126 -> 151) |
| deaths | 001-010 | differ from the human ones, partly by definition (humans drop debris after a few frames) | NOT BLIND |
| detection, divisions, identity vs human centroids | 20 unseen videos (release 1 method) | pending | BLIND |
| same, release 2 method | 20 other unseen videos | pending | BLIND |

## Known weaknesses
- Dead cells sometimes split into several objects or are not detected (reviewer).
- Event consistency (live -> divide or die) not enforced everywhere; occasional huge over-segmentation.
- Daughters too dim after mitosis (Geminin drop) can be missed, which loses the division.
- Death timing differs from the human convention.

## Releases
- Release 1 (pilot, before the versioning standard): videos 001-010, CTC with real nucleus outlines,
  COCO-video `annotations.json`, MOT CSV; `$AUTONATOR_LAB_ROOT/data/tracking/delivery_pilot3`, view in
  `results/dataset/tracking/` (`scripts/build_views.py dataset tracking`).
- Release 2 (in development): changes from the reviewer feedback; blind evaluations of releases 1 and 2 on
  unseen videos.
