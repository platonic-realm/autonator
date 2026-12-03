# Brief: transienttrack

Written after the fact from the dataset notes and convention in this folder.

## Data
TransientTrack time-lapse dataset (Bürger et al., Bozek lab), doi 10.4126/FRL01-006526608: 309 videos of 234
frames, one folder per video `NNN/images/001.tif ... 234.tif`. On the lab cluster the archives are extracted per
video into `$AUTONATOR_LAB_ROOT/data/tracking/raw/NNN/` (images only for videos used blind).
Annotated samples: `annotations.json` (COCO-video), per video `ctc_files/` and `motm_NNN.csv`, for frames 49-234
of 274 videos. The human part is one clicked centroid per cell and frame; the boxes and CTC "masks" are
rectangles from an automatic detector (see `dataset-notes.md`).

## Imaging
Widefield fluorescence time-lapse of U-2 OS osteosarcoma cells, one frame every 30 min, 234 frames of
1024 x 1024 px, uint16, three nuclear reporters stored as three channels (hGeminin-CFP, NR1D1::VNP, p53-mKate;
the files carry no channel names; the inferred order is in `dataset-notes.md`). Cisplatin at frame 96: High
13 uM, Medium 10 uM, Low 7 uM, plus controls. 2D + time.

## What to annotate
Every nucleus fully or partly visible in every frame, as its real outline; one identity per cell from its first
to its last frame; divisions (mother ends, two daughters start, parent link); deaths (first frame of apoptosis,
dead stays dead). Details: `convention.md`.

## Literature
- Bürger et al., TransientTrack, arXiv 2512.01885; code github.com/bozeklab/TransientTrack.
- Granada et al. 2020, Mol Biol Cell 31 (the imaging and reporters).
- Cell Tracking Challenge conventions (man_track.txt, parent links). Notes: `literature.md`.

## Output
The dataset's formats per video: `annotations.json` (COCO-video, same fields: cell_id, parent_label,
category_id living_cell/dead_cell, centroid and bbox normalised, area, time_of_death, time_of_division,
time_step), `ctc_files/man_trackNNN.tif` (uint16 label = cell_id, real nucleus outlines) with `man_track.txt`,
and `motm_NNN.csv`.

## Notes
- The human labels serve only as samples to calibrate against; their boxes are often wrong around mitosis.
- Frames 1-48 are not labelled in the dataset but are annotated here.
- Reviewer feedback on the pilot (2026-12-03): dead cells sometimes split into several objects or missed;
  events must be consistent (live -> divide or die); occasional huge over-segmentation.
- Blind checks: videos from 011-309 never looked at are extracted as images only (no annotation members).
