# Cell tracking (TransientTrack): annotation convention

Data: U-2 OS osteosarcoma cells imaged by widefield fluorescence every 30 min, 234 frames of 1024 x 1024, three
nuclear reporters (hGeminin-CFP, NR1D1::VNP, p53-mKate). Cisplatin at frame 96: High 13, Medium 10, Low 7 uM,
plus controls. Bürger et al., TransientTrack (arXiv 2512.01885); Granada et al. 2020 (MBoC 31). The human
labels are a centroid clicked per cell and frame; their boxes come from an automatic detector.

## What is annotated
- Every nucleus that is fully or partly visible in a frame, all 234 frames, all 309 videos. The pilot is videos
  001-010.
- **Object:** the nucleus, as its real outline (the union of the three reporters). bbox, area and centroid are
  computed from that outline.
- **Identity:** one cell_id per cell from its first to its last frame, with no gaps. A cell lost for one or two
  frames keeps its id if it clearly reappears. A longer loss ends the track; per the CTC rule, the reappearance
  is a new id with the old id as parent.
- **Division:** the mother's track ends at the last frame before the two daughters are separate nuclei. The
  daughters start in the next frame with parent_label = mother; time_of_division = mother's last frame (the
  dataset's convention, the same as CTC). Cues: rounding and condensation before mitosis, Geminin high in S/G2
  and dropping sharply at mitosis, two adjacent daughters of about half the size. Exactly two daughters; a
  division whose daughters fuse again is no division.
- **Death:** time_of_death = the first frame with clear signs of apoptosis: shrinkage and collapse, bright
  condensed or fragmented nucleus (p53 high before death), blebbing, loss of motion. From that frame on,
  category = dead_cell; a dead cell never becomes alive again. The dead cell is annotated while its debris
  remains one distinct object, then its track ends.
- **Entering or leaving the field** ends or starts a track at the border, with no event.

## Files (same as the dataset, per video NNN/)
- `annotations.json` (COCO-video, same fields: videos, images, annotations with cell_id, parent_label,
  category_id, centroid and bbox normalised, area, time_of_death, time_of_division, time_step).
- `ctc_files/man_trackNNN.tif` (uint16 label = cell_id; real nucleus outlines) and `man_track.txt` (L B E P).
- `motm_NNN.csv` (MOTChallenge rows, boxes in pixels).

## How
Nuclei come from the image: background removed per reporter, a threshold on the noise-scaled signal, and a
watershed for touching nuclei. Nuclei are linked frame to frame; divisions and deaths are detected from the cues
above. Every division and death in the pilot is checked by eye, and frames are sampled for review. The human
tracks serve only as samples to calibrate against.
