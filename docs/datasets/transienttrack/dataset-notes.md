# Dataset report: tracking_dataset (Bürger, Bozek Lab, 2025)

The dataset is understood, but it is a box-and-centroid tracking set, not a segmentation set. The "masks" in `ctc_files` are filled rectangles drawn from computer-made boxes; only the centroids come from a human. Most annotation problems are box quality, plus gaps in apoptotic debris and dim cells.

## Extraction and source paper
- `video_1-20.tar.gz` was extracted by Slurm job 67505 (train partition) into `/projects/ag-bozek/afatehi/autonator/data/tracking/raw/001..020`. It takes 19 GB, about 970 MB per video. No other archive was touched.
- The dataset is the one from TransientTrack (Bürger, Dias Gomes, Gutu, Granada, Moreau, Bozek; arXiv 2512.01885, ICML 2025). Cells are U-2 OS osteosarcoma, filmed by fluorescence time-lapse every 30 min.
  - 309 videos of 234 frames each (117 h).
  - Cisplatin was added at frame 96 (48 h): High 13 µM (46 videos), Medium 10 µM (36), Low 7 µM (36), plus 36 controls.
  - Three reporters: hGeminin-CFP (cell cycle), NR1D1::VNP (circadian), p53-mKate (cell fitness).
  - 274 videos were annotated "manually" for 186 frames. The 10 "tracking" videos were for evaluation; the rest were split 0.8/0.1/0.1 to train the detector. The full dataset is published at doi 10.4126/FRL01-006526608.

## Formats
**Per video folder `NNN/`:**
- `images/001.tif … 234.tif`: all 234 frames, but only 049–234 are annotated, so frames 1–48 (the first 24 h) are present and unlabelled.
  - Each frame is 1024×1024×3 uint16 (axes YXS, RGB-interleaved, LZW compression with predictor). There is no ImageJ or OME metadata, so no channel names and no time stamps.
  - Raw intensities: about 100–1100 for living cells; dead debris goes up to about 16,600 in ch0.
  - `info.mean_rgb` is about [0.0040, 0.0074, 0.0060] on a 0–1 scale (×65535 ≈ 261, 487, 395).
- `ctc_files/man_track049.tif … man_track234.tif` (186 files) and `man_track.txt`.
  - The masks are uint16 label images whose label equals `cell_id`.
  - Every region is a filled rectangle (regionprops extent = 1.0). Where boxes overlap, the later label overwrites the earlier one: 3–12% of box-instances per video are partly covered (1st-percentile extent 0.37–0.86).
  - `man_track.txt` is standard CTC `L B E P` (P = 0 when there is no parent). In all 20 videos it matches the COCO data exactly: same ids, B = first frame, E = last frame, P = parent_label.
  - The label set in every mask frame equals the COCO cell_ids for that frame in all 20 videos (0 mismatching frames).
- `motm_NNN.csv` is MOTChallenge format: `frame_number,object_id,bb_left,bb_top,bb_width,bb_height,confidence(=1),x,y,z(=-1)`. Its rows match the COCO annotations one-to-one, with identical boxes in pixels.

**annotations.json:**
- `info`: train_videos (212), val_videos (26), test_videos (27), tracking_videos (001–010), unique_cells = 54943, image_shape, mean_rgb/std_rgb.
- `categories`: 1 living_cell, 2 dead_cell.
- `videos`: 276 entries. 275 of them have 186 images each (51,150 images). Video "160" (id 158, Medium) has no images and is in no split; it is the video the paper excluded.
  - Video numbers 52, 60, 256 and 280–309 are not in the JSON; they are the unannotated videos.
  - `videos.cells` equals the maximum cell_id in a video; it is not the number of tracks (it differs from the unique count in 49 videos).
- `images`: num_annotations, cells_alive and dead_cells all agree with the annotations. `divisions` is either null or `[{"parent": [d1, d2]}]` (11,403 non-null).
- `annotations`: 2,957,758 rows.
  - `bbox` is [xc, yc, w, h] normalised and equals the CTC rectangle plus about 1 px.
  - `area` is exactly the bbox area w·h (ratio 1.000), not a mask area. It is about 2% larger than the CTC rectangle area.
  - `centroid` is the human click. Its distance from the box centre has median 7.6 px, p99 38.6 px and max 200 px; 1,395 centroids fall outside their own box.
  - `iscrowd` is always 0.
  - `first_frame` is always 49 (it is the first annotated frame of the video, not of the cell). It is useless; use the first frame of the track instead.
  - `cell_id` is unique per video (values 1–847).

**How events are encoded:**
- **Division:** the parent has `time_of_division` = its last frame (17,406 of 17,442). The daughters carry `parent_label` and start at the next frame (34,510 of about 35,000). This matches CTC P.
- **Death:** `time_of_death` is the first dead frame. From that frame on, `category_id` = 2, and there is no dead-to-alive switch. Dead boxes are kept for a median of 6 frames (p90 16) and then dropped, so later debris is not annotated.
  - In 1,147 of 4,457 deaths, the track ends at time_of_death − 1 and has no dead annotation at all.
  - Those deaths make up 43% of deaths in the tracking videos and 24% in train.
- **No in-track gaps exist.** Every track is contiguous, so a missed frame becomes a new id with no link.

## Images and cells
- **Inferred channel meaning** (from intensity in the inner half of each box relative to background in videos 1–20; the files have no metadata, so this is an inference):
  - **ch1 behaves like Geminin.** The parent is 1.7–1.9× background before division; daughters drop to 1.0× immediately and stay there for 15 frames or more (G1).
  - **ch0 is most likely p53-mKate.** In High dose it rises after cisplatin (1.3× before, 3.2× at frames 160–180), reaches 2–3× before death, and dead debris is 10–19×.
  - **ch2 is the remaining reporter, probably NR1D1-VNP.** In daughters it rises from 1.1× to 1.66× over about 12 frames, then falls. Its per-cell autocorrelation fades fastest (0.13 at a 12-frame lag).
- In images all three channels are nuclear. They show oval nuclei with heterogeneous colour, a vignetted field, and in some frames a horizontal tile seam.
- **Size:** box area median 3,225 px² (p5 1,320, p95 6,468), so nuclei are about 40×60 px.
- **Density:** 57.8 cells per frame on average (median 46, max 308).
  - Control: 73 per frame, 300 tracks, 109 divisions and 7 deaths per video.
  - High: 25 per frame, 62 tracks, 17 divisions and 27 deaths per video.
- Tracks have median length 44 frames; 3,091 are shorter than 5 frames.
- The median cycle from a daughter's birth to its own division is 49 frames (24.5 h); p5–p95 is 39–88 frames.
- Divisions peak at frames 60–120. Deaths start rising at frame 140 and peak at 180–200.

## Annotation quality
**1. Boxes come from automatic segmentation and are often wrong around mitosis and in close pairs.** The human centroids are reliable.
- v012 f49–55, cells 60/61: at f49 box 61 covers both nuclei and box 60 only the top half; at f52 box 61 again covers both.
- v001 f76: daughter 8's box is about 2× its nucleus.
- v001 f234: box 25 spans two nuclei.

**2. Some boxes are empty or near-invisible.** 5.4% of boxes are below 1.15× background in all channels. Example: v001 cell 47 at f50–60 is background only, at most a very dim cell; also cells 9 and 4 at f52–54.

**3. Track breaks.**
- 1,948 tracks end inside the frame (more than 1% from the border) with no division or death; 12,326 others end at the border.
- 680 tracks start inside the frame with no parent.
- 197 end/start pairs lie within 10 frames and 50 px of each other. Examples:
  - v010: cell 19 ends at f87, cell 30 starts at f89 in the same place. The nucleus is visible at f88 but not boxed (verified).
  - v012: daughter 94 lives only at f172; cell 65 appears at f175.
- 554 interior tracks shorter than 5 frames have no event (e.g. v005 cell 5 and v007 cell 24 exist only at f49).

**4. Division links.**
- 103 parents have a single daughter (e.g. v015 36→[2], v026 16→[17]).
- 26 parents have three daughters (e.g. v053 29→[31, 32, 131], v056 80→[15, 16, 93]).
- 117 parents have daughters but no time_of_division (224 daughters), e.g. v261 290, v111 101.
- 12 parents have time_of_division but no daughters (v154 14, v252 255).
- About 150 daughters start 2–10 frames after the parent ends (v004 35, v009 20, v013 2).
- In v262, the parent (309) of cells 310 and 438 does not exist.

**5. Deaths.**
- About 26% of deaths have no dead-cell annotation (see the encoding notes).
- Apoptotic debris is not annotated after a few frames (verified: v002 f90–100 at about (605,435); v010 f190–205 at about (540,840)).
- A possible id jump at death: v001 cell 8 is a large oval nucleus up to f185. At f186 (death) its box moves to a different, already-present ragged blob, and the oval disappears.
- time_of_death is constant within each track except in 1 track.

**6. Missed cells.** A threshold detector finds about 3.3 bright blobs (≥300 px, <20% covered by any box) per sampled frame. Most are debris, but there are real misses, e.g. v015 f139–160: a large blurred blue nucleus at about (967,433), unboxed for at least 20 frames.

**7. Border cells** are annotated as partial boxes. About 86% of unexplained track ends and 95% of unexplained starts are at the border.

**Splits:** train, val and test are alike (184–208 tracks, 58–66 divisions, 14–16 deaths per video). The tracking set (001–010, all High dose) has fewer cells (26 per frame), more deaths (29 per video) and more deaths without dead boxes. Video 160 belongs to no split and has no images.

Sources:
- [TransientTrack, arXiv 2512.01885](https://arxiv.org/pdf/2512.01885)
- [bozeklab/TransientTrack on GitHub](https://github.com/bozeklab/TransientTrack)
