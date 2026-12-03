# EM tool check against the expert cristae labels (2026-11-30)

Development measurements of the server's tools on the Jurkat cristae data (10 mitochondria labelled by
Martim; 2 labelled twice for mito70). Not part of the annotating agent's inputs.

- The experts drew in x-z planes (planes of constant y, Janelia order) for 8 of 9 files and in z planes for
  mito70; labels are smooth in the drawing plane and streaky across it. Scores below use each file's drawing
  plane. Critic views for this task should include that plane.
- Metric: membrane F1 with 2-pixel tolerance, ignore label excluded, 6 planes per mitochondrion (54 planes).

| method | precision | recall | F1 |
|---|---|---|---|
| rim of the SAM 2.1 mask only | 0.76 | 0.34 | 0.44 |
| rim + ridges (sigma 2.5, smoothing 2, threshold 0.06) | 0.75 | 0.90 | 0.81 |
| second annotator vs Martim, mito70 (human reference) | 0.94-0.96 | 0.96-0.98 | 0.95-0.97 |

- SAM 2.1 with an oracle box and point outlines the mitochondrion well by eye; IoU against the filled expert
  membrane is 0.77 on average, limited partly by how that region is rebuilt from open membrane outlines.
- The gap to the human reference is mostly precision: ridges also fire on grain and dark matrix inside the
  mitochondrion. Next lever: fine-tuning SAM (or a small membrane model) on the few expert examples the user
  provides, and better ridge cleanup.

## Whole volume, round 1 (2026-11-30 evening)
- Final models: U-Net and SAM 2.1 + LoRA trained on the 8 x-z expert mitochondria, averaged; applied to all 149
  MitoEM 2.0 mitochondria in x-z planes, kept within 3 px of the (upscaled 16 nm) ME2 mask.
- Sanity: membrane fraction per mitochondrion median 0.52 (expert 0.27-0.65); no empty or flooded objects.
- Critic round 1 (2 independent critics, 12 places, x-z and x-y): mean 6.6, lowest 3.5; places with a
  mitochondrion 3.3-6.7, empty places 8.3-10. The critics agree closely (per item within 0.7).
- Their main findings: (1) straight cuts where the blocky ME2 mask ends (outer membranes and cristae cut off),
  (2) lines thicker than the expert's and blobs filling the matrix, (3) a mitochondrion missing from ME2 left
  unlabelled, (4) stray labels on dark cytoplasm next to mitochondria.
- Delivered (round 1, not final): runs/em/export_v1/cristae_labels, one npz per mitochondrion in the received
  format; the 9 expert mitochondria are the expert files copied.

## Round 2
- Models retrained with a 40 px loss margin, unlabelled neighbouring mitochondria excluded; applied to the 140
  mitochondria without expert labels, mask 16 px around ME2, threshold 0.6, round-1 output replaced.
- Membrane fraction median 0.44 (round 1 0.52); one sparse object (52, 0.14).
- Critic round 2 (new sample): mean 6.2, lowest 2.5; places with a mitochondrion 2.3-7.7, empty places 6-10.
  Not better than round 1 (6.6; different samples). Findings: matrix still filled with blobs, lines 10-25
  voxels wide, labels now also on ER and neighbouring membranes (the looser mask), x-z and x-y views
  disagree. Export v2: runs/em/export_v2/cristae_labels.

## Critic calibration (blind)
- With the first rubric the critics gave the expert's own labels about 4.5/10 (contaminated scenes and a wrong
  line width in the rubric: the expert draws 10-15 voxel bands).
- Corrected rubric (expert width; judge the centre mitochondrion; no deduction for plane-to-plane jitter in x-y),
  expert-only reference task, 24 places mixed blind (12 expert, 12 ours, titles removed):
  expert 6.3; ours 6.8 on places with a mitochondrion (7.6 with 3 correctly empty places). Critics agree within
  0.43 per item. A 9 is not reached by the expert either; the bar should be relative to the expert's score.
- Round 3 of the whole volume: probabilities smoothed over +-2 planes, components < 15 px removed, mask 8 px,
  threshold 0.5 (held-out Dice 0.71 -> 0.74).
