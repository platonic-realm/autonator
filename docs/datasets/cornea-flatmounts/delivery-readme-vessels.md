# vessels_autonator

Blood-vessel masks for every blood-vessel image (C0001) of the share, in the format of Dataset/*/ground_trues:
RGBA PNG, full resolution, white = vessel. masks/Mathilde-Flatmounts/ and masks/Dataset/.

- Model: a 2D U-Net trained on the Dataset vessel labels (43 images), at half resolution.
- v3 (fewer false positives): more background in training, threshold 0.6, vessels kept only inside the cornea
  polygon, air-bubble edges (smooth unbranched arcs) and specks removed. Held-out check (5 Dataset/val images
  never trained on), against those labels: precision 0.91 (v1 0.81), recall 0.86, Dice 0.89, centre-line F1 0.91.
- Like the training labels, the masks cover the new vessels inside the cornea; the large limbal and peripheral
  vessels are mostly left out.
