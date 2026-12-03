# Brief: cornea-flatmounts

Written after the fact from the dataset author's explanation (on the cluster:
`$AUTONATOR_LAB_ROOT/data/cornea/explanation.md`), his corrections (`author-corrections.md`) and the conventions
in this folder.

## Data
Mouse corneal flatmounts from the lab's collaborator (sciebo share), on the lab cluster in
`$AUTONATOR_LAB_ROOT/data/cornea/`: `Mathilde-Flatmounts/` (suture series E13, E24, E27 and HRKPL series E22, E28;
blood and lymphatic vessel channels), `Mathilde-Naive-Flatmount-Corneas/` (naive eyes, lymphatic stain only,
names ending in Ly), `Dataset/` (the author's nnU-Net training set: `images`, `ground_trues` vessel masks,
`Cornea` masks), `example_fur_Arash/` (cornea outline examples as LabelMe JSON). 406 eyes in total.
Annotated samples: 33 eyes with the author's cornea outline (LabelMe polygons or Dataset masks); vessel masks
in `Dataset/*/ground_trues` ("far from perfect", per the author).

## Imaging
Fluorescence microscopy of flattened corneas (cut into 3-5 petals, a clover), large 2D images (about 3800 px
across). File suffix C0001 = blood vessels, C0002/C0003 = lymphatic vessels. Contrast varies strongly: dim,
over-exposed and low-contrast regions; air bubbles; torn edges.

## What to annotate
- The cornea: everything inside the limbus, one polygon per eye. The limbus is marked by a prominent vessel
  running parallel to the border of the sample; it can be blurred, over-exposed, low in contrast or missing.
- Blood vessels inside the cornea (C0001 channel), as a mask. Vessels grow in from the limbus and are connected.
- Lymphatic vessels: wanted later (not yet annotated).

## Literature
Corneal neovascularisation and angiogenic privilege; suture-induced and HRK-induced neovascularisation models;
the author's explanation of the images. The rules distilled from his corrections: `outline-rules-from-author.md`.

## Output
As the samples: one LabelMe JSON per image with a polygon labelled "cornea" in full-resolution pixels; vessel
masks as RGBA PNG like `Dataset/*/ground_trues` (white = vessel). Per sample, as the author asked:
`<folder>/<eye>/<eye>_Cornea[_<channel>].json`, `<eye>_Vessels_mask.png` and overlay PNGs.

## Notes
- Ly eyes: the limbus is a texture change (round dots inside, elongated bright cells outside).
- The outer band outside the cornea has a fairly homogeneous width within an eye; never stop the outline at a
  change of brightness or vessel density; follow every cut notch to its tip.
- Vessels: dim vessels and vessels on bright background were missed by early versions; a vessel alone in the
  middle of the cornea is impossible.
