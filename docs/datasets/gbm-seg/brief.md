# Brief: gbm-seg

Written after the fact from the convention in this folder.

## Data
3D confocal volumes of mouse glomeruli as TIFF (Z x C x Y x X), on the lab cluster in
`$AUTONATOR_LAB_ROOT/data/gbm/`:
- `ds_test_unlabeled/ds_test_unlabeled/`: 62 volumes without labels (the volumes annotated).
- `ds_train/ds_train/`: 12 volumes with a GBM label as channel 3.
- `ds_test_labeled/ds_test_labeled/<expert>/`: 6 x 4 x 512 x 512 crops of three test volumes
  (AUY380.Series004, BDP669.Series008, CKM105.Series002), each labelled by three experts.

## Imaging
Confocal, 2048 x 2048 px per slice, three stains: channel 0 nephrin (podocyte slit diaphragm, a punctate line
just outside the GBM), channel 1 collagen IV (GBM, mesangial matrix, Bowman's capsule), channel 2 WGA
(glycocalyx and cell surfaces). Series include wild type and podocin-mutant (BDP) animals and swollen NCW
samples. 3D.

## What to annotate
The glomerular basement membrane (GBM) of the peripheral capillary loops in every slice of every volume, as a
band; mesangial matrix and Bowman's capsule excluded. Definition from the biology: `convention.md`.

## Literature
Standard glomerular anatomy and basement-membrane biology (collagen IV alpha3/4/5 network of the mature GBM,
podocyte foot processes and nephrin slit diaphragms on its outer side, fenestrated endothelium on its inner
side); the reasoning used is written out in `convention.md`.

## Output
As `ds_train`: one TIFF per volume with the received name, Z x 4 x H x W uint8 (nephrin, collagen IV, WGA, GBM
label 0/255); also label-only TIFFs.

## Notes
- The three experts agree poorly with each other (Dice 0.58-0.77 pairwise on the labelled crops), so the
  annotation follows the literature definition, not any one expert.
- Swollen samples put the nephrin line 20-40 px out; volumes without usable nephrin (podocin mutants) leave
  lumens without the layer-order evidence.
