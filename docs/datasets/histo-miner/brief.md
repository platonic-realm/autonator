# Brief: histo-miner

Written after the fact from what was known when the dataset was annotated (docs/decisions, the protocols in this
folder and the literature notes); the dataset was handed over before the brief standard existed.

## Data
Histo-Miner (Sancéré et al.), Zenodo record 15973142, cutaneous squamous cell carcinoma (cSCC) H&E.
On the lab cluster: `$AUTONATOR_LAB_ROOT/data/histominer/` (`raw/` the downloaded archives and patient CSVs,
`nucseg/NucSeg_OriginalFormat/{Train,Val}/RawImages` and `tumseg/TumSeg/{Train,Val}/images`).
- NucSeg (original format): 1,706 tiles of 256 x 256 px (1,494 Train + 212 Val; Zenodo says 1,707), from 91
  regions of 21 slides; tile names `nucseg_<slide>_Region<r>_tile<t>`.
- TumSeg: 144 slide thumbnails at 1.25x (115 Train + 29 Val).
- Annotated samples: the dataset ships expert InstanceMaps/ClassMaps and TumSeg masks. They are held out as
  ground truth and are never shown to the annotating agent (blind protocol, see Notes). The agent works from the
  paper's definitions only.

## Imaging
Brightfield H&E whole-slide scans (Hamamatsu NanoZoomer), RGB. NucSeg tiles at 40x or 20x (the magnification
column of `NucSeg_PatientID.csv` is allowed as acquisition metadata); 20x regions are upscaled x2 to about
0.25 um/px for segmentation. TumSeg thumbnails at 1.25x. 2D.

## What to annotate
- NucSeg: every nucleus as an instance outline with one of five classes: granulocyte, lymphocyte, plasma cell,
  stromal cell, tumour cell. "Tumour" covers every keratinocyte nucleus, normal epidermis included; cells without
  a class of their own (macrophages, mast cells, melanocytes, endothelium) count as stromal.
- TumSeg: the tumour region of each slide thumbnail (binary).
- Not annotated: `NucSeg.zip` (the same nuclei as overlapping HoVer-Net tiles) and `UncuratedSCC`.

## Literature
- Sancéré et al., Histo-Miner, PLoS Comput Biol 22(1): e1013907 (2026); arXiv v3 is the most complete text.
- Code: github.com/bozeklab/histo-miner. Dataset: doi 10.5281/zenodo.15973142.
- cSCC and skin H&E morphology references: `literature-cscc-he-morphology.md`; dataset notes:
  `literature-histo-miner.md`.

## Output
The dataset's own format: `NucSeg_OriginalFormat/{Train,Val}/{RawImages,InstanceMaps,ClassMaps}` (npy, int32;
class index order background, granulocyte, lymphocyte, plasma, stromal, tumor) and
`TumSeg/{Train,Val}/{images,annotations}` (png, 1 = tumour).

## Notes
- Blind protocol: ground-truth maps and the TumSeg `Tumor` column are read only by
  `autonator_lab.histo_miner.evaluate`, after an annotation is frozen.
- Banned: Histo-Miner's own models (SCC-HoVer-Net, SCC-Segmenter), anything trained on this dataset, and the
  TumSeg test predictions (Zenodo 17709188). Public models trained on other data are allowed for outlines.
- The product is the annotation itself: no classifier is trained on the agent's labels.
- Reviewer (dermatology) feedback on release 1: nucleus vs cell confusion, doubtful plasma cells, detached-cell
  artefacts, some tiles undecidable without context; tumour regions mostly good, one too large.
