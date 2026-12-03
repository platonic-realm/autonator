# Histo-Miner (Sancéré et al.): paper, code, and the NucSeg / TumSeg datasets

Scope: what the annotations in Zenodo 15973142 mean, how they are stored, and the reference scores of the
banned in-domain models (SCC Hovernet, SCC Segmenter). Sources read: arXiv HTML v1, v2 and v3 [1-3], PLOS Comp Biol
version [4], PMC copy [5], Zenodo dataset record and API [6], Zenodo "extra data" record [7], GitHub repo
`bozeklab/histo-miner` at commit c11499e [8], its hover_net submodule (`lucas-sancere/hover_net`, branch
`histo-miner-submodule`, commit cebdd81) [9], its mmsegmentation submodule (commit f1f99f9) [10], and the Pisula et al.
cohort paper [11]. Ground-truth arrays were NOT downloaded or opened. Only the two small patient-ID CSVs (metadata) were read.

## 1. Publication facts
- Title (PLOS): "Histo-Miner: Deep learning based tissue features extraction pipeline from H&E whole slide images of
  cutaneous squamous cell carcinoma". Published "January 21, 2026", "PLoS Comput Biol 22(1): e1013907" [4].
- The README warns: "The published work is missing 7 paragraphs from accepted manuscript that were lost during
  formatting". It points readers to the latest arXiv version instead [8]. **arXiv v3 is the most complete text** [3].
- Numbers changed between versions (Section 6). Cite v3 or PLOS for the SCC Segmenter scores.

## 2. NucSeg: how it was annotated

### What the paper says (v3 Methods, word for word [3])
> "In the images the nuclei contours were marked and assigned to five cell types: granulocytes, lymphocytes, plasma
> cells, stromal cells, and tumor cells. 1,707 H&E non-overlapping patches of 256x256 pixels, with 40x and 20x
> resolutions, have been manually annotated by two pathology experts. To ensure annotation consistency across the
> distributed workflow, ambiguous morphological patterns were subjected to joint consensus review and compared to IHC
> staining on validation slides. 47,392 nuclei were labeled (classified and segmented) in total (3,135 granulocytes,
> 12,263 lymphocytes, 3,271 plasma cells, 11,526 stromal cells, 17,197 tumor cells)"

- The source is "21 WSIs of H&E-stained tissue sections of 20 cSCC patients from the University Hospital Cologne". The
  images were "acquired using a NanoZoomer Slide Scanner (Hamamatsu)" [5].
- Acknowledgement: "Christian Knetschowsky for the annotations of segmentation maps of NucSeg dataset" [3][5]. This
  suggests one person drew the contours and the two pathology experts assigned classes. That reading is an inference;
  the paper does not split the roles.

### What is NOT stated anywhere I could find (paper v1-v3, PLOS, Zenodo, README)
- **Annotation software.** QuPath is not named for NucSeg. The repo does contain QuPath Groovy tile exporters with a label
  map that matches the class order (Section 3), so QuPath is likely but unconfirmed [8].
- **Morphological definitions of the classes.** There are none. The paper does not say what "stromal" includes
  (fibroblasts, endothelial cells, smooth muscle, adipocytes, melanocytes); "fibroblast", "endothelial" and
  "keratinocyte" do not appear in the v2 or v3 text [2][3].
  - Indirect hint only: the IHC validation used "Myeloperoxidase (Mypo; granulocytes), CD3 (lymphocytes), CD79a (plasma
    cells), CD10 (stromal cells) and p40 (tumor cells)" [3].
  - CD10 marks dermal fibroblast-like stroma, so "stromal" ≈ mesenchymal/fibroblastic stromal cells. This is our
    inference.
  - "Granulocytes" is validated only by MPO (neutrophils). Eosinophils are not mentioned.
- **How keratinocytes of normal epidermis are labelled.** There is no "epithelial" class in NucSeg (5 classes only), and
  no rule is given.
  - The pipeline instead relabels after the fact: "all the nuclei predicted as tumor cells outside of the predicted tumor
    regions are reclassified as healthy epithelial" [5].
  - Discussion: "morphologies of those two cell types were indistinguishable in a skin H&E-stained sample if considered
    in isolation" [3].
  - **Implication (inference):** normal keratinocytes, if they appear in NucSeg patches, were probably labelled "tumor".
    Otherwise they were left unlabelled; there was no other class to put them in. This is undocumented.
- **Whether every nucleus in a patch is labelled.** Not stated. Zenodo calls the background "0 is background" and gives no
  "ignore" value [6].
  - The UncuratedSCC description implies NucSeg is the "curated" version, with labels "corrected by human experts" [3].
  - Exhaustiveness is unconfirmed.
- **Patch selection, inter-annotator agreement, and per-patch WSI provenance.** Not reported.
- **Pixel size.** Not stated in the text. Indirect evidence:
  - Fig. 3b labels 256-px NucSeg crops as "64 µm", which implies about 0.25 µm/px for the 40x crops shown [3] (figure
    image `dataset_figures_main_v2.png`).
  - The code comments `default_tumormargin: 4338` as "1000 micro meters for the 40x WSIs", i.e. 0.2305 µm/px at
    40x [8] (`configs/histo_miner_pipeline.yml`).
  - So expect about 0.23 µm/px (40x) and about 0.46 µm/px (20x) for the NanoZoomer scans. The 20x value is extrapolated,
    not stated.

### 20x vs 40x
- Zenodo: "The resolutions of the images are a mix of 40x and 20x (see IV. Patient IDs for more information)" [6].
- Every patch is 256x256 px whatever its magnification, so a **20x patch covers roughly twice the field (about
  128 µm) and its nuclei are about half the pixel diameter.** The paper describes no rescaling. Any SAM/size prior must be
  set per patch using the CSV.
- `NucSeg_PatientID.csv` (read; metadata only, delimiter `;`, columns `image.name;patientID;resolution`) [6]:
  - It has **21 rows (nucseg_1..nucseg_21), 18 unique patient IDs, 14 at 40x and 7 at 20x.** The 20x images are
    nucseg_14, 16, 17, 18, 19, 20 and 21.
  - This conflicts with Zenodo's prose ("24WSIs of 20 cSCC patients") and with Fig. 3a (24 WSIs, 20 patients).
  - The paper text says "21 WSIs ... of 20 cSCC patients" [5].
  - Treat the 24/20 versus 21/18 discrepancy as unresolved.
  - Patch file names presumably encode the source WSI. Verify this on Lyn.

### UncuratedSCC
Its labels were produced semi-automatically: "the segmentation and classification were mostly automatized and not
fully corrected by human experts" [3]. Zenodo says it is "not recommanded to use this dataset for training, only for
pre-training" [6]. It shares the NucSeg patients, so it falls under the ban on using GT-derived material (our decision;
not stated by the authors).

## 3. File layout and class indices

### Zenodo description (word for word [6])
> "The channels of the arrays are [RGB, inst, type] where: 'RGB' is the 3 channels raw image; 'inst' is the instance
> segmentation ground truth: every pixel range from 0 to N, where 0 is background and N is the number of nuclear
> instances; 'type' is the nuclear type ground truth: every pixel ranges from 0-K, where 0 is background and K is the
> number of classes."
> "In this case the 'RGB', 'inst', 'type' data are saved in numpy format in different folders (RawImages,
> InstanceMaps, ClassMaps). For instance the user can apply the functions save2dnpy_2png and save3dnpy_2png from
> histo_miner.utils.filemanagement to generate PNG from these files. The dataset contains 1,707 H&E non-overlapping
> patches of 256x256 pixels with no overlap."

- File list [6]:

  | File | Size |
  |---|---|
  | NucSeg.zip (5-D HoVer-Net format, 6,816 patches of 560x560, 70 % overlap) | 6.9 GB |
  | NucSeg_OriginalFormat.zip | 312.1 MB |
  | NucSeg_PatientID.csv | 475 B |
  | TumSeg.zip | 1.3 GB |
  | TumSeg_PatientID.csv | 3.8 kB |
  | UncuratedSCC.zip | 6.0 GB |

  Licence: CC BY-NC-SA 4.0.
- The paper's training description says "5,968 ... + 848 ... patches of size 540x540". Zenodo says 560x560. They differ
  (5,968 + 848 = 6,816) [3][6].
- In the 5-D HoVer-Net format, channel 3 is inst and channel 4 is type. The evaluation script reads
  `gtnpy_hvnformat[:, :, 3]` (instances) and `[:, :, 4]` (classes) [8] (`scripts/evaluations/evaluate_hovernet.py`).

### Class index → name (consistent across four code sources)

| idx | name |
|---|---|
| 0 | background |
| 1 | granulocyte |
| 2 | lymphocyte |
| 3 | plasma cell |
| 4 | stromal |
| 5 | tumor |
| (6) | epithelial, non-neoplastic; produced only by post-processing and never in NucSeg GT |

Evidence:
- `type_info_SCC.json` in the hover_net submodule [9]:
  `"0": ["nolabe",[0,0,0]], "1": ["granul",[0,0,255]], "2": ["lympho",[0,255,0]], "3": ["plasma",[0,255,255]], "4": ["stroma",[102,0,204]], "5": ["tumor",[255,0,0]]`.
- `src/histo_miner/dataset_utils.py::count_cells` reads `ClassMaps` (.npy) and `InstanceMaps` (.npy) with the same file
  names [8]:
  - It takes the class at each instance's centroid, ignores 0, and counts values 1..5 under the CSV header
    `["Image", "Granulocyte", "Lymphocyte", "Plasma", "Stromal", "Tumor"]`.
  - It is the authors' tool for the per-class totals, so it directly ties ClassMaps values 1..5 to that order.
- QuPath exporter `visualization/qupath_scripts/helpers/tile_extractor_annotations_only.groovy` [8]:
  `.backgroundLabel(0)`, `'Granulocyte',1`, `'Lymphocyte',2`, `'Plasma',3`, `'Stroma',4`, `'Tumor',5`,
  `'Epithelial',6 //none neoplastic`.
- Pipeline config [8]: `classnames: ['Granulocyte','Lymphocyte','Plasma','Stroma','Tumor','Epithelial']`, with values 1..6.

### dtype
- Not documented.
- `save2dnpy_2png(file, savename, more_than_8bits=False)` [8] does
  `np.load → astype(int) → astype('uint32' if more_than_8bits else 'uint8') → PIL save`.
  - The flag exists because instance maps can exceed 255 ids. Calling it with the default on an InstanceMap that has
    more than 255 nuclei would wrap ids silently.
  - The output PNG is written next to the input (`pathtofolder/savename.png`).
- `save3dnpy_2png(file, savename, indextoextract=0, make_rgbimage=False, more_than_8bits=False)` [8] slices `[:, :, :3]`.
  - With `make_rgbimage=True` it writes the RGB image (for RawImages).
  - Otherwise it writes a single channel `indextoextract`, named `savename_<idx>.png`.
  - RawImages are therefore H×W×≥3 arrays.
- **Action:** on Lyn, read only dtype, shape and max value of InstanceMaps/ClassMaps, never pixel content, and make our
  output writer match. Inference: write int32 instance maps and uint8 class maps in the same `.npy` layout.
  - Note: `count_cells` builds the path as `classmap_folder + name`, so the folder string needs a trailing slash.

### Instance/class consistency
- The evaluation and counting code assigns an instance's class from the class-map value **at the instance centroid** [8].
- Our outputs should therefore have class maps that are constant within each instance.

## 4. TumSeg

- Text (v3) [3]:
  > "we additionally assembled 144 WSIs of 125 cSCC patients from 3 medical centers - Bonn, Cologne and Munich. These
  > WSIs are a subset of the dataset described in [26]. All tumor regions were labeled by two pathology experts. The
  > WSIs were originally at resolution 40x and downsampled 32 times (reaching a final resolution of 1.25x) ... The
  > resulting image–tumor annotation pairs constitute our TumSeg dataset, more precisely, downsampled WSIs and the
  > binary segmentation masks of their tumor regions."
- [26] is the Pisula et al. cSCC progression cohort [11]. That paper does not describe tumour annotation either: it used
  the Segmenter model for tumour regions [11].
- **No definition of "tumour region" is given anywhere**: whether in-situ components, keratin pearls/keratin, necrosis,
  ulcer crust, or peritumoural stroma are included. Fig. 3a lists the annotation type as "Tumor Contour" (figure
  image) [3].
  - Fig. 3a also says "Patients 12" for TumSeg, which contradicts the 125 in the text. This is probably a typo in the
    figure.
- Labels in the training code (mmsegmentation `MCskinDataset184`) [10]:
  - `CLASSES = ('background', 'tissue')`, `PALETTE = [[0,0,0],[255,255,255]]`, `reduce_zero_label=False`.
  - Images `.tif`, masks `.png`.
  - So the training mask encoding is **0 = background/non-tumour, 1 = tumour**.
  - Ignore/pad value 255 is used only for padding (`seg_pad_val=255`).
  - The pipeline post-processing remaps segmenter output values `[1, 2] → [0, 255]` (`values2change`/`newvalues`), so
    predicted maps are 0/255 PNGs [8].
  - The encoding of the masks as distributed in `TumSeg.zip` (0/1 or 0/255, PNG vs TIF) is **not documented**. Check
    `np.unique` on Lyn.
- `TumSeg_PatientID.csv` (read; `;`-delimited, `WSI_sample;Patient_ID;Tumor`) [6]:
  - 144 slides (tumseg_1..144), 125 unique patients.
  - **`Tumor` = Yes for 127, No for 17 slides.** Expect 17 all-background masks, and handle empty-mask scoring
    (IoU undefined) explicitly.
  - Patient prefixes: nreccol 54, reccol 52, nrecbon 13, nrecmun 13, recmun 12 (Cologne/Bonn/Munich).
  - "rec/nrec" plausibly means recurrence/non-recurrence, from the progression cohort [11]. That is an inference.
- Downsampling: mask is to WSI as 1:32. The config states `maskmap_downfactor: 32 ... In the original work this is fixed
  to 32` [8]. At about 0.23 µm/px at 40x, 1.25x ≈ 7.4 µm/px (derived).
- Splits: "trained on randomly chosen 115 slides of TumSeg dataset ... The validation set contained 29 slides". There is
  a separate test set of "32 slides from 25 patients (patients not present in the training and validation sets)" [3].
  - That test set is a different Zenodo record: `TumSeg-test.zip` (347.5 MB) in record 17709188, "TumSeg test set used
    to evaluate SCC Segmenter, patient IDs for the slides, as well as SCC Segmenter inference results on this test
    set" [7].
  - **Those inference results are outputs of a banned model. Do not download them into the annotation workspace.**

## 5. Models (banned for us; listed for context)
- **SCC Hovernet:** HoVer-Net ("fast" mode, 256→164 px), encoder "pretrained on ImageNet 21k", then 150 epochs of
  pre-training on UncuratedSCC, then 250 epochs on NucSeg, on "2 80GB A100" [3][9]. 52.2M parameters (Fig. 4a).
  Weights: Zenodo 10.5281/zenodo.13970197 [4].
- **SCC Segmenter:** Segmenter "Seg-L-Mask/16", ImageNet-1k mean/std normalisation, crop 640, `img_scale=(2560, 640)`
  [5][10].
- Pre-trained HoVer-Net/CellViT trained on PanNuke "are not able to recognize healthy epithelial, and classify most of
  the[m]" as tumour (Suppl. Fig 1) [2]. PanNuke also "does not include granulocytes and plasma cells" [2]. **Off-the-shelf
  PanNuke models cannot produce 3 of our 5 classes reliably, so the classification step must come from our agent.**

## 6. Reference performance (all on NucSeg/TumSeg validation or test; models trained on the data)

### SCC Hovernet vs CellViT, all trained on NucSeg (Fig. 4a table, read from figure image `validation_fig3.png` [3])

| | CellViT256 | CellViT-SAM-B | SCC Hovernet |
|---|---|---|---|
| Params | 46.8M | 146.1M | 52.2M |
| PQ granulocytes | 0.354 | 0.464 | 0.464 |
| PQ lymphocytes | 0.524 | 0.521 | 0.578 |
| PQ plasma | 0.460 | 0.502 | 0.565 |
| PQ stroma | 0.582 | 0.622 | 0.586 |
| PQ tumor | 0.603 | 0.650 | 0.650 |
| **mPQ** | 0.505 | 0.552 | **0.569** |
| F1 granulocytes | 0.825 | 0.844 | 0.899 |
| F1 lymphocytes | 0.846 | 0.853 | 0.803 |
| F1 plasma | 0.760 | 0.772 | 0.818 |
| F1 stroma | 0.797 | 0.824 | 0.743 |
| F1 tumor | 0.922 | 0.935 | 0.899 |
| **mean F1** | 0.825 | 0.846 | 0.832 |

- Text: "average of F1 over all classes is 0.825 for CellViT256, 0.846 for CellViT-SAM-B and 0.832 for SCC Hovernet" [3].
  Abstract: "mPQ of 0.569 ... macro-averaged F1 of 0.832" [5].
- **F1 is classification-only**: "considering only detected and paired cells (prediction and groundtruth)" [3]. Pairing
  is at IoU 0.5 (`pairing_cells(..., match_iou=0.5)`) [8]. It is not a detection F1.
- Confusion matrix of SCC Hovernet on validation (row-normalised, counts in brackets; Fig. 4b) [3]:

  | GT \ Pred | granu | lympho | plasma | stroma | tumor |
  |---|---|---|---|---|---|
  | granu | 0.86 (315) | 0.06 (22) | 0.01 (3) | 0.04 (16) | 0.02 (9) |
  | lympho | 0.03 (34) | 0.82 (1084) | 0.04 (52) | 0.10 (137) | 0.01 (11) |
  | plasma | 0.01 (6) | 0.10 (53) | 0.74 (373) | 0.14 (71) | 0.00 (2) |
  | stroma | 0.01 (15) | 0.06 (88) | 0.02 (34) | 0.79 (1094) | 0.11 (153) |
  | tumor | 0.01 (9) | 0.00 (6) | 0.00 (2) | 0.05 (79) | 0.94 (1419) |

  The main confusions are stroma↔tumour, lymph↔stroma, and plasma→stroma/lymph.
- **No Dice, AJI, bPQ or detection F1 is reported.** The authors argue that PQ is preferable to DICE2/AJI [2].
- **PQ protocol caveat** (`evaluate_hovernet.py` [8]):
  - PQ is computed **per patch and per class, then averaged over patches**.
  - A class absent from the GT patch is skipped. A class present in GT but absent from the prediction scores 0.
  - Patches are the 540/560-px validation tiles with 70 % overlap (848 tiles).
  - This is not the dataset-level PQ of the PanNuke/CoNIC convention. **Use the same per-patch protocol on the 256-px
    OriginalFormat patches if we want comparability, and report both.**
- Validation split: the 848 validation tiles were not overlapping the training tiles ("No tiles were overlapping between
  the train and validation sets") [3]. A patient-level split is not stated.

### SCC Segmenter
- **v3/PLOS, held-out test set (32 slides, 25 patients)** [3][5]: "IoU_tissue = 0.852, mIoU = 0.907, Acc_tissue =
  0.892, and average accuracy mAcc = 0.969".
- **v1/v2, on the 29-slide validation set** ("there is no held-out set available") [1][2]: IoU_tissue = 0.800,
  mIoU = 0.884, Acc_tissue = 0.837, mAcc = 0.957.
- mIoU is the mean of the background and tumour IoU (2 classes), so tumour IoU is the stricter number. **Use IoU_tissue
  (0.80 to 0.85) as the reference.**
- Dice is not reported. The equivalent Dice for IoU 0.852 is 2·0.852/1.852 ≈ 0.920, and for 0.800 it is ≈ 0.889. Both
  are derived values.

## 7. Decision-relevant takeaways for autonator
1. Class order 1..5 = granulocyte, lymphocyte, plasma, stromal, tumor; 0 = background. Output `.npy` instance + class
   maps per patch, with the class map constant per instance.
2. NucSeg has no "normal epithelium" class. Labelling normal keratinocytes as tumor most likely matches GT
   (undocumented), and the authors themselves concede the two are indistinguishable in isolation.
3. "Stromal" is undefined. The only anchor is CD10 IHC, i.e. fibroblast-like stromal cells. Endothelial cells and other
   mesenchymal nuclei are probably "stromal" because there is no other bucket (inference).
4. Read magnification per WSI from `NucSeg_PatientID.csv`. Expect nuclei to be about 2× smaller in pixels at 20x. Pixel
   size is about 0.23 µm (40x) and about 0.46 µm (20x).
5. TumSeg: binary masks at 1.25x (about 7.4 µm/px). 17/144 slides have no tumour. The definition of "tumour region" is
   unpublished.
6. Reference ceilings (fully supervised, in-domain): mPQ 0.569; classification F1 0.83; tumour IoU 0.80 to 0.85.

## References
1. arXiv 2505.04672v1 (HTML): https://arxiv.org/html/2505.04672v1
2. arXiv 2505.04672v2 (HTML): https://arxiv.org/html/2505.04672v2
3. arXiv 2505.04672v3 (HTML; Fig. 3/4 images at https://arxiv.org/html/2505.04672v3/dataset_figures_main_v2.png and
   https://arxiv.org/html/2505.04672v3/validation_fig3.png): https://arxiv.org/html/2505.04672v3
4. PLOS Comput Biol 22(1): e1013907 (2026): https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013907
5. PMC copy: https://pmc.ncbi.nlm.nih.gov/articles/PMC12854473/
6. Zenodo record 15973142 "Histo-Miner: NucSeg and TumSeg datasets" v2 (incl. NucSeg_PatientID.csv,
   TumSeg_PatientID.csv): https://zenodo.org/records/15973142 ; API: https://zenodo.org/api/records/15973142
7. Zenodo "Extra data for Histo-Miner Repository" (TumSeg test set), latest version 17709188:
   https://zenodo.org/api/records/15836084/versions/latest
8. GitHub bozeklab/histo-miner (commit c11499e): https://github.com/bozeklab/histo-miner ;
   files: src/histo_miner/utils/filemanagment.py, src/histo_miner/dataset_utils.py, src/histo_miner/segmenter_utils.py,
   configs/histo_miner_pipeline.yml, scripts/evaluations/evaluate_hovernet.py,
   visualization/qupath_scripts/helpers/tile_extractor_annotations_only.groovy
   (note: the module is spelled `filemanagment`, not `filemanagement`)
9. hover_net submodule: https://github.com/lucas-sancere/hover_net/tree/histo-miner-submodule (type_info_SCC.json, config.py)
10. mmsegmentation submodule: https://github.com/lucas-sancere/mmsegmentation/tree/histo-miner-submodule
    (mmseg/datasets/MCsccskin184.py, configs/_base_/datasets/mc_sccskin184.py)
11. Pisula et al., npj Precis Oncol 2025 (TumSeg source cohort): https://pmc.ncbi.nlm.nih.gov/articles/PMC12206231/
