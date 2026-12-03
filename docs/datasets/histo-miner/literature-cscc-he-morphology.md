# cSCC on H&E: an annotation guide for the Histo-Miner NucSeg / TumSeg classes

Purpose: the biology and histology an annotating agent needs to label Histo-Miner NucSeg (5 nucleus classes) and
TumSeg (tumour-region masks at 1.25x) by eye, with no ground truth. Facts carry citations [n]. Lines marked
**(inference)** are my own derivations or rules of thumb, not taken from a source. Pixel numbers are computed from
the cited µm values as d_px = d_µm / mpp and A_px = A_µm² / mpp². Companion notes: `histo-miner.md` (dataset
facts, label maps, mpp) and `tools.md`.

## 0. Dataset facts that decide the labelling policy

- NucSeg: "1,707 H&E non-overlapping patches of 256x256 pixels, with 40x and 20x resolutions". The nuclei were
  "manually annotated by two pathology experts", and "ambiguous morphological patterns were subjected to joint
  consensus review and compared to IHC staining on validation slides" [1]. The IHC panel was "CD79a (plasma cells),
  CD10 (stromal cells) and p40 (tumor cells)", plus myeloperoxidase (granulocytes) and CD3 (lymphocytes) [2].
  The paper gives no written morphological class definitions [1][2].
- **The "tumor cells" class is in practice "all epithelial (keratinocyte) nuclei".** A follow-up paper from the
  same group says the Histo-Miner model sorts cells into five types, with "epithelial cells (without
  distinguishing between healthy and tumor cells)" [3]. Histo-Miner's post-processing reclassifies "all the
  nuclei predicted as tumor cells outside of the predicted tumor regions ... as healthy epithelial" [2]. The same
  group states that healthy and tumour keratinocytes "show very similar morphologies and are challenging to
  discriminate", and that pathologists rely on "the global tissue architecture, overall composition, and on the
  surrounding cells" [3]. **Policy (inference): give every keratinocyte nucleus, including normal epidermis,
  adnexal epithelium and actinic keratosis, the label `tumor`.** None of the 5 classes is a better fit.
- Classes with no slot: macrophages/histiocytes, mast cells, melanocytes, adipocytes, nerve, RBCs. Section 4 covers
  how to handle them.
- Reported difficulty: SCC-HoVer-Net classifies tumour cells correctly 94% of the time. "The worst classification
  accuracy is of plasma cells: 74%" [1][2]. Expect plasma cells and granulocytes to be the hard classes.
- Resolution: neither the paper nor Zenodo states the mpp [1][4]. `histo-miner.md` derives about 0.23 µm/px at 40x
  (NanoZoomer) and about 0.46 µm/px at 20x. A 50 px ≈ 11.5 µm threshold in [3] also implies about 0.23 µm/px.
  Standard Aperio scanners give "0.5 µm/pixel (20x objective equivalent) and 0.25 µm/pixel (40x objective
  equivalent)" [5]. This guide tabulates at 0.25 and 0.5. Multiply pixel diameters by 1.09 and areas by 1.18 for
  0.23/0.46 µm/px **(inference)**.
- **Per-patch scale calibration (inference):** because 40x and 20x patches are mixed and unlabelled, estimate the
  scale of each patch from internal standards. RBCs in sections measured 6.2 ± 0.3 µm diameter and 31.2 ± 2.0 µm²
  [6]. Small lymphocytes measure "about 6-9µm in diameter" [7]. At 0.25 µm/px an RBC is about 25 px across; at
  0.5 µm/px about 12 px. The median area of the darkest, roundest small nuclei separates the two scales by a factor
  of 4.

## 1. cSCC histology

### 1.1 Normal skin, the reference you must recognise
- The epidermis is a stratified keratinising squamous epithelium. Stratum basale is "a single layer of columnar or
  high cuboidal cells" with basophilic cytoplasm. Stratum spinosum has polyhedral keratinocytes "with a round to
  oval nuclei and prominent nucleoli" joined by desmosomes. The granular layer has "deeply basophilic"
  keratohyalin granules. The stratum corneum is anucleate keratin in a "basket weave pattern" [8].
- Melanocytes in the basal layer have "pale or clear cytoplasm, round dark nucleus" [8]. They have no NucSeg class.

### 1.2 Precursors: actinic keratosis (AK) and SCC in situ
- AK: atypical keratinocytes at the basal layer, alternating orthokeratosis/parakeratosis ("pink and blue", "flag
  sign") with sparing over adnexal ostia, and solar elastosis in the dermis. KIN I means atypia in the lower third,
  KIN II at least the lower two thirds, and KIN III full thickness, which is "equivalent to carcinoma in situ" [9].
  The German S3 guideline lists actinic elastosis and a usually marked inflammatory infiltrate among the required
  features [10].
- Bowen disease (SCC in situ): "dysplastic squamous cells throughout the thickness of the epidermis" with
  "pleomorphism, enlarged nuclei, and irregular nuclear membranes, with numerous mitoses". "The tumor cells do not
  infiltrate the underlying dermis" [11].
- Annotation consequence **(inference)**: AK/in situ nuclei are labelled `tumor` (see §0). For TumSeg, whether in
  situ disease counts as "tumour region" is not documented [2]. Default to masking only invasive tumour plus the
  directly continuous epidermal origin, and flag this as an open assumption.

### 1.3 Invasive cSCC
- Definition: a "proliferation of keratinocytes from the spinous (squamous) layer" that "goes beyond the basal
  membrane of the epidermis" [11]. "Typical SCC has nests of squamous epithelial cells arising from the epidermis
  and extending into the dermis", with "Variable keratinisation (keratin pearls etc)" [12].
- Cytology: "atypical keratinocytes with abundant eosinophilic or pink, glassy cytoplasm", parakeratosis,
  intercellular bridging, keratin pearls [13]. "The malignant cells are often large with abundant eosinophilic
  cytoplasm and a large, often vesicular, nucleus" [12].
- Architecture versus mimics: invasive SCC shows "asymmetric infiltrative architecture with irregular deep margin,
  keratin pearl formation, desmoplastic stromal response". Keratoacanthoma is "symmetric crateriform ... central
  keratin-filled crater" [14].
- Keratin pearls: concentric whorls of eosinophilic keratin, often "with retained nuclei (parakeratosis)" [15].
  **(inference)**: flattened, pyknotic nuclei inside pearls are still keratinocytes, so label them `tumor` if they
  are segmented at all. Anucleate keratin gets no instance.
- Dyskeratosis means single-cell premature keratinisation: individual cells with dense, hypereosinophilic cytoplasm
  and a shrunken, dark nucleus. Cassarino describes "single-cell keratinization and individual dyskeratotic cells"
  in acantholytic and clear-cell patterns [16, via search summary]. These look like apoptotic cells (§3.5).
- Grading is by differentiation and keratinisation. Well differentiated means "marked keratinization phenomena",
  keratin pearls and mitoses. Moderately differentiated means "marked cyto-nuclear atypia with rare occurrences of
  keratinization". Poorly differentiated means "No keratinization phenomena", "large pleomorphic nuclei with
  eosinophilic nucleoli, and numerous atypical mitoses" [11]. "There is considerable inter-observer variation in
  grading SCC" [12]. Measured nuclear area rises with grade: mean nuclear area was 40.5 px in G1, 41.1 px in G2
  and 51.1 px in G3, so G3 is about 26% larger than G1. The paper does not give an mpp [17].
- Variants:
  - Acantholytic: "pseudoglandular spaces and the phenomena of acantholysis" [11]. Detached, rounded
    keratinocytes float in the spaces. Label them `tumor`.
  - Spindle cell (sarcomatoid): squamous cells "lose their differentiation" and become spindle-shaped [11]. These
    are spindled keratinocytes "with no evidence of squamous differentiation or keratinization", and confirmation
    needs keratin or p40/p63 immunohistochemistry [15]. This is the main tumour-versus-stroma trap (§4).
  - Desmoplastic: "nests and strands surrounded by an intense desmoplastic stromal reaction". By definition about
    one third of the tumour is desmoplastic [14].
  - Clear cell: "Clear cells containing glycogen" [12]. Verrucous: "a well-differentiated variant" [11].
- Inflammation: "Adjacent to the tumoral plaques, there is an abundant polymorphic inflammatory infiltrate" [11].
  An inflammatory SCC pattern has a "Dense lymphocytic stromal infiltrate surrounding poorly differentiated squamous
  nests" [12].
- Ulceration and reactive change: "Benign epithelial changes seen in the context of ulceration, stasis changes or
  infection can mimic SCC" [12]. **(inference)**: ulcer beds contain fibrin, neutrophil-rich debris and granulation
  tissue with plump endothelium. Many granulocytes and endothelial nuclei are expected there, and few keratinocytes.
- Solar elastosis: pale grey-blue (basophilic), amorphous, fibrillar material in the upper dermis of sun-damaged
  skin, which is part of the AK picture [9][10]. It is acellular, so do not create instances on it **(inference)**.
  No primary source I could open describes its colour in detail.

### 1.4 Tumour-stroma interface
- The invasive front has irregular nests, cords and single cells in desmoplastic stroma [14]. "small nests and
  strands or single cells infiltrating a dermis which is fibrous and/or mucinous" describes the infiltrative
  pattern [14].
- **(inference)** Expect the class mix at the interface to be: tumour nuclei at the nest periphery (basaloid,
  palisaded, darker, higher N:C), then activated fibroblasts (plump spindle nuclei), then lymphocytes, plasma
  cells and scattered neutrophils/eosinophils in the stroma. Neutrophils can also sit inside nests, as
  intraepithelial microabscesses [16].

## 2. Tumour immune microenvironment (what to expect and where)
- Histo-Miner's motivation: lymphocyte infiltration predicts checkpoint-inhibitor response in cSCC. A high blood
  neutrophil-to-lymphocyte ratio is associated with worse prognosis. "very little is known about plasma cells in
  cSCC tumors, especially in conjunction with granulocytes" [1].
- Neutrophils: "High-risk CSCC is associated with increased numbers of both circulating and tumor resident
  populations of neutrophils and/or G-MDSC". Tumours at least 5 mm thick had more total and peritumoral CD66b+
  cells [18]. In mouse cSCC, tumour-associated neutrophils "progressively infiltrated precancerous and established
  cSCC lesions" [19].
- Eosinophils: tumour-associated tissue eosinophilia occurs in human and mouse cSCC [20]. It is "often seen in
  keratoacanthoma-type SCC" [21]. Eosinophils are part of the `granulocyte` class **(inference from the class
  name; the paper gives no explicit definition)**.
- Macrophages are increased in cSCC compared with normal skin [22]. They have no NucSeg class.
- B cells and plasma cells: tertiary lymphoid structures appear in the SCC microenvironment [23]. In head and neck
  SCC, IgA/IgG1 plasma cells within TLS correlate with better outcome [24]. **(inference)**: lymphoid aggregates
  contain mostly lymphocytes, with plasma cells concentrated at their edges and in perivascular stroma.

## 3. The five classes: morphology card per class

Sizes are cited where a source exists. Sources for cell or nucleus diameter in tissue sections are scarce.
Diameters from smears/cytology overestimate section profiles, because a section cuts through a nucleus at a random
height **(inference)**.

| class | nucleus (µm) | px @0.25 µm/px (d / area) | px @0.5 µm/px (d / area) | shape | chromatin | cytoplasm (H&E) |
|---|---|---|---|---|---|---|
| lymphocyte | cell 6-9 µm, nucleus nearly fills it [7]; nuclear diameter 4.95-6.47 µm (cytology) [25]; ≈ RBC size [6] | 20-32 / ~310-800 | 10-16 / ~80-200 | round, smooth | dense, dark, homogeneous | scant rim, basophilic |
| plasma cell | cell 14-20 µm [26]; nucleus size not found **(inference: about lymphocyte size or slightly larger)** | cell 56-80 | cell 28-40 | round, **eccentric** | coarse "cartwheel or clock face" [27] | abundant, basophilic/amphophilic, pale perinuclear Golgi zone ("hof") [27] |
| neutrophil | cell 12-14 µm [7] / 12-15 µm [28]; nucleus 2-5 lobes [7] / 3-5 segments [28] | cell 48-60; lobes ≈ small dark blobs | cell 24-30 | multilobed, lobes joined by thin strands | very dense | pale pink, granules unresolved [28] |
| eosinophil | cell 12-17 µm [7]; **bilobed** nucleus [7] | cell 48-68 | cell 24-34 | 2 lobes ("spectacles") | dense | bright red/orange granules, granules 1-1.5 µm [29] |
| stromal: fibroblast | aspect ratio 0.4-0.55, circularity 0.7-0.8 (NuCLS bootstrap heuristic) [30] | length often > 2x width | | spindle, tapered, often wavy [31] | fine, lighter staining [30] | inconspicuous, merges with pink collagen |
| stromal: endothelium | flat nucleus that bulges into the lumen [32]; plump when reactive [33] | | | elongated or ovoid, follows the lumen curve | fine | thin, lines an empty or RBC-filled lumen |
| stromal: smooth muscle | "elongated and cigar-shaped with blunted ends", corkscrew when contracted [34] | | | cigar, blunt | fine | eosinophilic/purplish-pink fibres in bundles [35] |
| tumour (keratinocyte) | tumour nuclear diameter 9.28-14.77 µm (cytology, not cSCC) [25]; area rises with grade [17] | 37-59 / ~1100-2750 | 19-30 / ~270-690 | round/oval to pleomorphic | vesicular, prominent nucleoli [8][12] | abundant eosinophilic "glassy" cytoplasm, intercellular bridges [13] |

Mantle-zone lymphoid nuclei measured about 38 µm² [6]. This fits a small-lymphocyte nuclear area of about
20-50 µm² **(inference)**.

### 3.1 Lymphocytes
- Small spherical nucleus "with abundant dark staining condensed chromatin" and "Not much cytoplasm ...
  basophilic" [7]. In tissue they are the darkest, most uniform, roundest small nuclei. They tend to cluster:
  "sTILs were the easiest to detect, likely owing to their hyperchromicity and tendency to aggregate" [30].
- Context: perivascular cuffs, band-like infiltrate under AK, around tumour nests, aggregates and TLS [11][12][23].

### 3.2 Plasma cells
- "eccentric nucleus", heterochromatin "in a characteristic cartwheel or clock face arrangement", basophilic
  cytoplasm with a pale zone corresponding to "an extensive Golgi apparatus" [27]. The cell is 14-20 µm [26].
- Main confusion: lymphocytes. "Lymphocytes and plasma cells, which often co-aggregate in lymphoplasmacytic
  clusters", were a source of interrater discordance in NuCLS [30]. Plasma cells are also the worst-classified
  NucSeg class (74%) [1].

### 3.3 Granulocytes (neutrophils + eosinophils, possibly occasional basophils)
- Neutrophils have a "multilobed" nucleus with 2-5 lobes and "salmon pink cytoplasm" [7]. Specific granules are too
  small to resolve, so the cytoplasm looks pale pink [28].
- Eosinophils have "only ... two lobes" and "large acidophilic specific granules" that "stain bright red, or
  reddish-purple" [7].
- In tissue, a neutrophil cut through only one or two lobes looks like one or two small, very dark, irregular
  fragments. Mixed with karyorrhectic debris in ulcers or microabscesses, it is easy to mistake for an apoptotic
  fragment **(inference)**. Context helps: neutrophils sit in vessels, ulcer beds, keratin plugs and intraepithelial
  microabscesses [16].

### 3.4 Stromal cells (fibroblasts, endothelial cells, smooth muscle, probably pericytes; IHC proxy CD10 [2])
- Fibroblasts: thin, flat, wavy nuclei lying between eosinophilic collagen fibres. Smooth-muscle nuclei are
  plumper and sit within bundles [31][35]. In NuCLS, fibroblasts were "demonstrably harder to detect" because of
  "relative sparsity and lighter nuclear staining" [30]. Expect missed instances. Activated or cancer-associated
  fibroblasts at the invasive front are plumper and larger, with visible nucleoli **(inference)**.
- Endothelium: very flat cells whose nuclei "bulge into the vessel lumen" are "their only recognizable feature"
  [32]. Reactive endothelium is "larger and rounder" ("plump") [33]. High endothelial venules have "plump, almost
  cuboidal" cells [36].
- Smooth muscle (arrector pili, vessel walls): central "elongated and cigar-shaped with blunted ends"; "round on
  cross section" [34]. The cytoplasm is "homogeneous and strongly acidophilic" [35].
- Schwann/nerve: "S shaped, serpentine, comma shaped, bullet shaped" nuclei [31, via search summary]. There is no
  class for them; treat as `stromal` **(inference)**.

### 3.5 Tumour cells (neoplastic and, per §0, all keratinocytes)
- Large, vesicular nuclei with prominent nucleoli, abundant glassy eosinophilic cytoplasm, intercellular bridges,
  and cohesive nests or sheets [8][12][13]. In poorly differentiated tumours: "large pleomorphic nuclei with
  eosinophilic nucleoli, and numerous atypical mitoses" [11].
- Apoptotic/dyskeratotic tumour cells: "smaller than the surrounding cells with a small pyknotic nucleus ... and
  ... hypereosinophilic cytoplasm". Apoptotic bodies contain "a pyknotic nuclear fragment with or without the
  associated cytoplasm" [37]. **(inference)**: within a nest, a shrunken dark nucleus with a bright-pink cytoplasm
  rim is a keratinocyte (`tumor`), not a lymphocyte. A lymphocyte keeps a thin basophilic rim and often sits in a
  clear halo.
- Mitotic figures are `tumor` when they lie inside an epithelial nest **(inference)**.

## 4. Confusion pairs and decision rules (convertible to features)

Thresholds are starting points **(inference)**. They need calibration per patch scale and per stain (§5).

1. **Lymphocyte vs plasma cell.**
   - Features: cytoplasm area (in a ring 0-2 µm around the nucleus); nuclear offset (distance from the nucleus
     centroid to the cell centroid divided by the cell radius); a pale perinuclear zone on one side; chromatin
     "clock-face" texture (peripheral clumps measured by a radial intensity profile); cytoplasm hue (purple-
     amphophilic for plasma cells vs a barely visible rim for lymphocytes).
   - Rule: a visible cytoplasm area ≥ the nuclear area together with an eccentric nucleus means `plasma`. A
     nucleus-only round dark object means `lymphocyte`.
   - Basis: [7][27]. NuCLS reports this confusion [30].
2. **Lymphocyte vs granulocyte.**
   - Features: lobe count (number of connected components after an H-channel threshold, or solidity < ~0.85 and
     convexity defects); cytoplasm colour (pale pink for neutrophils, red/orange granular for eosinophils, measured
     as mean eosin OD and red-channel texture in the cytoplasm ring); total cell size, where a granulocyte is about
     twice a small lymphocyte's diameter.
   - Basis: [7][28][29].
   - Rule: an object with 2 dark lobes and a red granular cytoplasm is an eosinophil. Three or more small
     lobes/fragments within a 12-15 µm footprint is a neutrophil. A single round dark disc of 5-8 µm is a
     lymphocyte.
3. **Apoptotic/pyknotic tumour cells or dyskeratotic cells vs lymphocytes or neutrophils.**
   - Look at the context (inside a cohesive epithelial nest?), whether a hypereosinophilic cytoplasm rim is
     present, and whether the nucleus is smaller than its neighbours' [37].
   - Rule: inside a nest with a pink rim, label `tumor`. A small round dark nucleus with a basophilic rim or a halo
     is an infiltrating `lymphocyte`.
4. **Tangentially cut tumour nuclei vs stromal nuclei.** A grazing cut through a keratinocyte gives a small, pale,
   elongated profile. Decide by context: if the profile lies inside the epithelial boundary (the eosinophilic
   cytoplasm sheet), label `tumor`. A profile lying among collagen fibres outside a nest is `stromal`
   **(inference)**.
5. **Activated fibroblasts vs spindle-cell SCC.** Spindle SCC is keratinocytes "with no evidence of squamous
   differentiation", and a definite call needs keratin/p40 IHC [15]. On H&E only, use continuity with the
   epidermis or with conventional nests, marked atypia (nuclear area more than about 2x that of neighbouring
   fibroblasts, hyperchromasia, pleomorphism) and mitoses to call `tumor`. A bland, wavy, thin nucleus among
   collagen is `stromal` **(inference)**. Record this as a known failure mode.
6. **Endothelial cells.** These are `stromal`. Cue: an elongated nucleus on the curved border of a lumen
   containing RBCs or nothing [32].
7. **Not-a-class cells.**
   - Histiocytes/macrophages: oval to reniform nucleus, fine pale chromatin, abundant eosinophilic or foamy
     cytoplasm [38]. Resting histiocytes "are difficult to distinguish from fibroblasts" [39].
   - Mast cells: "centrally located dark round nucleus, giving a 'fried egg' appearance", perivascular, "up to 10
     mast cells per 40X field" [40]. The cytoplasm is "light blue-gray", and granules "may be inconspicuous on
     H&E" [41].
   - Melanocytes: clear cytoplasm in the basal layer [8].
   - Rule **(inference)**: NucSeg has no "other" class, and an unknown share of these cells were probably folded
     into `stromal` (CD10 also stains some non-fibroblasts). Two options: (a) label them `stromal`, or (b) leave them
     unlabelled. Measure both choices against GT only after the blind run, and record which one was used.
8. **Feature list for a rule or ML classifier.**
   - Nuclear area in µm² (after per-patch mpp calibration).
   - Major/minor axis and eccentricity, solidity, convexity defects (lobes).
   - Mean and SD of hematoxylin OD; chromatin texture (GLCM contrast and entropy; radial profile for clock-face).
   - Nucleolus presence (local H-OD maxima inside the nucleus).
   - Cytoplasm ring: eosin OD, red/orange hue, granularity (high-frequency energy).
   - Perinuclear halo (low OD ring); nucleus eccentricity within the cell.
   - Context: inside the epithelial mask? distance to lumen or vessel? local density of small dark nuclei?

## 5. Stain variation and colour deconvolution

- Why stains vary: the absorption "stain vector ... can also vary significantly for the same stain depending on
  such factors as the manufacturer, the storage conditions prior to use, and the method of application". Intensity
  depends on "the relative amounts of stain added ... and the subsequent storage and handling of the slide, as
  stains can fade when exposed to light" [42]. Hematoxylin stains nucleic acids "a blue-purple hue while eosin
  stains proteins a bright pink color" [42].
- Ruifrok-Johnston colour deconvolution [43] relies on Lambert-Beer: OD = −log10(I/I0) is linear in stain amount,
  and each stain has a normalised OD vector. Solving OD = C·M per pixel gives stain concentrations. scikit-image
  implements it with `rgb_from_hed = [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]` (H, E, DAB rows)
  and `hed_from_rgb = inv(rgb_from_hed)`. It clips RGB at 1e-6 and computes
  `stains = (np.log(rgb) / log_adjust) @ conv_matrix` [44]. For H&E-only images, the third vector acts as a
  residual/background channel. Landini's implementation takes it as a cross-product of H and E [45, via search
  summary]. The method gives comparable results as long as staining is not saturated [45, via search summary].
- Per-slide stain vectors with Macenko [42]: convert to OD and "Remove data with OD intensity less than β", with
  "β = 0.15". Then take SVD on the remaining pixels, project onto the plane of the top two singular vectors, and
  take the "robust extremes (αth and (100 − α)th percentiles)" of the angle, with "α = 1". Normalisation rescales
  concentrations using the 99th percentile [42].
- **(inference)** Practical recipe:
  - Estimate H&E vectors per WSI or per patch with Macenko, not the fixed Ruifrok vectors. Skin slides vary in
    stain and scanner, and 20x and 40x patches likely come from different scans.
  - Run all OD thresholds (e.g. "dark nucleus") on the deconvolved H channel normalised per patch, for example
    with percentiles.
  - The eosin channel separates keratin pearls, dyskeratotic cells, eosinophil granules and collagen (high E)
    from solar elastosis (low E, greyish-basophilic) and mucin.

## 6. Tumour regions in a 1.25x thumbnail (TumSeg)

- Scale: TumSeg WSIs were "originally at resolution 40x and downsampled 32 times" [2]. At about 0.23 µm/px
  native, that is about 7.4 µm/px (see `histo-miner.md`). One pixel is roughly one cell, and a 256-px tile covers
  about 1.9 mm **(inference)**.
- What is visible at this scale **(inference, from §1 combined with the 1.25x sampling)**:
  - Tumour nests are solid, cohesive, mid-pink to purple islands with irregular, jagged deep borders. They often
    connect to a thickened epidermis, sometimes with central bright-pink/orange keratin (pearls, crater) or
    necrosis.
  - The surrounding stroma is paler pink and fibrillar, with dark-blue speckled bands of inflammatory infiltrate
    hugging the nests.
  - Normal epidermis is a thin, regular, dark-purple ribbon with a pink keratin layer above.
  - Solar elastosis is a pale grey-blue band in the upper dermis.
  - Fat looks like a white honeycomb, and lymphoid aggregates are round, dense, dark-blue blobs (not tumour).
  - Keratoacanthoma-like lesions are symmetric and crateriform with a central keratin plug [14].
- Not in any source: how the TumSeg annotators drew borders, whether they included keratin plugs, in situ disease,
  or intratumoural stroma and inflammation [2]. Any mask policy is an assumption to record before scoring.
- Mimics at low power: dense lymphoid infiltrates and BCC (basaloid palisading nests; "The presence of mitoses is
  much more expressed in BCCs" than in trichoblastoma) [11]. Pseudoepitheliomatous hyperplasia and reactive
  epithelium around ulcers "can mimic SCC" [11][12].

## 7. Open gaps (could not find, do not invent)
- No source I could access gives the NucSeg/TumSeg written annotation criteria or the exact mpp.
- No tissue-section (as opposed to smear) nuclear diameter values were found for plasma cells, granulocyte lobes or
  cSCC keratinocytes in µm.
- I could not access the full text of the Ruifrok-Johnston table or of the Cassarino classification (403/paywall);
  statements marked "via search summary" are second-hand.
- PathologyOutlines (HTTP 429) and NCBI Bookshelf (browser check) blocked direct fetching. StatPearls numbers
  [26][28] come from search snippets.

## References
1. Sancéré L. et al. Histo-Miner (PLoS Comput Biol 2026). https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013907
2. Sancéré L. et al. Histo-Miner, arXiv 2505.04672 (HTML). https://arxiv.org/html/2505.04672
3. Context-aware Skin Cancer Epithelial Cell Classification with Scalable Graph Transformers, arXiv 2602.15783. https://arxiv.org/html/2602.15783
4. Zenodo record 15973142, Histo-Miner NucSeg and TumSeg datasets. https://zenodo.org/records/15973142
5. FDA 510(k) K190332 decision summary (Aperio AT2 DX). https://www.accessdata.fda.gov/cdrh_docs/reviews/K190332.pdf
6. Image analytic study of nuclear area in mantle cell lymphoma (PMC2983036). https://pmc.ncbi.nlm.nih.gov/articles/PMC2983036/
7. University of Leeds Histology Guide, White blood cells. https://histology.leeds.ac.uk/home/blood/blood_wbc/
8. StatPearls, Histology, Skin (via search); PEIR Histologic Ch. 18; Columbia lab manual. https://www.ncbi.nlm.nih.gov/sites/books/NBK537325/ ; https://peir.path.uab.edu/wiki/Histologic:Chapter_18 ; https://www.columbia.edu/itc/hs/medical/sbpm_histology_2009/lab/lab11_skin.html
9. KIN grading and AK histology (trial protocol NCT05662202; Our Dermatology Online). https://cdn.clinicaltrials.gov/large-docs/02/NCT05662202/Prot_000.pdf ; https://www.odermatol.com/issue-in-html/2021-2-39-dermatopath_signs/
10. German S3 guideline, Actinic keratosis and cSCC, Diagnostics. https://hub.leitlinienprogramm-onkologie.de/leitlinie/actinic-keratosis-and-squamous-cell-carcinoma-of-the-skin/diagnostik
11. Cocuz I.G. et al. Pathophysiology, Histopathology, and Differential Diagnostics of BCC and cSCC, IJMS 2024;25(4):2220. https://pmc.ncbi.nlm.nih.gov/articles/PMC10888641/ (full text via https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10888641/fullTextXML)
12. DermNet, Squamous cell carcinoma pathology. https://dermnetnz.org/topics/squamous-cell-carcinoma-pathology
13. StatPearls, Cutaneous Squamous Cell Carcinoma (via search). https://www.ncbi.nlm.nih.gov/books/NBK441939/
14. Hibbert Medical lecture notes, Non-melanoma skin cancer; Medscape, Histologic Variants of SCC of the Skin (via search). https://hibbertmed.com/lectures/residency/pathology/21-non-melanoma-skin-cancer-and-keratinocytic-neoplasms ; https://www.medscape.com/s/viewarticle/409063
15. Yanofsky V.R. et al. Histopathological Variants of cSCC: A Review, J Skin Cancer 2011 (via search). https://onlinelibrary.wiley.com/doi/10.1155/2011/210813
16. Cassarino D.S. et al. cSCC: a comprehensive clinicopathologic classification, J Cutan Pathol 2006 (via search). https://onlinelibrary.wiley.com/doi/full/10.1111/j.0303-6987.2006.00516.x
17. Buruiană A. et al. Nuclear morphology ... three histological grades in cSCC, Rom J Morphol Embryol 2024;65(3):421. https://pmc.ncbi.nlm.nih.gov/articles/PMC11661518/
18. cSCC with markers of increased metastatic risk ... neutrophils and/or G-MDSC (2016). https://pubmed.ncbi.nlm.nih.gov/27160951/
19. Tumor-Associated Neutrophils Dampen Adaptive Immunity and Promote cSCC Development, Cancers 2020. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7408986/
20. Eosinophils and Bioactive Lipid Mediators Regulate Skin Inflammation and Cancer Growth, JID 2025. https://www.sciencedirect.com/science/article/pii/S0022202X25004610
21. Squamous Cell Carcinoma with Prominent Eosinophils (PMC11519235). https://pmc.ncbi.nlm.nih.gov/articles/PMC11519235/
22. The Tumor Immune Microenvironment in cSCC Arising in Organ Transplant Recipients (PMC10112371). https://pmc.ncbi.nlm.nih.gov/articles/PMC10112371/
23. Tumor Microenvironment of Squamous Cell Carcinomas, Encyclopedia.pub; CXCL13/TLS in cSCC (PMC12065455). https://encyclopedia.pub/entry/46319 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12065455/
24. The pivotal role of tertiary lymphoid structures in the tumor immune microenvironment (PMC12137097). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12137097/
25. Digital pathology slide-based measurement of tumor cells and lymphocytes within cytology samples, Appl Immunohistochem Mol Morphol 2021. https://pubmed.ncbi.nlm.nih.gov/33710122/
26. StatPearls, Histology, Plasma Cells (via search); HistologyGuide. https://www.ncbi.nlm.nih.gov/sites/books/NBK556082/ ; https://histologyguide.com/slideview/MH-034bhr-bone-marrow-smear/08-slide-6.html
27. Wikipedia, Plasma cell (morphology). https://en.wikipedia.org/wiki/Plasma_cell
28. StatPearls, Histology, White Blood Cell (via search). https://www.ncbi.nlm.nih.gov/sites/books/NBK563148/
29. HistologyGuide, Blood cells (via search). https://histologyguide.com/slideview/MH-033hr-blood-smear/07-slide-1.html
30. Amgad M. et al. NuCLS, GigaScience 2022 (PMC9112766). https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9112766/fullTextXML
31. SIU Histology, Smooth muscle; Pathology Outlines, Histology-smooth muscle (via search). https://histology.siu.edu/ssb/smoothm.htm ; https://www.pathologyoutlines.com/topic/softtissuesmoothmuscle.html
32. PEIR Histologic Chapter 15; medcell Endothelium. https://peir.path.uab.edu/wiki/Histologic:Chapter_15 ; https://medcell.org/histology/epithelia_lab/endothelium.php
33. MyPathologyReport, Endothelial cells. https://www.mypathologyreport.ca/pathology-dictionary/endothelial-cells/
34. Pathology Outlines, Histology-smooth muscle (via search). https://www.pathologyoutlines.com/topic/softtissuesmoothmuscle.html
35. Columbia Histology Lab Manual, Smooth muscle (via search). https://www.columbia.edu/itc/hs/medical/sbpm_histology_old/lab/lab04_smooth.html
36. High endothelial venules in immunity, inflammation and cancer (PMC8487881). https://pmc.ncbi.nlm.nih.gov/articles/PMC8487881/
37. Elmore S.A. et al. INHAND Apoptosis/Necrosis Working Group, Toxicol Pathol 2016 (via search). https://journals.sagepub.com/doi/10.1177/0192623315625859
38. Libre Pathology, Histiocytoses (via search). https://librepathology.org/wiki/Histiocytoses
39. Mansoura vet histology, Connective cells (via search). https://vetmansoura.com/Histology/connective-cells/
40. Appearances in dermatopathology, IJDVL (via search). https://ijdvl.com/appearances-in-dermatopathology-the-diagnostic-and-the-deceptive/
41. Pathology Outlines, Systemic mastocytosis (via search). https://www.pathologyoutlines.com/topic/bonemarrowsystemicmastocytosis.html
42. Macenko M. et al. A method for normalizing histology slides for quantitative analysis, ISBI 2009. https://www.cs.unc.edu/~mn/sites/default/files/macenko2009.pdf
43. Ruifrok A.C., Johnston D.A. Quantification of histochemical staining by color deconvolution, Anal Quant Cytol Histol 2001;23(4):291-299. https://www.researchgate.net/publication/319879823_Quantification_of_histochemical_staining_by_color_deconvolution
44. scikit-image v0.24.0 `skimage/color/colorconv.py`. https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/color/colorconv.py
45. image.sc forum, On the math behind colour deconvolution (via search). https://forum.image.sc/t/on-the-math-behind-colour-deconvolution-ruifrok-and-johnston-2001/66325
