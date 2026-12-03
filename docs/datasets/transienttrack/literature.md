The dataset is published, and its papers settle most of the annotation convention. It is the Bozek lab's TransientTrack dataset (Bürger et al.), filmed for Granada et al. 2020. Its own papers define the division frame and the death frame. They do not name the annotation tool and do not explain how the masks in `ctc_files/` were drawn, so those questions have to be answered from the data on Lyn. Everything below comes from web sources and the extracted PDF text; nothing was run on Lyn.

## 1. The dataset and its experiments

**Main paper.** Bürger F., Dias Gomes M., Gutu N., Granada A.E., Moreau N., Bozek K., "TransientTrack: Advanced Multi-Object Tracking and Classification of Cancer Cells with Transient Fluorescent Signals", arXiv:2512.01885 (the PDF metadata says ICML 2025). https://arxiv.org/abs/2512.01885 and code at https://github.com/bozeklab/TransientTrack
- 309 videos of U-2 OS osteosarcoma cells, "234 frames at a size of 1024×1024 pixels per frame", "30-minute intervals over a total duration of 117 hours".
- Three reporters: "hGeminin-CFP (cell cycle), NR1D1::VNP (circadian clock), p53-mKate (cell fitness)". The README says each frame is a 3-channel 16-bit TIFF with channel 0 = Geminin-CFP, 1 = NR1D1::VNP, 2 = p53.
- Cisplatin was "added after 48 hours (frame 96)": high 13 µM (46 videos), medium 10 µM (36), low 7 µM (36), plus 36 controls.
- README dose by position ID: High 1–46, Medium 130–165, Low 166–201, Control 274–309. The positions in between are presumably the dataset's "None" group, but that is my inference.
- Annotation scope: "We labeled 274 videos for 186 frames", about 51,000 tracks (about 187 per video), about 18,000 divisions and about 3,500 deaths. "Following cell division, daughter cell identifiers preserve lineage information." 10 videos were held out for tracking evaluation; the rest were split 0.8/0.1/0.1 for the detector.
- README definitions:
  - `time_of_death` is "the frame at which a cell is first annotated as dead".
  - `time_of_division` is "the frame at which a parent cell divides into two daughters".
  - Both are absolute frame indices on the same scale as `time_step`.
  - "Apoptotic cells were in some cases annotated for a few frames beyond the recorded death" (3,040 such tracks).
  - Annotations are CocoVid-style (`bbox`, `category_id` living/dead, `cell_id`).
  - `ctc_files/` ships CTC ground truth. "Frame numbers inside man_track.txt (columns 2 and 3) must use the same origin as the man_track*.tif filenames." Here that origin is probably 049, not 000.
  - The repo has no script that converts the JSON to CTC; `utils/ctc/ctc_eval.py` only evaluates.
- Tracker logic, which fits the label semantics: once a cell is dead, "it cannot reappear as living in subsequent frames". A living cell at t matched to a dead detection at t+1 ends its lineage. One cell with two candidates means a mitosis, so the mother's track ends and new daughter tracks start.
- Dataset DOI: https://doi.org/10.4126/FRL01-006526608 (CC BY 4.0, "Large-Scale Time-Lapse Microscopy Dataset for Cell Tracking"). The repository page blocked automated access.

**Follow-up paper.** Bürger et al., "Understanding cell fate decisions with temporal attention", PLOS Comput Biol 2026, https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014813 and arXiv https://arxiv.org/abs/2603.16562
- "All annotations were performed manually." "Each cell was tracked by marking its centroid across consecutive frames."
- **Mitosis frame:** "the frame in which a parent cell separated into two daughter cells".
- **Apoptosis frame:** "the first frame exhibiting clear signs of cell death, such as morphological collapse".
- 186 frames = 93 h. That means the annotated window, frames 49–234, starts at 24 h, and cisplatin arrives at about frame 96, the 48th annotated frame.
- High p53 intensity was the strongest image cue before apoptosis.

**Source experiment.** Granada A.E. et al., "The effects of proliferation status and cell cycle phase on the responses of single cells to chemotherapy", Mol Biol Cell 31 (2020), doi:10.1091/mbc.E19-09-0515. https://pure.mpg.de/rest/items/item_3522088_1/component/file_3522089/content
- Imaging: Nikon Ti2 widefield, 20× Plan Apo, LED light source, sCMOS camera, 30 min per frame, cisplatin at 0/7/10/13 µM.
- Tracking was "semiautomated custom software" (p53Cinema, https://github.com/balvahal/p53CinemaManual), with "timing of death identified visually as in Paek et al. (2016)" (Cell 165:631, doi:10.1016/j.cell.2016.03.025).
- Geminin "accumulates through S and G2 and sharply degrades during mitosis".
- In that study, cells that left the field of view were discarded. The Bozek re-annotation tracks every cell.
- It describes the red channel as mKate2-NLS (a nuclear marker), while TransientTrack calls it p53-mKate. Check how channel 2 behaves before relying on it as a nuclear label.

## 2. Cell Tracking Challenge format

From "Naming and file content conventions" (http://public.celltrackingchallenge.net/documents/Naming%20and%20file%20content%20conventions.pdf):
- `man_trackT.tif` is a "16-bit multi-page tiff file (markers have unique positive labels propagated over time, background has zero label)". T is a zero-based index with 3 or 4 digits.
- `man_track.txt` has one line per track, `L B E P`:
  - L = unique 16-bit positive label.
  - B, E = first and last frame index (zero-based, inclusive).
  - P = parent label, 0 if none.
- The document's example: an object exists in frames 0–2 and divides in frame 3, so the lines are `1 0 2 0`, `2 3 4 1`, `3 3 4 1`. **The mother's last frame is the one before the daughters' first frame (B_daughter = E_mother + 1).**

From "Annotation procedure" (http://public.celltrackingchallenge.net/documents/Annotation%20procedure.pdf):
- A track is "the longest temporal sequence of markers of the same label without temporal gaps". Each label appears at most once per frame.
- Mark every object "fully or partly visible within the field of interest". The field of interest is the image eroded by E = 25 or 50 px depending on the dataset. Marker pixels may lie outside it.
- If an object vanishes for a few frames (weak signal, overlap, leaving the field), add no marker for those frames. If the same object clearly reappears, start a new label with a parent link to the old one. A gap is therefore encoded as a new track with P set, just like a division.
- Keep the same label until the object disappears or the video ends. On division, track the daughters as new objects linked to the mother's last marker.
- If the daughters of an abnormal division fuse again, treat the result as a continuation of the mother with no division.
- For nuclear labelling, mark nuclei only. A marker can be a rough blob; it does not have to be a precise outline.
- CTC has no death event: a dead cell's track simply ends (E). In this dataset death is carried separately by `category_id` and `time_of_death`.
- Results go in `maskT.tif` and `res_track.txt` with the same columns.

## 3. Biology: recognising division and death in these channels

**Geminin-CFP:** absent in G1, accumulates in S/G2/M. Degradation begins around the metaphase–anaphase transition and is complete at mitotic exit.
- Sources: McGarry & Kirschner, Cell 1998, https://pubmed.ncbi.nlm.nih.gov/9635433/ ; JCB 2013, https://rupress.org/jcb/article/201/7/1013/37184/ ("degraded during metaphase… ~50% by anaphase, 32 min after NEBD").
- Consequences for annotation:
  - Newborn daughters are dark in the CFP channel. This is the "transient signal" problem TransientTrack is named for.
  - A bright Geminin nucleus that rounds up and then splits into two faint nuclei is a division.
  - At 30-min frames, rounding plus separation usually spans 1–2 frames. The division frame is the first frame in which two separate daughters are visible (PLOS definition).

**FUCCI (red G1, green S/G2/M; Sakaue-Sawano 2008):** not used in this dataset. Geminin-CFP is its S/G2/M half alone.

**Apoptosis features:** shrinkage, rounding or detachment, membrane blebbing, apoptotic bodies, nuclear condensation and fragmentation, loss of motion.
- Collins et al. 1997: rounding first, then intense blebbing that can last hours; DNA fragmentation comes late. https://doi.org/10.1177/002215549704500702
- Methods review, ScienceDirect 2013. https://www.sciencedirect.com/science/article/abs/pii/S1046202313000194
- Light microscopy for apoptosis, PMC12051451. https://pmc.ncbi.nlm.nih.gov/articles/PMC12051451/
- The dataset's own rule is the first frame of clear morphological collapse. After that the cell is `dead_cell` and never living again. A few dead frames may follow; afterwards the track ends.
- The p53 reporter rises before death (PLOS paper; Paek 2016). It also argues against calling death on a cell that has merely gone dark in the CFP channel.

**Death dyes (propidium iodide, SYTOX, caspase reporters):** common in other assays but **not present here**. The 3 channels are CFP-Geminin, VNP-NR1D1 and mKate-p53.

## 4. Annotation practice and tools

**Consistency rules worth adopting:**
- One label per cell per frame.
- New labels for daughters, with the parent set.
- A re-entering cell gets a new label with a parent link, or the track ends.
- Under- or over-segmentation is fixed against the time course: a cell that looks like two for a single frame and then rejoins is not a division (CTC fusion rule).
- Death is one-way.
- Divisions in the presence of dying cells, and blebs that look like daughters, are resolved with the next frames. A real division gives two cells that both persist and are about the same size.

**Tools:**
- TrackMate 7: Ershov et al., Nat Methods 2022, doi:10.1038/s41592-022-01507-1 (citation from memory, not checked).
- Ultrack: Bragantini et al., Nat Methods 22:2423 (2025), https://www.nature.com/articles/s41592-025-02778-0 (ILP over segmentation hypotheses).
- Trackastra: Gallusser & Weigert, ECCV 2024. arXiv 2405.15700 is from memory, not checked. It is a transformer that links given detections and is used inside the Segment Anything for Microscopy 2 (μSAM2) preprint https://www.biorxiv.org/content/10.64898/2026.11.12.766082v1.full
- SAM4CellTracking: Chen et al., arXiv 2509.09943, https://github.com/zhuchen96/sam4celltracking (zero-shot SAM2; reads and writes CTC format).
- CHOTA metric: https://arxiv.org/abs/2408.11571
- Other Bozek work: "Learning to Track Cells from Sparse Annotations in 3D Time-Lapse Microscopy", https://arxiv.org/pdf/2611.06624

## Proposed annotation convention

1. **Format:** follow the shipped files exactly. Write `ctc_files/man_track{049..234}.tif` with 16-bit labels, plus `man_track.txt` (`L B E P`) whose frame numbers start where the filenames start. Write CocoVid JSON entries in the same schema: `cell_id`, `parent_label`, `category_id` 1 or 2, `first_frame`, normalised `centroid` and `bbox`, `area`, `time_of_death`, `time_of_division`, `time_step`.
2. **Division:** the mother's last frame is t−1; both daughters start at t, the first frame where two separate nuclei are visible. Before writing anything, check on the data whether `time_of_division` equals the daughters' first frame or the mother's last frame.
3. **Death:** `time_of_death` is the first frame of clear collapse or fragmentation. Label the cell `dead_cell` from then on, never living again, and end the track a few frames later or when the debris disappears.
4. **Gaps and borders:** a cell that leaves and returns, or is invisible for a few frames, gets a new track with a parent link; if it is not clearly the same cell, end the track. Annotate cells that are partly visible at the border. The field-of-interest margin this dataset uses is unknown; measure it from the shipped masks.
5. **Identity across the dark daughter phase:** use all three channels plus position and motion. Never end a track only because the CFP signal is gone.