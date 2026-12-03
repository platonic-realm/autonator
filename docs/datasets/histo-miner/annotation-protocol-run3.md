# Annotation protocol, run 3: NucSeg nuclei with tools (regions first, reference sheet, zoom and measure)

Builds on `annotation-protocol.md` (run 2): the same five classes and X, with the same definitions. New: the
agent can see where the squamous epithelium is, has a reference sheet of examples, and can zoom into and
measure any nucleus. Tools: `scripts/histo-miner/toolkit.sh` (see `src/autonator_lab/histo_miner/cli.py`).

## Labels (unchanged)
T tumour (every keratinocyte, normal epidermis included), S stromal (fibroblasts, endothelium, smooth muscle,
nerve, and cells with no class of their own: histiocytes, mast cells, melanocytes), L lymphocyte, P plasma
cell, G granulocyte (a lobe fragment of a lobed nucleus is also G), X not a nucleus.

## Epithelium regions
Before nuclei are labelled, each region image gets an `epithelium` mask: all squamous epithelium (tumour nests,
strands and sheets, normal or hyperplastic epidermis, hair follicle epithelium), drawn with SAM 2 from the
agent's prompts and checked by the agent. On sheets its border is drawn in green on the left panel;
`measure` reports for each nucleus whether it is inside, at the edge, or outside, and how far from the border.

## Tumour areas (added after the pilot)
A second region, `tumour_area` (magenta border on sheets), covers tumour tissue more widely than the
epithelium: nests plus the infiltrative front, where atypical tumour cells lie singly or in small groups among
inflammatory cells or stroma, and spindle-cell or poorly differentiated tumour. `measure` reports position
relative to both regions.

## How to decide (replaces run 2's "inside a nest -> T unless plainly inflammatory")
1. Judge the cell, then the place. Being inside or next to epithelium is a prior, not the answer:
   lymphocytes, plasma cells and granulocytes infiltrate nests and crowd along their edges.
2. T needs keratinocyte features: a nucleus in a cohesive sheet with its own pink cytoplasm and neighbours of
   the same kind; vesicular chromatin, nucleoli, typically > 30 um2. Dark shrunken apoptotic or dyskeratotic
   nuclei inside a nest with a bright pink rim are T.
   Inside tumour_area, a single atypical cell is T even without a cohesive sheet: large nucleus (often 40-100
   um2), vesicular or coarse chromatin, prominent nucleolus, irregular outline; also large atypical spindle
   nuclei there. Small regular fibroblast spindles and inflammatory cells there keep their own class.
3. Small (about 15-35 um2), round, dark, with almost no cytoplasm or a clear halo: L, even at or just inside a
   nest border.
4. P: round eccentric nucleus with coarse chromatin and a visible purple cytoplasm on one side (rim
   haematoxylin high, often a pale hof). When the cytoplasm is not visible even on zoom: L.
5. G: lobed (low solidity, or 2-5 dark lobes close together) with pale pink or orange-red cytoplasm.
6. Elongated nucleus in stroma: S. Large plump nuclei in stroma outside tumour_area: S unless clearly atypical.
7. Missed nuclei: a nucleus with no outline gets one with `toolkit.sh add` (point at it on the sheet,
   give its class); check the added outline in the image it prints and remove bad ones with `unadd`.
8. Use the reference sheet for the look of each class, `measure` for size and rim colour, and `zoom` whenever
   a nucleus is not clearly one class. When still unsure between two classes, pick the more likely.
