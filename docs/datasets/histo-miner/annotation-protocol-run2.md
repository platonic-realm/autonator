# Annotation protocol: NucSeg nuclei (5 classes), written by the agent from docs/literature/

Used by every labelling agent. One label per outlined (yellow) nucleus in a gallery crop; the crop is ~48 um wide
and is shown at a common scale (40x-equivalent), so sizes are comparable across 20x and 40x slides.

## Labels
- **T, tumor**: every keratinocyte nucleus, normal epidermis included. Large (often >40 um2), oval/round or
  pleomorphic, vesicular chromatin, visible nucleoli, abundant glassy pink cytoplasm, cells cohesive in nests or
  sheets with intercellular bridges. Inside a nest: shrunken dark (apoptotic/dyskeratotic) nuclei with a bright
  pink cytoplasm rim, mitotic figures, and grazing-cut pale profiles are also T.
- **S, stromal**: fibroblasts (thin, wavy, tapered, lighter nuclei between collagen), endothelial cells (flat
  nucleus on the curve of a lumen), smooth muscle (cigar-shaped, blunt ends, in pink bundles), nerve/Schwann,
  and the cells with no class of their own: histiocytes/macrophages, mast cells, melanocytes. Plump activated
  fibroblasts at the tumour front stay S unless they are clearly continuous with a nest and atypical.
- **L, lymphocyte**: small (about RBC size, 5-8 um) round dark homogeneous nucleus, almost no cytoplasm, often a
  clear halo; in clusters, perivascular cuffs, bands around nests.
- **P, plasma cell**: round eccentric nucleus with coarse clock-face chromatin, clearly visible purple
  (amphophilic) cytoplasm at least as large as the nucleus, often a pale perinuclear zone (hof).
  Without visible cytoplasm, call it L.
- **G, granulocyte**: neutrophil (2-5 small very dark lobes joined by thin strands, pale pink cytoplasm, often in
  groups in vessels, ulcer beds, keratin plugs, micro-abscesses) or eosinophil (two lobes, bright red/orange
  granular cytoplasm). A small dark fragment that is clearly one lobe of a lobed nucleus (other lobes beside it,
  pink cytoplasm around) is also G.
- **X, not a nucleus**: the outline covers no nucleus (cytoplasm, keratin, RBC, debris, empty space), or covers
  several nuclei fused into one blob.

## How to decide
1. Look at the context first: inside a cohesive epithelial nest -> T unless the cell is plainly an infiltrating
   lymphocyte (halo, no pink rim) or a granulocyte.
2. Small round dark nucleus: L by default; P only with visible eccentric cytoplasm; G when lobed or fragment-
   in-a-group with pink/orange cytoplasm.
3. Elongated nucleus outside nests: S.
4. When unsure between two classes, pick the more likely one; do not skip a crop.
