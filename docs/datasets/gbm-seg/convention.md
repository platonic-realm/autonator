# GBM annotation: definition from the biology

Glomerular basement membrane (GBM): the basement membrane of the peripheral glomerular capillary loops, between the
fenestrated endothelium (capillary lumen side) and the podocyte foot processes (urinary side). Its matrix is collagen
IV (mainly alpha3/4/5 in the mature GBM) with laminin; the podocyte slit diaphragms (nephrin) sit between the foot
processes directly on its outer surface. Collagen IV also forms the mesangial matrix (alpha1/1/2, continuous with the
GBM in the paramesangial region) and Bowman's capsule, but these have no podocyte foot processes on them.

How it shows in these volumes (3 stains):
- collagen IV (channel 1): a thin line at the edge of the capillary lumen; dense meshwork in the mesangium; the
  thick bright Bowman's capsule around the tuft.
- nephrin (channel 0): a punctate line just outside the GBM. In compact samples it is a few px away. In swollen
  samples (several NCW series) it lies 20-40 px out, beyond a thick podocyte layer with diffuse nephrin.
- WGA (channel 2): glycocalyx and cell surfaces; it outlines the lumen where collagen IV is faint.

Layer order outward from a capillary: lumen (dark), GBM (collagen IV / WGA line), nephrin line, podocyte cytoplasm,
urinary space (dark). A dark space bordered directly by podocyte or nephrin is urinary space, not a lumen.

## Annotation rule (as used for the delivery)
1. Candidate lumens: dark, compact regions in all three stains (`scripts/gbm-seg/gbm_lumens.py`, `candidates`).
2. Each candidate is called a capillary lumen by layer order: collagen IV first, then nephrin, around its edge
   (`classify`).
3. The calls were reviewed by eye on every representative slice (186 slices, 3 per volume). The review removed
   tubules, nuclei, Bowman's and urinary space and mesangial holes, added missed lumens and placed points for
   lumens without an outline.
4. GBM = an ~8 px band at the edge of each chosen lumen, grown out to the collagen / WGA ridge and smoothed. It is
   kept only where nephrin lies outside the wall. The allowed distance is 1.6x the slice's typical
   wall-to-nephrin distance, between 14 and 45 px.
5. Excluded: the mesangial angle (dense collagen meshwork) and anything outside the tuft.
6. Slices other than the representative ones get the same method with the automatic calls only.

Earlier attempts (kept for the record): rules on the podocyte edge (`gbm_rule.py`, whose helpers `gbm_lumens.py` reuses) placed the band on the podocyte
side and missed walls. Scoring against the three experts was dropped: their mutual agreement is low (Dice
0.58-0.77), and the definition here follows the literature.
