# Cornea outline: rules learned from the dataset author's corrections

Source: the author's notes (`author-corrections.md`) and the four marked eyes in `Correction/Cornea/` (on the cluster: `code/scratch/cornea_corr/`)
(green = author's outline, red = huge mistake, cyan = ours). Redrawn outlines: `code/scratch/cornea_fix/new/EYE.json` on the cluster.

## What the cornea is
The flatmount is a clover: 3-5 petals joined in the centre, separated by cut notches. Each petal has, from the centre
outwards: cornea -> limbus -> a band of non-corneal tissue (conjunctiva/sclera) -> black background.
The cornea is everything inside the limbus. Its outline is made of two kinds of edge only:
1. **Limbus arcs**: one per petal, at the outer end, roughly a circular arc concentric with the eye centre.
2. **Cut edges**: the sides of the petals and the notches, where the outline is simply the tissue/black boundary.

## The four errors the author marked (and how to see each one)
| Eye | What we did | What is right | How to notice |
|---|---|---|---|
| Dataset E33-36 (red) | On the left petal the outer band was torn thin, so we ran the outline along the tissue edge and swallowed the band of dense vessel mesh | Limbus is the inner border of that dense mesh strip, about 300 px (full-res) inside the tissue edge, like on the other three petals | A strip of tight, bright, edge-parallel vessel mesh next to the edge is the limbal band, never cornea. Every petal has a band; if one petal has "none", the outline is too far out |
| E13 T13 (red, "huge area missed") | On the lower-left petal we stopped at the inner border of a bright, vessel-dense, over-exposed zone, 400-700 px too far in | The bright dense zone is cornea (sutured, inflamed, neovascularised). Limbus is the bright curved vessel line beyond it, where the mesh ends and smooth grey tissue begins | The outer band became 2-3x wider on this petal than on the others. Brightness and vessel density changes are not the limbus |
| 705-0020Ly | Outline 300-700 px inside on every petal, following a faint tone change; a ring of tissue with round sparkles left out | Cornea reaches up to the bright stringy tissue; where a petal has no stringy tissue outside, it reaches the tissue edge | The tissue we left outside has the same round-dot texture as inside |
| 705-0068Ly | Same, up to 1000 px inside (we followed the dark centre / brighter periphery shading) | Limbus is the inner border of the band of elongated bright cells | Same; the shading boundary crosses texture that does not change |
Also in all four: notches were bridged or stopped short. The author follows each notch to its tip, black wedge excluded.

## How to find the limbus, per image family

### Dataset (E33-xx-Zhe, T9...) and E13 / E24 / E27 suture, E22 / E28 HRKPL (vessel stains)
- Cornea: dark-grey ground with separate, traceable vessels growing from the rim towards the centre (many in sutured
  or HRKPL eyes, can be a dense bright mesh, can be over-exposed).
- Limbus: a prominent vessel (or a tight strip of arcade loops) running **parallel to the petal's outer edge**. Often
  a double line. Outside it: a band of smoother, lighter grey tissue with coarse, thick, edge-parallel vessels, or
  almost none.
- The outer band has a **fairly homogeneous width** within an eye. Estimate the width on the clearest petal, then
  use it on the unclear ones: tissue edge minus band width = limbus. Where the petal's outer tissue was torn off
  the band is narrower, but it does not vanish as long as an edge-parallel mesh strip is visible.
- All limbus arcs of an eye lie on roughly one circle around the centre. An arc that sits far inside the circle
  of the others is wrong.
- Never stop the outline at: a change of illumination, an over-exposed patch, the start of dense neovessels,
  a fold, a suture scar. The vessels the author wants segmented reach right up to the limbus (see the vessel
  corrections: "Missing" zones lie directly inside the limbus, in bright and in dim areas).
- If the limbal vessel is blurred or missing on a stretch, continue the arc smoothly from both neighbours at
  constant band width.

### Mathilde-Naive-Flatmount-Corneas, names ending in Ly (lymphatic stain, naive eyes: no vessels in the cornea)
- No limbal vessel to follow. Use texture.
- Cornea: grey tissue with **small round dots / soft round sparkles**, evenly scattered, in the centre and all the
  way out. Mottled darker and lighter zones inside it are illumination only.
- Outside: objects that are **bigger and brighter**: elongated, spindle or worm-shaped bright cells lined up
  parallel to the edge, bright fibres and streaks, saturated blobs, sometimes lymphatic vessels. This band forms
  a ring of roughly constant width around the clover.
- Limbus = the line where round dots give way to elongated bright objects. A ring of brighter round sparkles
  near the rim is still cornea.
- Where a petal has no stringy tissue beyond it, the cornea ends at the tissue edge.
- A smooth, dim, dot-free flap beyond the stringy band, or beside a petal tip, is not cornea.
- Typical error: outline hundreds of pixels too far in. Check: compare the texture just outside the outline
  with the texture just inside. If it is the same, move out.
- Other Mathilde-Naive images (not Ly): use the vessel rules if vessels are visible, otherwise these texture rules.

## How to draw
1. Look at the whole eye first. Count petals, find the centre, mark every notch tip.
2. On each petal find the limbus arc on its clearest stretch, extend it along the whole outer end with constant
   band width, ending on the two cut edges of the petal.
3. Join arcs along the cut edges: go down one side of the petal to the notch tip near the centre (one sharp
   corner point), then up the next petal's side. Never bridge a notch with a chord, never stop before the tip.
4. Never over black: on cut edges stay on the tissue side of the edge; black wedges, bubbles (thin bright rings)
   and background debris are outside. Dark holes inside the cornea stay inside.
5. Points: 30-120, dense on curved parts and at corners, sparse on straight edges. Smooth along the limbus,
   sharp only at notch tips and petal corners. No steps, no zigzag from following single vessels or ragged edge.
6. Check before accepting:
   - outer band has similar width on all petals, and is not missing on any petal that has outer tissue;
   - limbus arcs are roughly concentric;
   - no arc coincides with a brightness or vessel-density border;
   - Ly: texture differs across the line;
   - no black inside the outline, every notch reaches its tip;
   - corneal area is usually 40-50 % of the frame for these four eyes; a much smaller value on a full-frame clover
     means the outline is too far in.

## Tools used for the four redrawn eyes
- `cornea_fix/work/extract_green.py EYE` (development scratch, not in this repository): traces the author's green line from the legend png into
  full-resolution points (`work/EYE_author.json`).
- `cornea_fix/work/build.py EYE work/EYE_edit.json THR`: smooths the hand-edited points (corners kept),
  clips to the tissue so nothing lies over black, simplifies to <= 120 points, writes `new/EYE.json`.
  THR used: Dataset 12, E13 8, Ly 10.
- Hand edits to the author's lines: stray red-line trace removed (T13); the author's straight chords over black
  replaced by the tissue edge (0020Ly lower notch, 0068Ly top gap and lower-left edge).
