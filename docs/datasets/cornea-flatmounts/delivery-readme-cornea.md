# Cornea annotation (final)

One LabelMe JSON per image (labels/cornea_labelme/), the format of example_fur_Arash/annotation: one polygon
"cornea", full-resolution pixel coordinates; every channel of an eye gets that eye's polygon. 406 eyes, 511 files.

- description "autonator (example)": your own example polygons and Dataset masks (33 eyes), unchanged.
- description "autonator (checked)": all other eyes (373). A 1/8-scale U-Net drew a first outline; then every eye
  was looked at at full size with a coordinate grid and corrected by hand where wrong (328 corrected, 35 kept,
  8 naive eyes drawn from scratch). Convention: inside the limbal vessel / bright band of each petal, deep V into
  each radial cut, smooth outline.
- Uncertain: plane 395 (Mathilde-Naive, folded/torn specimen) is a best estimate. Naive corneas had no examples
  of their own; their limbus was taken as the inner edge of the bright speckled outer band.
