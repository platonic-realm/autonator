# Brief: mitoem2-jurkat-cristae

Written after the fact from the delivery readme and tool check in this folder.

## Data
OpenOrganelle jrc_jurkat-1, the MitoEM 2.0 Jurkat test01 block, as Zarr: `Dataset002_ME2-Jurkat_test01_volume.zarr`
in `$AUTONATOR_MITO_EM_ROOT` (lab default `/projects/ag-bozek/data/MITO_EM/cristae`, read-only). Block 4112 x
1040 x 4112 voxels starting at s0 (1380, 772, 1312) (z, y, x). MitoEM 2.0 mitochondria instance labels (16 nm
NIfTI, 149 objects) in `$AUTONATOR_LAB_ROOT/data/em/`.
Annotated samples: `labels/` one npz per mitochondrion (`labels` uint8 0 background / 1 membrane / 2 ignore,
`s0_start`), 9 mitochondria labelled by an expert (8 drawn in x-z planes, one in z planes; one labelled twice).

## Imaging
FIB-SEM, voxel size 3.44 x 4 x 4 nm (z, y, x), uint8. 3D.

## What to annotate
Mitochondrial membranes (outer membrane, inner boundary membrane and cristae, one class) for every MitoEM 2.0
mitochondrion of the block, each mitochondrion as its own instance (touching neighbours not connected).

## Literature
MitoEM 2.0 (Jurkat test01) and the OpenOrganelle jrc_jurkat-1 dataset (Janelia); mitochondrial ultrastructure
(outer/inner membrane, cristae junctions).

## Output
As the samples: one npz per mitochondrion with `labels` and `s0_start`, plus `annotations.csv`; for viewing, Zarr
v3 arrays on the block grid (membranes, membrane instances, mitochondria).

## Notes
- The expert draws 10-15 voxel bands in x-z planes; judge labels in that plane.
- MitoEM 2.0 masks are blocky (16 nm) and a few objects are not mitochondria (e.g. id 101).
- Mitochondria mostly outside the block are skipped.
