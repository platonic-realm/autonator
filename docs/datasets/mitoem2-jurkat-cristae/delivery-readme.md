# jurkat_cristae_autonator

Automatic annotation of mitochondrial membranes (outer, inner boundary and cristae, one class) in the MitoEM 2.0
Jurkat test01 block of OpenOrganelle jrc_jurkat-1, made with the autonator MCP server.

All arrays are Zarr v3, axes (z, y, x), voxel size 3.44 x 4 x 4 nm (z, y, x), chunks 128^3, and share one
grid: the block that starts at s0 (1380, 772, 1312) of jrc_jurkat-1 (in webKnossos order x, y, z:
(1312, 772, 1380)), size 4112 x 1040 x 4112.

- em.zarr: the EM (uint8), as received.
- membranes.zarr: uint16; 1 = mito_mem (membranes), 2 = ignore (from the expert files), 0 = background.
  The 9 expert-labelled mitochondria carry the expert labels; the other 140 the automatic labels.
- mitochondria.zarr: uint32 instance ids of the 149 MitoEM 2.0 mitochondria (16 nm labels upscaled x4),
  used to place the membranes.
- expert_membranes.zarr: uint16; only the expert's labels (8 mitochondria drawn in x-z planes), for comparison.
- cristae_labels/: one npz per mitochondrion in the format received ("labels" uint8 0/1/2, "s0_start"),
  plus annotations.csv (which files are expert copies).

The expert drew in x-z planes (planes of constant y); judge the labels in that plane.

## Update: separate instances
- membrane_instances.zarr: uint32, every membrane voxel carries the id of its mitochondrion (MitoEM 2.0 object
  id), so touching mitochondria are not connected (117 touching pairs in this block). Where two mitochondria
  touch, the split follows the MitoEM 2.0 masks (16 nm, blocky), so some seams are straight.
- cristae_labels/ (replaced): each file now holds only its own mitochondrion's membranes (value 1);
  neighbours are 0 even when they touch. The 9 expert files are unchanged copies.
- Known: a few MitoEM 2.0 objects are not mitochondria (e.g. id 101, a streak along a cell membrane).

## Update 2: refined instances
- membrane_instances.zarr is replaced by the refined version: small gaps closed in the x-z planes (radius 2 px,
  within each mitochondrion) and pieces under 2000 voxels removed; on average 3.7 instead of 5.7 separate pieces
  per plane per mitochondrion.
- Mitochondria that lie mostly outside the block (cut by a block face, less than about half inside) are not
  segmented: 16 objects, listed in cristae_labels/annotations.csv. 4 of them (9, 26, 55, 61) were labelled by the
  expert and are kept as the expert files.

## Update 3 (final)
- Labels from detached dark blobs removed (a small section that is not connected in 3D to the body of its
  mitochondrion); touching neighbours keep a membrane piece whole when most of it is theirs.
- 137 files (12 mitochondria mostly outside the block are not segmented; listed in annotations.csv).
