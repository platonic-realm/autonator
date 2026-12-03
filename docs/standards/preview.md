# Preview standard

`preview/` holds a random sample of annotated items, drawn so a person can check the annotations by eye in a few
minutes. The sample is drawn with a recorded seed (in `index.html` and `preview.json`), so the same seed and
input give the same sample. `index.html` shows every view of every sampled item.

## Minimum views per data family

The agent may add more views; these are the minimum.

| family | views per item |
|---|---|
| 2D images | raw image next to the overlay (outlines in class colours), with a legend |
| 3D volumes | three slices (raw over overlay); orthogonal sections XZ and YZ at the true aspect ratio; a 3D surface render, whole and with a cutaway |
| time-lapse | segmented video (MP4) with track ids; label-mask frames; trajectories; lineage tree |
| whole-slide / very large images | an overview with region outlines and numbered tile frames; zoomed tiles at full resolution |

## Making a preview

The renderer in `src/autonator/preview` draws all four families, from tasks of the server or from image and
label files:

```
# from the server's tasks (semantic layer, legend from the task's classes)
python -m autonator.preview --family volume --tasks-root /path/to/tasks --task block1 --out <dataset>/preview

# from files: one label file per image, same name (+ optional suffix)
python -m autonator.preview --family 2d --images raw/ --labels annotations/ --label-suffix _mask \
    --axes yxc --classes '{"nucleus": 1, "vessel": 2}' --out <dataset>/preview --seed 7 -n 20

# time-lapse: labels are track ids; optional track tables "id first_frame last_frame parent" per item
python -m autonator.preview --family timelapse --images movies/ --labels tracks/ --axes tyx \
    --tracks track_tables/ --out <dataset>/preview
```

Options: `--seed` (default 0), `-n` items (default 12), `--pixel-size` per spatial axis (for the true aspect of
3D sections), `--layer instances` to draw a task's object ids instead of its classes.

Without OpenCV installed (the `preview` extra), time-lapse videos are written as animated GIFs instead of MP4.
Previews for data that do not fit these families, or datasets whose own format the renderer does not read
(e.g. polygons in JSON), are drawn by the agent with its own code, following the same minimum.
