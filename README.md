# spatial-gif

`spatial-gif` renders compact spatial panel plots from `.h5ad` files and animates selected cell annotations into a GIF.

This implementation is Python rather than Rust. That is deliberate: `.h5ad` and AnnData handling are much simpler in Python, while the renderer still stays reasonably fast by reusing a single Matplotlib figure, precomputing group indices, and updating point colors frame by frame.

## What It Supports

- Reads spatial coordinates from `adata.obsm["spatial"]` by default.
- Animates categorical annotations from `adata.obs`.
- Uses stored colors from `adata.uns["<annotation_column>_colors"]` when available.
- Supports `highlight` and `cumulative` animation modes.
- Supports annotation include/exclude selection.
- Supports group include/exclude filtering for sample-style panel layouts.
- Supports fixed row layouts, including one-row and two-row arrangements.
- Supports spot-size scaling and faster or slower transitions.
- Supports smooth in-between transition frames and pulsing active spots.
- Prints progress updates during loading, rendering, and GIF writing.

## Install

```bash
python3 -m pip install -e .
```

## Quick Start

Basic example:

```bash
spatial-gif \
  --input /path/to/data.h5ad \
  --output /path/to/cell_types.gif \
  --annotation-column cell_type
```

More customized example:

```bash
spatial-gif \
  --input /path/to/data.h5ad \
  --output /path/to/cell_types.gif \
  --annotation-column cell_type \
  --groupby sample_id \
  --groups-include sample_a sample_b sample_c sample_d \
  --annotations-exclude Doublet Unknown \
  --rows 2 \
  --mode highlight \
  --spot-size 4 \
  --spot-scale 0.5 \
  --frame-duration-ms 180 \
  --transition-frames 3 \
  --pulse-scale 1.35 \
  --hold-last-frames 3 \
  --title "Cell type animation"
```

Single-row layout:

```bash
spatial-gif \
  --input /path/to/data.h5ad \
  --output /path/to/one_row.gif \
  --annotation-column cell_type \
  --groupby sample_id \
  --one-row
```

## Python Example

```python
import anndata as ad

from spatial_gif import RenderConfig, render_annotation_gif

adata = ad.read_h5ad("sample.h5ad")

render_annotation_gif(
    adata,
    annotation_column="cell_type",
    output_path="cell_type.gif",
    annotation_exclude=["Doublet", "Unknown"],
    mode="highlight",
    config=RenderConfig(
        groupby="sample_id",
        groups_include=["sample_a", "sample_b", "sample_c", "sample_d"],
        rows=2,
        spot_size=4,
        spot_scale=0.5,
        frame_duration_ms=180,
        transition_frames=3,
        pulse_scale=1.35,
        hold_last_frames=3,
        title="Cell type animation",
    ),
)
```

## Default Behavior

- If `--groupby` is omitted and `adata.obs["sample_id"]` exists, `sample_id` is used automatically.
- If `--groupby` is omitted and `sample_id` does not exist, the plot falls back to a single panel.
- If `--annotations` is omitted, all annotation values present after filtering are animated.
- If both include and exclude filters are supplied, exclusion is applied after inclusion.
- If `--frame-duration-ms` is set, it overrides `--fps`.
- If `--transition-frames` is `0`, the renderer uses the original stepped behavior.
- If `--transition-frames` is greater than `0`, each annotation step gets extra tween frames before the final state frame.
- The CLI prints progress updates by default. Use `--quiet` to suppress them.

## CLI Options

### Inputs

- `--input`: input `.h5ad` file.
- `--output`: output `.gif` file.
- `--annotation-column`: categorical `obs` column to animate.
- `--spatial-key`: key in `adata.obsm` containing spatial coordinates. Default is `spatial`.

### Annotation Selection

- `--annotations`: explicit annotation subset and order.
- `--annotations-exclude`: annotation values to remove from the animation.
- `--mode`: `highlight` or `cumulative`.

### Grouping And Layout

- `--groupby`: `obs` column used to split the plot into panels.
- `--group-order`: explicit order for grouped panels.
- `--groups-include`: keep only selected values from the `groupby` column.
- `--groups-exclude`: drop selected values from the `groupby` column.
- `--rows`: force a fixed number of grouped panel rows, for example `--rows 2`.
- `--one-row`: shortcut for `--rows 1`.
- `--cols`: number of panel columns when `--rows` is not set.
- `--height`: total figure height in inches.
- `--legend-col-width`: width of the legend column in inches.
- `--panel-meta-columns`: `obs` columns appended to panel titles when present.

### Appearance

- `--spot-size`: base scatter marker size.
- `--spot-scale`: multiply the base spot size. Values below `1.0` make spots smaller.
- `--palette`: fallback Matplotlib colormap name when stored annotation colors are missing.
- `--background`: figure background color.
- `--grey-alpha`: alpha used for non-active cells.
- `--title`: optional title shown in the legend column.
- `--no-invert-y`: disable y-axis inversion.
- `--no-rasterized`: disable rasterized scatter rendering.
- `--dpi`: render DPI.

### Animation Timing

- `--fps`: frames per second when `--frame-duration-ms` is not set.
- `--frame-duration-ms`: explicit duration of each frame in milliseconds.
- `--transition-frames`: extra in-between frames inserted before each final annotation state.
- `--pulse-scale`: temporary size multiplier for the incoming active annotation during transitions.
- `--hold-first-frames`: repeat the first frame this many extra times.
- `--hold-last-frames`: repeat the last frame this many extra times.
- `--loop`: GIF loop count. `0` means loop forever.

### Runtime

- `--quiet`: suppress progress updates during loading and rendering.

## Progress Output

The CLI reports progress like:

```text
Loading AnnData from /path/to/data.h5ad
Loaded 125000 cells and 18000 variables
Preparing animation data...
Prepared animation for 84213 cells across 6 'sample_id' panel(s) with 9 annotation frame(s).
Rendering annotation 1/9: Astrocyte
Rendering annotation 2/9: Oligodendrocyte
...
Encoding GIF with 12 frame(s)...
Saved GIF to /path/to/out.gif
```

## Notes

- The tool currently targets categorical annotations in `adata.obs`.
- It expects 2D coordinates in the selected spatial key.
- Large legends with many annotation classes will still get visually dense; the renderer is optimized for animating a focused subset rather than hundreds of categories at once.
- When `rows` is fixed, the renderer computes the needed number of columns automatically.
- Smooth transitions increase GIF frame count and file size, especially for many annotation classes.
