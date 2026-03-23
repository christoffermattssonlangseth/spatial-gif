# spatial-gif

`spatial-gif` builds compact spatial panel plots from `.h5ad` files and animates selected cell annotations into a GIF.

The first implementation is Python rather than Rust. That is deliberate: `.h5ad` and AnnData handling are materially simpler in Python, and the speed-sensitive part is handled by reusing a single Matplotlib figure, precomputing group indices, and only updating point colors frame to frame.

## What It Does

- Reads spatial coordinates from `adata.obsm["spatial"]` by default.
- Splits the plot into compact panels with `sample_id`-style grouping.
- Uses annotation colors from `adata.uns["<annotation>_colors"]` when available.
- Animates one annotation at a time or cumulatively into a GIF.
- Greys out non-active cells in the same spirit as `plot_spatial_compact_fast.py`.

## Install

```bash
python3 -m pip install -e .
```

## CLI Example

```bash
spatial-gif \
  --input /path/to/data.h5ad \
  --output /path/to/cell_types.gif \
  --annotation-column cell_type \
  --groupby sample_id \
  --groups-include sample_a sample_b \
  --rows 2 \
  --annotations-exclude Doublet Unknown \
  --spot-scale 0.5 \
  --frame-duration-ms 180 \
  --mode highlight \
  --spot-size 4 \
  --fps 2
```

If `--groupby` is omitted, the tool uses `sample_id` when present and otherwise falls back to a single panel. If `--annotations` is omitted, all present annotation values are animated.

The CLI prints progress updates by default while it loads the `.h5ad`, prepares filters, renders frames, and writes the GIF. Use `--quiet` to suppress those updates.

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
    config=RenderConfig(
        groupby="sample_id",
        groups_include=["sample_a", "sample_b"],
        rows=2,
        spot_size=4,
        spot_scale=0.5,
        frame_duration_ms=180,
        fps=2,
    ),
)
```

## Main Options

- `--annotation-column`: categorical `obs` column to animate.
- `--annotations`: optional subset and explicit order of categories. If omitted, all present categories are used.
- `--annotations-exclude`: remove one or more categories from the animation order.
- `--groupby`: optional `obs` column used for compact panels.
- `--groups-include`: keep only selected values from the `groupby` column.
- `--groups-exclude`: drop selected values from the `groupby` column.
- `--rows`: force a fixed number of grouped panel rows.
- `--one-row`: shortcut for `--rows 1`.
- `--mode`: `highlight` or `cumulative`.
- `--palette`: fallback Matplotlib colormap name if no stored colors exist in `adata.uns`.
- `--spot-scale`: multiply the base spot size. Values below `1.0` make spots smaller.
- `--frame-duration-ms`: explicit per-frame duration. Lower values make transitions shorter and override `--fps`.
- `--quiet`: suppress progress updates.
- `--hold-first-frames` and `--hold-last-frames`: extra repeated frames at the beginning or end.

## Notes

- The tool currently targets categorical annotations in `adata.obs`.
- It expects 2D coordinates in the selected spatial key.
- If both inclusion and exclusion are supplied, exclusion is applied after inclusion.
- Large legends with many annotation classes will still be visually dense; the renderer is optimized for a selected subset rather than hundreds of classes in one GIF.
