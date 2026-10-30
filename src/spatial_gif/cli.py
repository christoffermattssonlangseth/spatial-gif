from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import anndata as ad

from spatial_gif.plotter import RenderConfig, render_annotation_gif


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render compact spatial plots from an h5ad file and export an annotation GIF."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input .h5ad file.")
    parser.add_argument("--output", required=True, type=Path, help="Output .gif file.")
    parser.add_argument(
        "--annotation-column",
        required=True,
        help="Categorical obs column whose values will be animated.",
    )
    parser.add_argument(
        "--annotations",
        nargs="+",
        default=None,
        help="Optional subset and order of annotation values to animate. Omit to animate all present values.",
    )
    parser.add_argument(
        "--annotations-exclude",
        nargs="+",
        default=None,
        help="Annotation values to exclude from the animation order.",
    )
    parser.add_argument(
        "--groupby",
        default=None,
        help="Obs column used to split the plot into panels. Defaults to sample_id when present.",
    )
    parser.add_argument(
        "--group-order",
        nargs="+",
        default=None,
        help="Explicit order for grouped panels.",
    )
    parser.add_argument(
        "--groups-include",
        nargs="+",
        default=None,
        help="Values from the groupby column to keep. If groupby is sample_id, these are the samples to keep.",
    )
    parser.add_argument(
        "--groups-exclude",
        nargs="+",
        default=None,
        help="Values from the groupby column to exclude.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Force a fixed number of panel rows. For example, --rows 2.",
    )
    parser.add_argument(
        "--one-row",
        action="store_true",
        help="Shortcut for --rows 1.",
    )
    parser.add_argument(
        "--spatial-key",
        default="spatial",
        help="Key in adata.obsm containing spatial coordinates.",
    )
    parser.add_argument(
        "--mode",
        choices=["highlight", "cumulative"],
        default="highlight",
        help="Animation mode for the selected annotations.",
    )
    parser.add_argument(
        "--palette",
        default=None,
        help="Fallback Matplotlib colormap name when annotation colors are not stored in adata.uns.",
    )
    parser.add_argument("--spot-size", type=float, default=8.0, help="Scatter marker size.")
    parser.add_argument(
        "--spot-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to spot size. Use values below 1.0 to make spots smaller.",
    )
    parser.add_argument("--cols", type=int, default=3, help="Number of panel columns.")
    parser.add_argument("--height", type=float, default=8.0, help="Figure height in inches.")
    parser.add_argument(
        "--legend-col-width",
        type=float,
        default=1.4,
        help="Width of the annotation legend column in inches.",
    )
    parser.add_argument("--dpi", type=int, default=140, help="Figure DPI.")
    parser.add_argument("--background", default="white", help="Figure background color.")
    parser.add_argument(
        "--grey-alpha",
        type=float,
        default=0.18,
        help="Alpha value used for non-active cells.",
    )
    parser.add_argument("--fps", type=float, default=2.0, help="Frames per second in the GIF.")
    parser.add_argument(
        "--frame-duration-ms",
        type=int,
        default=None,
        help="Explicit duration for each GIF frame in milliseconds. Lower values make transitions shorter and override --fps.",
    )
    parser.add_argument(
        "--transition-frames",
        type=int,
        default=0,
        help="Extra in-between frames inserted before each final annotation state for smoother transitions.",
    )
    parser.add_argument(
        "--pulse-scale",
        type=float,
        default=1.0,
        help="Temporary size multiplier applied to the active annotation during transition frames.",
    )
    parser.add_argument(
        "--hold-first-frames",
        type=int,
        default=0,
        help="Extra copies of the first frame to prepend.",
    )
    parser.add_argument(
        "--hold-last-frames",
        type=int,
        default=2,
        help="Extra copies of the last frame to append.",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=0,
        help="GIF loop count. 0 means loop forever.",
    )
    parser.add_argument("--title", default=None, help="Optional title shown in the legend column.")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress updates during loading and rendering.",
    )
    parser.add_argument(
        "--panel-meta-columns",
        nargs="+",
        default=["region", "course"],
        help="Obs columns to append to each panel title when they are present.",
    )
    parser.add_argument(
        "--no-invert-y",
        action="store_true",
        help="Disable y-axis inversion for spatial coordinates.",
    )
    parser.add_argument(
        "--no-rasterized",
        action="store_true",
        help="Disable rasterized scatter rendering.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.output.suffix.lower() != ".gif":
        parser.error("--output must end with .gif")
    if args.one_row and args.rows not in (None, 1):
        parser.error("--one-row cannot be combined with --rows values other than 1")

    def progress(message: str) -> None:
        if not args.quiet:
            print(message, file=sys.stderr, flush=True)

    progress(f"Loading AnnData from {args.input}")
    adata = ad.read_h5ad(args.input)
    progress(f"Loaded {adata.n_obs} cells and {adata.n_vars} variables")
    config = RenderConfig(
        spatial_key=args.spatial_key,
        groupby=args.groupby,
        group_order=args.group_order,
        groups_include=args.groups_include,
        groups_exclude=args.groups_exclude,
        rows=1 if args.one_row else args.rows,
        one_row=args.one_row,
        spot_size=args.spot_size,
        spot_scale=args.spot_scale,
        cols=args.cols,
        height=args.height,
        legend_col_width=args.legend_col_width,
        rasterized=not args.no_rasterized,
        invert_y=not args.no_invert_y,
        dpi=args.dpi,
        background=args.background,
        grey_alpha=args.grey_alpha,
        title=args.title,
        fps=args.fps,
        frame_duration_ms=args.frame_duration_ms,
        transition_frames=args.transition_frames,
        pulse_scale=args.pulse_scale,
        hold_first_frames=args.hold_first_frames,
        hold_last_frames=args.hold_last_frames,
        loop=args.loop,
        panel_meta_columns=tuple(args.panel_meta_columns),
    )

    render_annotation_gif(
        adata,
        annotation_column=args.annotation_column,
        output_path=args.output,
        annotations=args.annotations,
        annotation_exclude=args.annotations_exclude,
        palette=args.palette,
        mode=args.mode,
        config=config,
        progress_callback=None if args.quiet else progress,
    )
    return 0
