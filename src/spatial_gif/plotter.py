from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd
from PIL import Image

_mpl_config_dir = Path(tempfile.gettempdir()) / "spatial_gif_mpl"
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.gridspec import GridSpec


AnimationMode = Literal["highlight", "cumulative"]
ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class RenderConfig:
    spatial_key: str = "spatial"
    groupby: str | None = None
    group_order: Sequence[str] | None = None
    groups_include: Sequence[str] | None = None
    groups_exclude: Sequence[str] | None = None
    rows: int | None = None
    one_row: bool = False
    spot_size: float = 8.0
    spot_scale: float = 1.0
    cols: int = 3
    height: float = 8.0
    legend_col_width: float = 1.4
    rasterized: bool = True
    invert_y: bool = True
    dpi: int = 140
    background: str = "white"
    grey_alpha: float = 0.18
    title: str | None = None
    fps: float = 2.0
    frame_duration_ms: int | None = None
    transition_frames: int = 0
    pulse_scale: float = 1.0
    hold_first_frames: int = 0
    hold_last_frames: int = 2
    loop: int = 0
    panel_meta_columns: tuple[str, ...] = ("region", "course")


@dataclass(slots=True)
class _PreparedAnimation:
    coords: np.ndarray
    annotation_column: str
    full_categories: list[str]
    selected_annotations: list[str]
    selected_codes: np.ndarray
    annotation_codes: np.ndarray
    category_rgba: np.ndarray
    grey_frame: np.ndarray
    groupby: str | None
    group_names: list[str]
    group_indices: list[np.ndarray]
    panel_titles: list[str]


def _emit_progress(progress_callback: ProgressCallback | None, message: str) -> None:
    if progress_callback is not None:
        progress_callback(message)


def scale_spot_size(spot_size: float, factor: float = 1.0, min_size: float = 0.1) -> float:
    if factor <= 0:
        raise ValueError("Spot size scale factor must be greater than 0.")
    if min_size <= 0:
        raise ValueError("Minimum spot size must be greater than 0.")
    return max(float(spot_size) * float(factor), float(min_size))


def resolve_frame_duration_ms(config: RenderConfig) -> int:
    if config.frame_duration_ms is not None:
        if config.frame_duration_ms <= 0:
            raise ValueError("frame_duration_ms must be greater than 0.")
        return int(config.frame_duration_ms)
    return int(round(1000 / config.fps))


def _ease_smoothstep(progress: float) -> float:
    clipped = min(max(float(progress), 0.0), 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _interpolate_rgba(start: np.ndarray, end: np.ndarray, progress: float) -> np.ndarray:
    return start + ((end - start) * float(progress))


def _is_categorical_series(series: pd.Series) -> bool:
    return isinstance(series.dtype, pd.CategoricalDtype)


def _resolve_string_order(series: pd.Series, explicit_order: Sequence[str] | None = None) -> list[str]:
    present = set(series.dropna().astype(str))
    if explicit_order is not None:
        order = [str(value) for value in explicit_order]
        missing = [value for value in order if value not in present]
        if missing:
            raise ValueError(
                f"Requested values not present in the data: {', '.join(missing)}"
            )
        return order

    if _is_categorical_series(series):
        categories = series.cat.remove_unused_categories().cat.categories
        return [str(value) for value in categories]

    values = series.dropna().astype(str).unique().tolist()
    return sorted(values)


def _deduplicate_strings(values: Sequence[str]) -> list[str]:
    deduplicated: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        deduplicated.append(value)
        seen.add(value)
    return deduplicated


def _select_values(
    present_values: Sequence[str],
    include: Sequence[str] | None,
    exclude: Sequence[str] | None,
    label: str,
) -> list[str]:
    ordered_present = [str(value) for value in present_values]
    present_lookup = set(ordered_present)

    if include is None:
        selected = list(ordered_present)
    else:
        requested = _deduplicate_strings([str(value) for value in include])
        missing = [value for value in requested if value not in present_lookup]
        if missing:
            raise ValueError(f"Requested {label} not present in the data: {', '.join(missing)}")
        selected = requested

    if exclude is not None:
        blocked = _deduplicate_strings([str(value) for value in exclude])
        missing = [value for value in blocked if value not in present_lookup]
        if missing:
            raise ValueError(f"Requested excluded {label} not present in the data: {', '.join(missing)}")
        blocked_lookup = set(blocked)
        selected = [value for value in selected if value not in blocked_lookup]

    if not selected:
        raise ValueError(f"No {label} remain after applying include/exclude filters.")
    return selected


def _filter_adata_by_groups(adata, config: RenderConfig) -> tuple[object, str | None, Sequence[str] | None]:
    resolved_groupby = config.groupby
    if resolved_groupby is None and "sample_id" in adata.obs.columns:
        resolved_groupby = "sample_id"

    if config.groups_include is None and config.groups_exclude is None:
        return adata, resolved_groupby, config.group_order

    if resolved_groupby is None:
        raise ValueError("Group filters require a groupby column or an adata.obs['sample_id'] column.")
    if resolved_groupby not in adata.obs.columns:
        raise KeyError(f"groupby {resolved_groupby!r} not found in adata.obs")

    group_series = adata.obs[resolved_groupby]
    present_groups = _resolve_string_order(group_series)
    selected_groups = _select_values(
        present_values=present_groups,
        include=config.groups_include,
        exclude=config.groups_exclude,
        label=f"values for {resolved_groupby!r}",
    )
    keep_mask = group_series.astype("string").isin(selected_groups).to_numpy()
    filtered = adata if bool(np.all(keep_mask)) else adata[keep_mask]

    effective_group_order = config.group_order
    if effective_group_order is None and config.groups_include is not None:
        effective_group_order = selected_groups
    return filtered, resolved_groupby, effective_group_order


def _resolve_grouping(
    adata,
    groupby: str | None,
    group_order: Sequence[str] | None,
) -> tuple[str | None, list[str], list[np.ndarray]]:
    if groupby is None and "sample_id" in adata.obs.columns:
        groupby = "sample_id"

    if groupby is None:
        return None, ["All cells"], [np.arange(adata.n_obs, dtype=int)]

    if groupby not in adata.obs.columns:
        raise KeyError(f"groupby {groupby!r} not found in adata.obs")

    group_series = adata.obs[groupby]
    if group_order is not None:
        order = [str(value) for value in group_order]
        present = set(group_series.dropna().astype(str))
        group_names = [value for value in order if value in present]
    elif _is_categorical_series(group_series) and group_series.cat.ordered:
        categories = [str(value) for value in group_series.cat.categories]
        present = set(group_series.dropna().astype(str))
        group_names = [value for value in categories if value in present]
    else:
        group_names = sorted(group_series.dropna().astype(str).unique().tolist())

    group_codes = pd.Categorical(group_series.astype("string"), categories=group_names).codes
    group_indices = [np.flatnonzero(group_codes == idx) for idx in range(len(group_names))]
    return groupby, group_names, group_indices


def _sample_palette(cmap_name: str, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros((0, 4), dtype=float)
    cmap = plt.get_cmap(cmap_name)
    if n == 1:
        points = np.array([0.5])
    else:
        points = np.linspace(0.05, 0.95, n)
    return np.array([mcolors.to_rgba(cmap(point)) for point in points], dtype=float)


def _resolve_category_colors(
    categories: Sequence[str],
    adata,
    annotation_column: str,
    palette: str | dict[str, str] | Sequence[str] | None,
) -> np.ndarray:
    if isinstance(palette, dict):
        missing = [category for category in categories if category not in palette]
        if missing:
            raise ValueError(
                f"Palette mapping is missing categories: {', '.join(missing)}"
            )
        colors = [palette[category] for category in categories]
    elif isinstance(palette, str):
        return _sample_palette(palette, len(categories))
    elif palette is not None:
        if len(palette) < len(categories):
            raise ValueError("Palette sequence is shorter than the number of categories.")
        colors = list(palette)[: len(categories)]
    elif f"{annotation_column}_colors" in adata.uns:
        stored_colors = list(adata.uns[f"{annotation_column}_colors"])
        annotation_series = adata.obs[annotation_column]
        if _is_categorical_series(annotation_series):
            all_categories = [str(value) for value in annotation_series.cat.categories]
            if len(stored_colors) == len(all_categories):
                color_map = {
                    category: stored_colors[index]
                    for index, category in enumerate(all_categories)
                }
                colors = [color_map[category] for category in categories]
            elif len(stored_colors) == len(categories):
                colors = stored_colors
            else:
                raise ValueError(
                    f"{annotation_column}_colors length does not match categorical values in adata.obs."
                )
        else:
            colors = stored_colors
            if len(colors) != len(categories):
                raise ValueError(
                    f"{annotation_column}_colors length does not match the number of categories."
                )
    else:
        default_cmap = "tab20" if len(categories) <= 20 else "gist_ncar"
        return _sample_palette(default_cmap, len(categories))

    return np.array([mcolors.to_rgba(color) for color in colors], dtype=float)


def _build_panel_title(
    adata,
    groupby: str | None,
    group_name: str,
    group_index: np.ndarray,
    meta_columns: Sequence[str],
) -> str:
    if group_index.size == 0:
        return group_name

    meta_strings: list[str] = []
    obs_slice = adata.obs.iloc[group_index]
    for column in meta_columns:
        if column not in obs_slice.columns:
            continue
        values = obs_slice[column].dropna().astype(str).unique()
        if len(values) == 0:
            meta_strings.append(f"{column}: unknown")
        elif len(values) == 1:
            meta_strings.append(f"{column}: {values[0]}")
        else:
            meta_strings.append(f"{column}: mixed")

    if groupby is None:
        return "All cells" if not meta_strings else f"All cells\n[{ ' | '.join(meta_strings) }]"
    return group_name if not meta_strings else f"{group_name}\n[{ ' | '.join(meta_strings) }]"


def _prepare_animation(
    adata,
    annotation_column: str,
    annotations: Sequence[str] | None,
    annotation_exclude: Sequence[str] | None,
    palette: str | dict[str, str] | Sequence[str] | None,
    config: RenderConfig,
) -> _PreparedAnimation:
    if config.cols < 1:
        raise ValueError("cols must be at least 1")
    if config.rows is not None and config.rows < 1:
        raise ValueError("rows must be at least 1 when specified")
    if config.fps <= 0:
        raise ValueError("fps must be greater than 0")
    if config.spot_size <= 0:
        raise ValueError("spot_size must be greater than 0")
    if config.spot_scale <= 0:
        raise ValueError("spot_scale must be greater than 0")
    if config.frame_duration_ms is not None and config.frame_duration_ms <= 0:
        raise ValueError("frame_duration_ms must be greater than 0")
    if config.transition_frames < 0:
        raise ValueError("transition_frames must be non-negative")
    if config.pulse_scale < 1.0:
        raise ValueError("pulse_scale must be at least 1.0")
    if config.hold_first_frames < 0 or config.hold_last_frames < 0:
        raise ValueError("Hold frame counts must be non-negative.")
    if not 0 <= config.grey_alpha <= 1:
        raise ValueError("grey_alpha must be between 0 and 1.")

    filtered_adata, resolved_groupby, effective_group_order = _filter_adata_by_groups(adata, config)

    if config.spatial_key not in filtered_adata.obsm:
        raise KeyError(f"Spatial key {config.spatial_key!r} not found in adata.obsm")
    if annotation_column not in filtered_adata.obs.columns:
        raise KeyError(f"Annotation column {annotation_column!r} not found in adata.obs")

    coords = np.asarray(filtered_adata.obsm[config.spatial_key])[:, :2]
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError("Spatial coordinates must be a two-dimensional array with at least two columns.")

    annotation_series = filtered_adata.obs[annotation_column]
    full_categories = _resolve_string_order(annotation_series)
    selected_annotations = _select_values(
        present_values=full_categories,
        include=annotations,
        exclude=annotation_exclude,
        label=f"annotation values for {annotation_column!r}",
    )
    if not selected_annotations:
        raise ValueError(f"No annotation values found for {annotation_column!r}.")

    full_lookup = {category: index for index, category in enumerate(full_categories)}
    selected_codes = np.array([full_lookup[annotation] for annotation in selected_annotations], dtype=int)
    annotation_codes = pd.Categorical(
        annotation_series.astype("string"),
        categories=full_categories,
    ).codes.astype(int)

    category_rgba = _resolve_category_colors(full_categories, filtered_adata, annotation_column, palette)

    grey_value = 0.85 if str(config.background).lower() not in {"black", "#000000", "k"} else 0.35
    grey_rgba = np.array([grey_value, grey_value, grey_value, config.grey_alpha], dtype=float)
    grey_frame = np.repeat(grey_rgba[np.newaxis, :], filtered_adata.n_obs, axis=0)
    grey_frame[annotation_codes < 0] = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)

    groupby, group_names, group_indices = _resolve_grouping(
        filtered_adata,
        resolved_groupby,
        effective_group_order,
    )
    panel_titles = [
        _build_panel_title(
            filtered_adata,
            groupby,
            group_name,
            group_index,
            config.panel_meta_columns,
        )
        for group_name, group_index in zip(group_names, group_indices)
    ]

    return _PreparedAnimation(
        coords=coords,
        annotation_column=annotation_column,
        full_categories=full_categories,
        selected_annotations=selected_annotations,
        selected_codes=selected_codes,
        annotation_codes=annotation_codes,
        category_rgba=category_rgba,
        grey_frame=grey_frame,
        groupby=groupby,
        group_names=group_names,
        group_indices=group_indices,
        panel_titles=panel_titles,
    )


class _SpatialGifFigure:
    def __init__(self, prepared: _PreparedAnimation, config: RenderConfig) -> None:
        self.prepared = prepared
        self.config = config
        self.text_color = (
            "white"
            if str(config.background).lower() in {"black", "#000000", "k"}
            else "black"
        )
        self.effective_spot_size = scale_spot_size(config.spot_size, config.spot_scale)
        self.base_point_sizes = np.full(prepared.coords.shape[0], self.effective_spot_size, dtype=float)
        self.legend_marker_size = 6.0

        panel_count = max(1, len(prepared.group_names))
        if config.one_row:
            self.rows = 1
            self.cols = panel_count
        elif config.rows is not None:
            self.rows = min(config.rows, panel_count)
            self.cols = math.ceil(panel_count / self.rows)
        else:
            self.cols = min(max(1, config.cols), panel_count)
            self.rows = math.ceil(panel_count / self.cols)

        panel_total_width = config.height * self.cols * 0.6 / max(self.rows, 1)
        figure_width = panel_total_width + config.legend_col_width
        single_panel_width = max(panel_total_width / self.cols, 0.5)
        legend_ratio = max(config.legend_col_width / single_panel_width, 0.25)

        self.figure = plt.figure(figsize=(figure_width, config.height), dpi=config.dpi)
        self.figure.patch.set_facecolor(config.background)
        self.canvas = FigureCanvasAgg(self.figure)

        grid = GridSpec(
            self.rows,
            self.cols + 1,
            figure=self.figure,
            width_ratios=[1] * self.cols + [legend_ratio],
            wspace=0.02,
            hspace=0.02,
        )

        self.scatter_artists = []
        for group_number, (group_index, panel_title) in enumerate(
            zip(prepared.group_indices, prepared.panel_titles)
        ):
            row, col = divmod(group_number, self.cols)
            axis = self.figure.add_subplot(grid[row, col])
            axis.set_facecolor(config.background)
            xy = prepared.coords[group_index]
            scatter = axis.scatter(
                xy[:, 0],
                -xy[:, 1],
                c=prepared.grey_frame[group_index],
                s=self.effective_spot_size,
                marker="o",
                linewidths=0,
                rasterized=config.rasterized,
            )
            axis.set_title(panel_title, fontsize=6, pad=2, color=self.text_color)
            axis.set_aspect("equal")
            if config.invert_y:
                axis.invert_yaxis()
            axis.set_axis_off()
            self.scatter_artists.append(scatter)

        for blank_number in range(panel_count, self.rows * self.cols):
            row, col = divmod(blank_number, self.cols)
            axis = self.figure.add_subplot(grid[row, col])
            axis.set_facecolor(config.background)
            axis.axis("off")

        self.legend_axis = self.figure.add_subplot(grid[:, -1])
        self.legend_axis.set_facecolor(config.background)
        self.legend_axis.axis("off")

        self.title_text = self.legend_axis.text(
            0.0,
            0.98,
            config.title or prepared.annotation_column,
            transform=self.legend_axis.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color=self.text_color,
            fontweight="bold",
        )
        self.info_text = self.legend_axis.text(
            0.0,
            0.90,
            "",
            transform=self.legend_axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color=self.text_color,
        )

        annotation_count = len(prepared.selected_annotations)
        if annotation_count == 1:
            y_positions = np.array([0.55])
        else:
            y_positions = np.linspace(0.78, 0.08, annotation_count)
        self.legend_font_size = 8 if annotation_count <= 12 else 6 if annotation_count <= 20 else 5

        inactive_marker_color = mcolors.to_hex((0.75, 0.75, 0.75))
        self.legend_markers = []
        self.legend_texts = []
        for y_position, annotation in zip(y_positions, prepared.selected_annotations):
            marker, = self.legend_axis.plot(
                [0.05],
                [y_position],
                marker="o",
                linestyle="",
                markersize=self.legend_marker_size,
                markerfacecolor=inactive_marker_color,
                markeredgecolor=inactive_marker_color,
                transform=self.legend_axis.transAxes,
            )
            text = self.legend_axis.text(
                0.14,
                y_position,
                annotation,
                transform=self.legend_axis.transAxes,
                ha="left",
                va="center",
                fontsize=self.legend_font_size,
                color=self.text_color,
                alpha=0.65,
            )
            self.legend_markers.append(marker)
            self.legend_texts.append(text)

        self.figure.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)

    def update(
        self,
        frame_colors: np.ndarray,
        point_sizes: np.ndarray,
        active_codes: np.ndarray,
        current_label: str,
        step_number: int,
        active_count: int,
        total_steps: int,
        current_emphasis: float = 1.0,
        pulse_factor: float = 1.0,
    ) -> None:
        for scatter, group_index in zip(self.scatter_artists, self.prepared.group_indices):
            scatter.set_facecolors(frame_colors[group_index])
            scatter.set_sizes(point_sizes[group_index])

        if self.config.title:
            self.title_text.set_text(self.config.title)
            self.info_text.set_text(
                f"{self.prepared.annotation_column}: {current_label}\n"
                f"Step {step_number + 1}/{total_steps} | Cells: {active_count}"
            )
        else:
            self.title_text.set_text(f"{self.prepared.annotation_column}: {current_label}")
            self.info_text.set_text(
                f"Step {step_number + 1}/{total_steps} | Cells: {active_count}"
            )

        active_lookup = set(active_codes.tolist())
        current_code = int(active_codes[-1]) if active_codes.size else None
        inactive_marker_color = mcolors.to_hex((0.75, 0.75, 0.75))

        for index, (marker, text) in enumerate(zip(self.legend_markers, self.legend_texts)):
            category_code = int(self.prepared.selected_codes[index])
            marker_size = self.legend_marker_size
            text_alpha = 0.65
            text_font_size = self.legend_font_size
            if category_code in active_lookup:
                color = mcolors.to_hex(self.prepared.category_rgba[category_code])
                marker.set_markerfacecolor(color)
                marker.set_markeredgecolor(color)
                if category_code == current_code:
                    marker_size *= pulse_factor
                    text_alpha = 0.65 + (0.35 * current_emphasis)
                    text_font_size *= 1.0 + (0.12 * (pulse_factor - 1.0))
                    text.set_fontweight("bold")
                else:
                    text_alpha = 0.85
                    text.set_fontweight("normal")
            else:
                marker.set_markerfacecolor(inactive_marker_color)
                marker.set_markeredgecolor(inactive_marker_color)
                text.set_fontweight("normal")
            marker.set_markersize(marker_size)
            text.set_alpha(text_alpha)
            text.set_fontsize(text_font_size)

    def capture_frame(self) -> np.ndarray:
        self.canvas.draw()
        width, height = self.canvas.get_width_height()
        buffer = np.frombuffer(self.canvas.buffer_rgba(), dtype=np.uint8)
        return buffer.reshape(height, width, 4)[..., :3].copy()

    def close(self) -> None:
        plt.close(self.figure)


def render_annotation_gif(
    adata,
    annotation_column: str,
    output_path: str | Path,
    annotations: Sequence[str] | None = None,
    annotation_exclude: Sequence[str] | None = None,
    palette: str | dict[str, str] | Sequence[str] | None = None,
    mode: AnimationMode = "highlight",
    config: RenderConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    if mode not in {"highlight", "cumulative"}:
        raise ValueError("mode must be 'highlight' or 'cumulative'")

    render_config = config or RenderConfig()
    _emit_progress(progress_callback, "Preparing animation data...")
    prepared = _prepare_animation(
        adata=adata,
        annotation_column=annotation_column,
        annotations=annotations,
        annotation_exclude=annotation_exclude,
        palette=palette,
        config=render_config,
    )
    if prepared.groupby is None:
        _emit_progress(
            progress_callback,
            (
                f"Prepared animation for {prepared.coords.shape[0]} cells in a single panel "
                f"with {len(prepared.selected_annotations)} annotation frame(s)."
            ),
        )
    else:
        _emit_progress(
            progress_callback,
            (
                f"Prepared animation for {prepared.coords.shape[0]} cells across "
                f"{len(prepared.group_names)} '{prepared.groupby}' panel(s) with "
                f"{len(prepared.selected_annotations)} annotation frame(s)."
            ),
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    total_steps = len(prepared.selected_annotations)
    renderer = _SpatialGifFigure(prepared, render_config)
    frames: list[Image.Image] = []
    previous_frame_colors = prepared.grey_frame.copy()
    try:
        for step_number, current_label in enumerate(prepared.selected_annotations):
            _emit_progress(
                progress_callback,
                f"Rendering annotation {step_number + 1}/{total_steps}: {current_label}",
            )
            if mode == "highlight":
                active_codes = prepared.selected_codes[step_number : step_number + 1]
            else:
                active_codes = prepared.selected_codes[: step_number + 1]

            target_frame_colors = prepared.grey_frame.copy()
            active_mask = np.isin(prepared.annotation_codes, active_codes)
            target_frame_colors[active_mask] = prepared.category_rgba[prepared.annotation_codes[active_mask]]

            transition_progress_points: list[float] = []
            if render_config.transition_frames > 0:
                transition_progress_points.extend(
                    (transition_index + 1) / (render_config.transition_frames + 1)
                    for transition_index in range(render_config.transition_frames)
                )
            transition_progress_points.append(1.0)

            current_code = int(active_codes[-1]) if active_codes.size else None
            for transition_progress in transition_progress_points:
                eased_progress = _ease_smoothstep(transition_progress)
                frame_colors = _interpolate_rgba(
                    previous_frame_colors,
                    target_frame_colors,
                    eased_progress,
                )
                point_sizes = renderer.base_point_sizes.copy()
                pulse_factor = 1.0
                if current_code is not None and render_config.pulse_scale > 1.0:
                    pulse_factor = 1.0 + (
                        (render_config.pulse_scale - 1.0) * math.sin(math.pi * eased_progress)
                    )
                    point_sizes[prepared.annotation_codes == current_code] *= pulse_factor

                renderer.update(
                    frame_colors=frame_colors,
                    point_sizes=point_sizes,
                    active_codes=active_codes,
                    current_label=current_label,
                    step_number=step_number,
                    active_count=int(active_mask.sum()),
                    total_steps=total_steps,
                    current_emphasis=eased_progress,
                    pulse_factor=pulse_factor,
                )
                frames.append(Image.fromarray(renderer.capture_frame()))
            previous_frame_colors = target_frame_colors
    finally:
        renderer.close()

    expanded_frames: list[Image.Image] = []
    expanded_frames.extend(frames[0].copy() for _ in range(render_config.hold_first_frames))
    expanded_frames.extend(frames)
    expanded_frames.extend(frames[-1].copy() for _ in range(render_config.hold_last_frames))

    duration_ms = resolve_frame_duration_ms(render_config)
    _emit_progress(progress_callback, f"Encoding GIF with {len(expanded_frames)} frame(s)...")
    expanded_frames[0].save(
        output,
        save_all=True,
        append_images=expanded_frames[1:],
        duration=duration_ms,
        loop=render_config.loop,
        optimize=False,
    )
    _emit_progress(progress_callback, f"Saved GIF to {output}")
    return output
