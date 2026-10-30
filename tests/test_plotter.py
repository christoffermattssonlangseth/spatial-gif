from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from PIL import Image

from spatial_gif import RenderConfig, render_annotation_gif, resolve_frame_duration_ms, scale_spot_size
from spatial_gif.plotter import _SpatialGifFigure, _prepare_animation


def _build_test_adata() -> AnnData:
    cell_types = ["Astrocyte"] * 12 + ["Neuron"] * 12 + ["Oligodendrocyte"] * 12
    sample_ids = (
        ["sample_a"] * 6
        + ["sample_b"] * 6
        + ["sample_a"] * 6
        + ["sample_b"] * 6
        + ["sample_a"] * 6
        + ["sample_b"] * 6
    )
    x = np.tile(np.arange(6), 6)
    y = np.repeat(np.arange(6), 6)

    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(cell_types, ordered=True),
            "sample_id": pd.Categorical(sample_ids, ordered=True),
            "region": ["cortex" if sample_id == "sample_a" else "white_matter" for sample_id in sample_ids],
        },
        index=[f"cell_{index}" for index in range(len(cell_types))],
    )

    adata = AnnData(
        X=np.zeros((len(cell_types), 1), dtype=float),
        obs=obs,
        var=pd.DataFrame(index=["dummy_gene"]),
    )
    adata.obsm["spatial"] = np.column_stack([x[: len(cell_types)], y[: len(cell_types)]])
    adata.uns["cell_type_colors"] = ["#1b9e77", "#d95f02", "#7570b3"]
    return adata


def test_render_annotation_gif_creates_expected_number_of_frames(tmp_path) -> None:
    adata = _build_test_adata()
    output = tmp_path / "cell_types.gif"

    render_annotation_gif(
        adata,
        annotation_column="cell_type",
        output_path=output,
        annotations=["Astrocyte", "Neuron", "Oligodendrocyte"],
        config=RenderConfig(
            groupby="sample_id",
            cols=2,
            height=4,
            dpi=100,
            fps=2,
            hold_first_frames=0,
            hold_last_frames=0,
        ),
    )

    assert output.exists()
    with Image.open(output) as image:
        assert image.n_frames == 3
        assert image.size[0] > 0
        assert image.size[1] > 0


def test_render_annotation_gif_supports_group_filters_and_annotation_exclusion(tmp_path) -> None:
    adata = _build_test_adata()
    output = tmp_path / "filtered.gif"

    render_annotation_gif(
        adata,
        annotation_column="cell_type",
        output_path=output,
        annotation_exclude=["Neuron"],
        config=RenderConfig(
            groupby="sample_id",
            groups_include=["sample_b"],
            cols=1,
            height=4,
            dpi=100,
            fps=2,
            hold_first_frames=0,
            hold_last_frames=0,
        ),
    )

    assert output.exists()
    with Image.open(output) as image:
        assert image.n_frames == 2
        assert image.size[0] > 0
        assert image.size[1] > 0


def test_render_annotation_gif_emits_progress_updates(tmp_path) -> None:
    adata = _build_test_adata()
    output = tmp_path / "progress.gif"
    messages: list[str] = []

    render_annotation_gif(
        adata,
        annotation_column="cell_type",
        output_path=output,
        annotations=["Astrocyte", "Neuron"],
        config=RenderConfig(
            groupby="sample_id",
            cols=2,
            height=4,
            dpi=100,
            fps=2,
            hold_first_frames=0,
            hold_last_frames=0,
        ),
        progress_callback=messages.append,
    )

    assert output.exists()
    assert messages[0] == "Preparing animation data..."
    assert "Prepared animation for 36 cells across 2 'sample_id' panel(s) with 2 annotation frame(s)." in messages
    assert "Rendering annotation 1/2: Astrocyte" in messages
    assert "Rendering annotation 2/2: Neuron" in messages
    assert "Encoding GIF with 2 frame(s)..." in messages
    assert messages[-1] == f"Saved GIF to {output}"


def test_scale_spot_size_and_frame_duration_helpers() -> None:
    assert scale_spot_size(8.0, factor=0.5) == 4.0
    assert scale_spot_size(0.05, factor=0.5) == 0.1
    assert resolve_frame_duration_ms(RenderConfig(fps=4.0)) == 250
    assert resolve_frame_duration_ms(RenderConfig(fps=4.0, frame_duration_ms=120)) == 120


def test_render_annotation_gif_honors_explicit_frame_duration(tmp_path) -> None:
    adata = _build_test_adata()
    output = tmp_path / "fast.gif"

    render_annotation_gif(
        adata,
        annotation_column="cell_type",
        output_path=output,
        annotations=["Astrocyte", "Neuron"],
        config=RenderConfig(
            groupby="sample_id",
            cols=2,
            height=4,
            dpi=100,
            frame_duration_ms=120,
            hold_first_frames=0,
            hold_last_frames=0,
        ),
    )

    with Image.open(output) as image:
        assert image.info["duration"] == 120


def test_render_annotation_gif_supports_smooth_transitions_and_pulse(tmp_path) -> None:
    adata = _build_test_adata()
    output = tmp_path / "smooth.gif"

    render_annotation_gif(
        adata,
        annotation_column="cell_type",
        output_path=output,
        annotations=["Astrocyte", "Neuron"],
        config=RenderConfig(
            groupby="sample_id",
            cols=2,
            height=4,
            dpi=100,
            transition_frames=2,
            pulse_scale=1.3,
            hold_first_frames=0,
            hold_last_frames=0,
        ),
    )

    with Image.open(output) as image:
        assert image.n_frames == 6
        assert image.size[0] > 0
        assert image.size[1] > 0


def test_one_row_layout_forces_single_row() -> None:
    adata = _build_test_adata()
    config = RenderConfig(groupby="sample_id", one_row=True, cols=1, height=4, dpi=100)
    prepared = _prepare_animation(
        adata=adata,
        annotation_column="cell_type",
        annotations=["Astrocyte", "Neuron"],
        annotation_exclude=None,
        palette=None,
        config=config,
    )
    figure = _SpatialGifFigure(prepared, config)
    try:
        assert figure.rows == 1
        assert figure.cols == len(prepared.group_names)
    finally:
        figure.close()


def test_fixed_row_layout_supports_two_rows() -> None:
    adata = _build_test_adata()
    config = RenderConfig(groupby="sample_id", rows=2, cols=1, height=4, dpi=100)
    prepared = _prepare_animation(
        adata=adata,
        annotation_column="cell_type",
        annotations=["Astrocyte", "Neuron"],
        annotation_exclude=None,
        palette=None,
        config=config,
    )
    figure = _SpatialGifFigure(prepared, config)
    try:
        assert figure.rows == 2
        assert figure.cols == 1
    finally:
        figure.close()
