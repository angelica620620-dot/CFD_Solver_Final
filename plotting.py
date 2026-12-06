"""Reusable plotting functions for Part 4 wetting and drying."""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np


def conservative_to_plotting_fields(
    state: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return depth, velocities, speed, and wet mask."""
    state = np.asarray(
        state,
        dtype=float,
    )

    if (
        state.ndim != 3
        or state.shape[0] != 3
    ):
        raise ValueError(
            "A conservative state must have shape (3, ny, nx)."
        )

    if not np.all(
        np.isfinite(state)
    ):
        raise FloatingPointError(
            "The conservative plotting state contains nonfinite values."
        )

    h = state[0]
    wet = h > dry_depth
    denominator = np.maximum(
        h,
        velocity_depth,
    )

    u = np.zeros_like(
        h,
        dtype=float,
    )
    v = np.zeros_like(
        h,
        dtype=float,
    )
    np.divide(
        state[1],
        denominator,
        out=u,
        where=wet,
    )
    np.divide(
        state[2],
        denominator,
        out=v,
        where=wet,
    )

    speed = np.sqrt(
        u * u + v * v
    )

    return h, u, v, speed, wet


def plotting_extent(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
) -> tuple[
    float,
    float,
    float,
    float,
]:
    """Return image edges inferred from cell-center coordinates."""
    x_centers = np.asarray(
        x_centers,
        dtype=float,
    )
    y_centers = np.asarray(
        y_centers,
        dtype=float,
    )

    if (
        x_centers.ndim != 1
        or y_centers.ndim != 1
        or x_centers.size == 0
        or y_centers.size == 0
    ):
        raise ValueError(
            "x_centers and y_centers must be nonempty 1D arrays."
        )

    dx = (
        x_centers[1] - x_centers[0]
        if x_centers.size > 1
        else 1.0
    )
    dy = (
        y_centers[1] - y_centers[0]
        if y_centers.size > 1
        else 1.0
    )

    return (
        float(x_centers[0] - 0.5 * dx),
        float(x_centers[-1] + 0.5 * dx),
        float(y_centers[0] - 0.5 * dy),
        float(y_centers[-1] + 0.5 * dy),
    )


def finite_color_limits(
    values: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return finite, nonsingular color limits."""
    values = np.asarray(
        values,
        dtype=float,
    )

    if mask is not None:
        mask = np.asarray(
            mask,
            dtype=bool,
        )
        selected = values[mask]
    else:
        selected = values.ravel()

    selected = selected[
        np.isfinite(selected)
    ]

    if selected.size == 0:
        return 0.0, 1.0

    minimum = float(
        np.min(selected)
    )
    maximum = float(
        np.max(selected)
    )

    if minimum == maximum:
        padding = max(
            1.0e-12,
            0.05 * max(
                abs(minimum),
                1.0,
            ),
        )
        return (
            minimum - padding,
            maximum + padding,
        )

    return minimum, maximum


def symmetric_velocity_limit(
    values: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Return a safe symmetric limit for cross-channel velocity."""
    selected = np.asarray(
        values,
        dtype=float,
    )[mask]

    if selected.size:
        maximum = float(
            np.max(
                np.abs(selected)
            )
        )
    else:
        maximum = 0.0

    return (
        maximum
        if maximum > 0.0
        else 1.0e-12
    )


def percentile_color_limits(
    values: np.ndarray,
    mask: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> tuple[float, float]:
    """Return nonsingular percentile limits for display only."""
    values = np.asarray(
        values,
        dtype=float,
    )
    mask = np.asarray(
        mask,
        dtype=bool,
    )

    if values.shape != mask.shape:
        raise ValueError(
            "values and mask must have the same shape."
        )

    if not (
        0.0 <= lower_percentile
        < upper_percentile
        <= 100.0
    ):
        raise ValueError(
            "Color-limit percentiles must satisfy "
            "0 <= lower < upper <= 100."
        )

    selected = values[
        mask & np.isfinite(values)
    ]

    if selected.size == 0:
        return 0.0, 1.0

    lower = float(
        np.percentile(
            selected,
            lower_percentile,
        )
    )
    upper = float(
        np.percentile(
            selected,
            upper_percentile,
        )
    )

    if (
        not np.isfinite(lower)
        or not np.isfinite(upper)
        or lower >= upper
    ):
        return finite_color_limits(
            selected
        )

    return lower, upper


def percentile_symmetric_limit(
    values: np.ndarray,
    mask: np.ndarray,
    percentile: float = 99.0,
) -> float:
    """Return a symmetric percentile limit for display only."""
    values = np.asarray(
        values,
        dtype=float,
    )
    mask = np.asarray(
        mask,
        dtype=bool,
    )

    if values.shape != mask.shape:
        raise ValueError(
            "values and mask must have the same shape."
        )

    if not 0.0 < percentile <= 100.0:
        raise ValueError(
            "The symmetric-limit percentile must be in (0, 100]."
        )

    selected = np.abs(
        values[
            mask & np.isfinite(values)
        ]
    )

    if selected.size == 0:
        return 1.0e-12

    limit = float(
        np.percentile(
            selected,
            percentile,
        )
    )

    if limit > 0.0 and np.isfinite(limit):
        return limit

    maximum = float(
        np.max(selected)
    )

    return (
        maximum
        if maximum > 0.0 and np.isfinite(maximum)
        else 1.0e-12
    )


def masked_colormap(
    name: str,
    dry_color: str = "lightgray",
):
    """Return a colormap that displays masked dry cells clearly."""
    colormap = plt.get_cmap(
        name
    ).copy()
    colormap.set_bad(
        dry_color
    )
    return colormap


def add_roughness_boundaries(
    axis: plt.Axes,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    roughness_region_ids: np.ndarray | None,
) -> None:
    """Draw dashed boundaries around configured roughness regions."""
    if roughness_region_ids is None:
        return

    region_ids = np.asarray(
        roughness_region_ids,
        dtype=int,
    )

    if (
        region_ids.ndim != 2
        or region_ids.shape
        != (
            y_centers.size,
            x_centers.size,
        )
        or np.max(region_ids) <= 0
    ):
        return

    maximum_id = int(
        np.max(region_ids)
    )
    levels = (
        np.arange(
            maximum_id,
            dtype=float,
        )
        + 0.5
    )

    axis.contour(
        x_centers,
        y_centers,
        region_ids,
        levels=levels,
        colors="black",
        linewidths=1.0,
        linestyles="dashed",
        zorder=5,
    )


def plot_summary(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    bed: np.ndarray,
    final_state: np.ndarray,
    diagnostic_times: np.ndarray,
    mass_residuals: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
    show: bool = True,
) -> plt.Figure:
    """Plot centerline profiles and cumulative mass conservation."""
    x_centers = np.asarray(
        x_centers,
        dtype=float,
    )
    y_centers = np.asarray(
        y_centers,
        dtype=float,
    )
    bed = np.asarray(
        bed,
        dtype=float,
    )
    diagnostic_times = np.asarray(
        diagnostic_times,
        dtype=float,
    )
    mass_residuals = np.asarray(
        mass_residuals,
        dtype=float,
    )

    h, u, _, _, wet = (
        conservative_to_plotting_fields(
            final_state,
            dry_depth,
            velocity_depth,
        )
    )

    ny, nx = h.shape
    if bed.shape != (ny, nx):
        raise ValueError(
            "bed must have the same (ny, nx) shape as depth."
        )
    if x_centers.shape != (nx,):
        raise ValueError(
            "x_centers is inconsistent with final_state."
        )
    if y_centers.shape != (ny,):
        raise ValueError(
            "y_centers is inconsistent with final_state."
        )
    if (
        diagnostic_times.shape
        != mass_residuals.shape
    ):
        raise ValueError(
            "Diagnostic times and mass residuals must align."
        )

    center_index = int(
        np.argmin(
            np.abs(
                y_centers
                - 0.5
                * (
                    y_centers[0]
                    + y_centers[-1]
                )
            )
        )
    )

    center_bed = bed[
        center_index
    ]
    center_h = h[
        center_index
    ]
    center_u = u[
        center_index
    ]
    center_wet = wet[
        center_index
    ]
    center_eta = (
        center_bed + center_h
    )
    center_eta_plot = np.where(
        center_wet,
        center_eta,
        np.nan,
    )
    center_u_plot = np.where(
        center_wet,
        center_u,
        np.nan,
    )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 8),
    )

    axes[0, 0].plot(
        x_centers,
        center_bed,
        color="saddlebrown",
        label="Bed elevation",
    )
    axes[0, 0].plot(
        x_centers,
        center_eta_plot,
        color="royalblue",
        label="Wet-cell water surface",
    )
    axes[0, 0].set_title(
        "Centerline bed and water surface"
    )
    axes[0, 0].set_ylabel(
        "Elevation [m]"
    )
    axes[0, 0].legend()
    axes[0, 0].grid(
        alpha=0.3
    )

    axes[0, 1].plot(
        x_centers,
        center_h,
        color="teal",
    )
    axes[0, 1].axhline(
        dry_depth,
        color="gray",
        linestyle="--",
        linewidth=1.0,
        label="Dry-depth threshold",
    )
    axes[0, 1].set_title(
        "Centerline water depth"
    )
    axes[0, 1].set_ylabel(
        "Depth h [m]"
    )
    axes[0, 1].legend()
    axes[0, 1].grid(
        alpha=0.3
    )

    axes[1, 0].plot(
        x_centers,
        center_u_plot,
        color="darkorange",
    )
    axes[1, 0].set_title(
        "Centerline downstream velocity"
    )
    axes[1, 0].set_xlabel(
        "x [m]"
    )
    axes[1, 0].set_ylabel(
        "Downstream velocity u [m/s]"
    )
    axes[1, 0].grid(
        alpha=0.3
    )

    axes[1, 1].plot(
        diagnostic_times,
        mass_residuals,
        color="purple",
    )
    axes[1, 1].axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
    )
    axes[1, 1].set_title(
        "Corrected cumulative mass-balance residual"
    )
    axes[1, 1].set_xlabel(
        "Simulation time [s]"
    )
    axes[1, 1].set_ylabel(
        "Mass residual [m$^3$]"
    )
    axes[1, 1].grid(
        alpha=0.3
    )

    axes[0, 0].set_xlabel(
        "x [m]"
    )
    axes[0, 1].set_xlabel(
        "x [m]"
    )

    figure.suptitle(
        "Part 4 centerline profiles and verification "
        f"(y = {y_centers[center_index]:.2f} m)"
    )
    figure.tight_layout(
        rect=(0.0, 0.0, 1.0, 0.95)
    )

    if show:
        plt.show()

    return figure


def plot_fields(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    roughness: np.ndarray,
    final_state: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
    roughness_region_ids: np.ndarray | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot cropped wet-cell velocity, depth, and flow direction."""
    x_centers = np.asarray(
        x_centers,
        dtype=float,
    )
    y_centers = np.asarray(
        y_centers,
        dtype=float,
    )
    roughness = np.asarray(
        roughness,
        dtype=float,
    )

    h, u, v, speed, wet = (
        conservative_to_plotting_fields(
            final_state,
            dry_depth,
            velocity_depth,
        )
    )
    ny, nx = h.shape

    if roughness.shape != (ny, nx):
        raise ValueError(
            "roughness must have shape (ny, nx)."
        )

    extent = plotting_extent(
        x_centers,
        y_centers,
    )

    requested_x_minimum = 25.0
    if extent[1] > requested_x_minimum:
        display_x_minimum = max(
            extent[0],
            requested_x_minimum,
        )
        display_columns = (
            x_centers >= display_x_minimum
        )
    else:
        display_x_minimum = extent[0]
        display_columns = np.ones(
            x_centers.size,
            dtype=bool,
        )

    if not np.any(display_columns):
        display_x_minimum = extent[0]
        display_columns = np.ones(
            x_centers.size,
            dtype=bool,
        )

    displayed_wet = (
        wet
        & display_columns[np.newaxis, :]
    )

    velocity_colormap = masked_colormap(
        "viridis"
    )
    depth_colormap = masked_colormap(
        "viridis",
        dry_color="saddlebrown",
    )
    cross_colormap = masked_colormap(
        "RdBu_r"
    )
    speed_colormap = masked_colormap(
        "plasma"
    )

    masked_u = np.ma.masked_where(
        ~wet,
        u,
    )
    masked_h = np.ma.masked_where(
        ~wet,
        h,
    )
    masked_v = np.ma.masked_where(
        ~wet,
        v,
    )
    masked_speed = np.ma.masked_where(
        ~wet,
        speed,
    )

    downstream_minimum, downstream_maximum = (
        percentile_color_limits(
            u,
            displayed_wet,
            lower_percentile=1.0,
            upper_percentile=99.0,
        )
    )
    speed_minimum, speed_maximum = (
        percentile_color_limits(
            speed,
            displayed_wet,
            lower_percentile=1.0,
            upper_percentile=99.0,
        )
    )
    maximum_absolute_v = (
        percentile_symmetric_limit(
            v,
            displayed_wet,
            percentile=99.0,
        )
    )

    _, depth_maximum = percentile_color_limits(
        h,
        displayed_wet,
        lower_percentile=0.0,
        upper_percentile=99.0,
    )
    depth_minimum = 0.0

    if depth_maximum <= depth_minimum:
        selected_depths = h[
            displayed_wet
        ]
        depth_maximum = (
            float(
                np.max(selected_depths)
            )
            if selected_depths.size
            else 1.0
        )
        depth_maximum = max(
            depth_maximum,
            depth_minimum + 1.0e-12,
        )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 7),
        sharex=True,
        sharey=True,
    )

    downstream_image = axes[0, 0].imshow(
        masked_u,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=velocity_colormap,
        vmin=downstream_minimum,
        vmax=downstream_maximum,
    )
    axes[0, 0].set_title(
        "Downstream velocity u"
    )
    figure.colorbar(
        downstream_image,
        ax=axes[0, 0],
        extend="both",
        label="Downstream velocity u [m/s]",
    )

    depth_image = axes[0, 1].imshow(
        masked_h,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=depth_colormap,
        vmin=depth_minimum,
        vmax=depth_maximum,
    )
    axes[0, 1].set_title(
        "Water depth h (brown = dry)"
    )
    figure.colorbar(
        depth_image,
        ax=axes[0, 1],
        extend="max",
        label="Wet-cell depth h [m]",
    )

    cross_image = axes[1, 0].imshow(
        masked_v,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=cross_colormap,
        vmin=-maximum_absolute_v,
        vmax=maximum_absolute_v,
    )
    axes[1, 0].set_title(
        "Cross-channel velocity v"
    )
    figure.colorbar(
        cross_image,
        ax=axes[1, 0],
        extend="both",
        label="Cross-channel velocity v [m/s]",
    )

    speed_image = axes[1, 1].imshow(
        masked_speed,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=speed_colormap,
        vmin=speed_minimum,
        vmax=speed_maximum,
    )
    axes[1, 1].set_title(
        "Velocity magnitude and direction"
    )
    figure.colorbar(
        speed_image,
        ax=axes[1, 1],
        extend="both",
        label="Velocity magnitude |V| [m/s]",
    )

    visible_x_indices = np.flatnonzero(
        display_columns
    )
    x_indices = np.unique(
        np.linspace(
            visible_x_indices[0],
            visible_x_indices[-1],
            min(
                visible_x_indices.size,
                40,
            ),
            dtype=int,
        )
    )

    if ny <= 24:
        y_indices = np.arange(
            ny,
            dtype=int,
        )
    else:
        y_indices = np.unique(
            np.linspace(
                0,
                ny - 1,
                min(ny, 16),
                dtype=int,
            )
        )

    sampled_u = u[
        np.ix_(
            y_indices,
            x_indices,
        )
    ]
    sampled_v = v[
        np.ix_(
            y_indices,
            x_indices,
        )
    ]
    sampled_wet = wet[
        np.ix_(
            y_indices,
            x_indices,
        )
    ]
    x_arrows, y_arrows = np.meshgrid(
        x_centers[x_indices],
        y_centers[y_indices],
    )

    quiver = axes[1, 1].quiver(
        x_arrows[sampled_wet],
        y_arrows[sampled_wet],
        sampled_u[sampled_wet],
        sampled_v[sampled_wet],
        color="white",
        angles="xy",
        scale_units="inches",
        scale=13.0,
        width=0.0015,
        headwidth=3.0,
        headlength=4.0,
        headaxislength=3.5,
        pivot="mid",
        zorder=4,
    )
    axes[1, 1].quiverkey(
        quiver,
        X=0.76,
        Y=1.10,
        U=1.0,
        label="1 m/s",
        labelpos="E",
        coordinates="axes",
    )

    for axis in axes.flat:
        add_roughness_boundaries(
            axis,
            x_centers,
            y_centers,
            roughness_region_ids,
        )
        axis.set_xlim(
            display_x_minimum,
            extent[1],
        )

    for row in range(2):
        axes[row, 0].set_ylabel(
            "y [m]"
        )
    for column in range(2):
        axes[1, column].set_xlabel(
            "x [m]"
        )

    figure.suptitle(
        "Part 4 wetting-and-drying shallow-water solution\n"
        "Displayed domain: "
        f"x >= {display_x_minimum:.1f} m; "
        "the inlet-adjustment region is omitted\n"
        "Velocity colors use displayed wet-cell 1st–99th percentile "
        "limits; depth uses 0–99th percentile limits; "
        "numerical values are unchanged",
        fontsize=11,
    )
    figure.tight_layout(
        rect=(0.0, 0.0, 1.0, 0.87)
    )

    if show:
        plt.show()

    return figure


def cell_bar_geometry(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return flattened lower corners and sizes for 3D cell blocks."""
    x_centers = np.asarray(
        x_centers,
        dtype=float,
    )
    y_centers = np.asarray(
        y_centers,
        dtype=float,
    )
    dx = (
        x_centers[1] - x_centers[0]
        if x_centers.size > 1
        else 1.0
    )
    dy = (
        y_centers[1] - y_centers[0]
        if y_centers.size > 1
        else 1.0
    )
    x_grid, y_grid = np.meshgrid(
        x_centers,
        y_centers,
    )

    return (
        (x_grid - 0.5 * dx).ravel(),
        (y_grid - 0.5 * dy).ravel(),
        np.full(
            x_grid.size,
            dx,
            dtype=float,
        ),
        np.full(
            y_grid.size,
            dy,
            dtype=float,
        ),
    )


def block_display_base(
    bed: np.ndarray,
) -> float:
    """Return a visual datum below the lowest bed block."""
    minimum = float(
        np.min(bed)
    )
    span = float(
        np.max(bed) - minimum
    )
    return minimum - max(
        0.05,
        0.08 * max(
            span,
            1.0,
        ),
    )


def block_edge_options(
    show_wireframe: bool,
    color: str,
) -> tuple[str, float]:
    """Return edge styling for 3D finite-volume blocks."""
    if show_wireframe:
        return color, 0.25

    return "none", 0.0


def format_block_axis(
    axis,
    title: str,
    z_minimum: float,
    z_maximum: float,
) -> None:
    """Apply shared labels and view settings to block plots."""
    axis.set_title(
        title
    )
    axis.set_xlabel(
        "x [m]"
    )
    axis.set_ylabel(
        "y [m]"
    )
    axis.set_zlabel(
        "Elevation [m]"
    )
    axis.set_zlim(
        z_minimum,
        z_maximum
        + max(
            1.0e-6,
            0.04
            * max(
                z_maximum - z_minimum,
                1.0,
            ),
        ),
    )
    axis.view_init(
        elev=25.0,
        azim=-65.0,
    )


def plot_surface_3d(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    bed: np.ndarray,
    final_state: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
    show_wireframe: bool = True,
    show: bool = True,
) -> plt.Figure:
    """Plot finite-volume bed blocks and wet water columns."""
    del velocity_depth

    bed = np.asarray(
        bed,
        dtype=float,
    )
    h = np.asarray(
        final_state,
        dtype=float,
    )[0]
    wet = h > dry_depth

    (
        x_lower,
        y_lower,
        cell_widths,
        cell_heights,
    ) = cell_bar_geometry(
        x_centers,
        y_centers,
    )

    display_base = block_display_base(
        bed
    )
    flattened_bed = bed.ravel()
    flattened_h = h.ravel()
    flattened_wet = wet.ravel()

    bed_edge, bed_width = (
        block_edge_options(
            show_wireframe,
            "black",
        )
    )
    water_edge, water_width = (
        block_edge_options(
            show_wireframe,
            "navy",
        )
    )

    if show_wireframe:
        bed_width = 0.08
        water_width = 0.12

    figure = plt.figure(
        figsize=(14, 8)
    )
    axis = figure.add_subplot(
        111,
        projection="3d",
    )

    axis.bar3d(
        x_lower,
        y_lower,
        np.full(
            flattened_bed.size,
            display_base,
        ),
        cell_widths,
        cell_heights,
        flattened_bed - display_base,
        color="saddlebrown",
        edgecolor=bed_edge,
        linewidth=bed_width,
        shade=False,
        alpha=0.35,
        zsort="min",
    )

    if np.any(flattened_wet):
        minimum_depth, maximum_depth = (
            finite_color_limits(
                flattened_h,
                flattened_wet,
            )
        )
        normalization = Normalize(
            vmin=minimum_depth,
            vmax=maximum_depth,
        )
        colormap = plt.get_cmap(
            "Blues"
        )
        water_colors = colormap(
            normalization(
                flattened_h[flattened_wet]
            )
        )
        water_colors[:, 3] = 0.98

        axis.bar3d(
            x_lower[flattened_wet],
            y_lower[flattened_wet],
            flattened_bed[flattened_wet],
            cell_widths[flattened_wet],
            cell_heights[flattened_wet],
            flattened_h[flattened_wet],
            color=water_colors,
            edgecolor=water_edge,
            linewidth=water_width,
            shade=False,
            zsort="max",
        )

        color_source = ScalarMappable(
            norm=normalization,
            cmap=colormap,
        )
        color_source.set_array(
            flattened_h[flattened_wet]
        )
        figure.colorbar(
            color_source,
            ax=axis,
            shrink=0.68,
            pad=0.08,
            label="Wet-cell depth h [m]",
        )

    eta_wet = (
        flattened_bed[flattened_wet]
        + flattened_h[flattened_wet]
    )
    z_maximum = (
        float(np.max(eta_wet))
        if eta_wet.size
        else float(np.max(flattened_bed))
    )

    format_block_axis(
        axis,
        "Finite-volume bed cells and wet water columns",
        display_base,
        z_maximum,
    )
    axis.view_init(
        elev=20.0,
        azim=-55.0,
    )
    figure.tight_layout()

    if show:
        plt.show()

    return figure


def plot_roughness_3d(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    bed: np.ndarray,
    roughness: np.ndarray,
    show_wireframe: bool = True,
    show: bool = True,
) -> plt.Figure:
    """Plot bed blocks colored by Manning roughness."""
    bed = np.asarray(
        bed,
        dtype=float,
    )
    roughness = np.asarray(
        roughness,
        dtype=float,
    )

    if bed.shape != roughness.shape:
        raise ValueError(
            "bed and roughness must have the same shape."
        )

    (
        x_lower,
        y_lower,
        cell_widths,
        cell_heights,
    ) = cell_bar_geometry(
        x_centers,
        y_centers,
    )
    display_base = block_display_base(
        bed
    )
    flattened_bed = bed.ravel()
    flattened_roughness = roughness.ravel()

    minimum_n, maximum_n = finite_color_limits(
        flattened_roughness
    )
    normalization = Normalize(
        vmin=minimum_n,
        vmax=maximum_n,
    )
    colormap = plt.get_cmap(
        "viridis"
    )
    colors = colormap(
        normalization(
            flattened_roughness
        )
    )
    edge, line_width = block_edge_options(
        show_wireframe,
        "black",
    )

    figure = plt.figure(
        figsize=(14, 8)
    )
    axis = figure.add_subplot(
        111,
        projection="3d",
    )
    axis.bar3d(
        x_lower,
        y_lower,
        np.full(
            flattened_bed.size,
            display_base,
        ),
        cell_widths,
        cell_heights,
        flattened_bed - display_base,
        color=colors,
        edgecolor=edge,
        linewidth=line_width,
        shade=False,
        zsort="average",
    )

    color_source = ScalarMappable(
        norm=normalization,
        cmap=colormap,
    )
    color_source.set_array(
        flattened_roughness
    )
    figure.colorbar(
        color_source,
        ax=axis,
        shrink=0.68,
        pad=0.08,
        label="Manning roughness n [s/m$^{1/3}$]",
    )

    format_block_axis(
        axis,
        "Finite-volume bed cells colored by Manning roughness",
        display_base,
        float(np.max(flattened_bed)),
    )
    figure.tight_layout()

    if show:
        plt.show()

    return figure


def history_field(
    state: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
    field: Literal[
        "depth",
        "speed",
    ],
) -> np.ma.MaskedArray:
    """Return one masked field from a stored conservative state."""
    h, _, _, speed, wet = (
        conservative_to_plotting_fields(
            state,
            dry_depth,
            velocity_depth,
        )
    )

    values = (
        h
        if field == "depth"
        else speed
    )
    return np.ma.masked_where(
        ~wet,
        values,
    )


def animate_solution(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    snapshot_times: np.ndarray,
    snapshot_states: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
    field: Literal[
        "depth",
        "speed",
    ],
    frame_interval_ms: int = 100,
    repeat: bool = True,
    show: bool = True,
) -> tuple[
    plt.Figure,
    FuncAnimation,
]:
    """Animate cropped wet-cell depth or velocity magnitude."""
    x_centers = np.asarray(
        x_centers,
        dtype=float,
    )
    y_centers = np.asarray(
        y_centers,
        dtype=float,
    )
    snapshot_times = np.asarray(
        snapshot_times,
        dtype=float,
    )
    snapshot_states = np.asarray(
        snapshot_states,
        dtype=float,
    )

    expected_shape = (
        snapshot_times.size,
        3,
        y_centers.size,
        x_centers.size,
    )
    if (
        snapshot_times.size == 0
        or snapshot_states.shape
        != expected_shape
    ):
        raise ValueError(
            "No valid stored solution history is available."
        )
    if frame_interval_ms <= 0:
        raise ValueError(
            "frame_interval_ms must be positive."
        )

    fields = [
        history_field(
            state,
            dry_depth,
            velocity_depth,
            field,
        )
        for state in snapshot_states
    ]

    extent = plotting_extent(
        x_centers,
        y_centers,
    )

    requested_x_minimum = 25.0
    if extent[1] > requested_x_minimum:
        display_x_minimum = max(
            extent[0],
            requested_x_minimum,
        )
        display_columns = (
            x_centers >= display_x_minimum
        )
    else:
        display_x_minimum = extent[0]
        display_columns = np.ones(
            x_centers.size,
            dtype=bool,
        )

    if not np.any(display_columns):
        display_x_minimum = extent[0]
        display_columns = np.ones(
            x_centers.size,
            dtype=bool,
        )

    valid_chunks: list[np.ndarray] = []
    for item in fields:
        displayed_item = item[
            :,
            display_columns,
        ]
        if displayed_item.count() > 0:
            valid_chunks.append(
                displayed_item.compressed()
            )

    valid_values = (
        np.concatenate(
            valid_chunks
        )
        if valid_chunks
        else np.asarray(
            [0.0, 1.0],
            dtype=float,
        )
    )
    valid_mask = np.isfinite(
        valid_values
    )

    if field == "depth":
        _, maximum = percentile_color_limits(
            valid_values,
            valid_mask,
            lower_percentile=0.0,
            upper_percentile=99.0,
        )
        minimum = 0.0

        if maximum <= minimum:
            maximum = max(
                minimum + 1.0e-12,
                float(
                    np.max(
                        valid_values[valid_mask]
                    )
                )
                if np.any(valid_mask)
                else 1.0,
            )

        title_name = "Water depth"
        label = "Wet-cell depth h [m]"
        scale_note = (
            "Fixed displayed wet-cell 0–99th percentile history scale"
        )
        colorbar_extend = "max"
        colormap = masked_colormap(
            "viridis",
            dry_color="saddlebrown",
        )
    else:
        minimum, maximum = percentile_color_limits(
            valid_values,
            valid_mask,
            lower_percentile=1.0,
            upper_percentile=99.0,
        )

        title_name = "Velocity magnitude"
        label = "Velocity magnitude |V| [m/s]"
        scale_note = (
            "Fixed displayed wet-cell 1st–99th percentile history scale"
        )
        colorbar_extend = "both"
        colormap = masked_colormap(
            "plasma"
        )

    figure, axis = plt.subplots(
        figsize=(12, 4.5)
    )
    image = axis.imshow(
        fields[0],
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=colormap,
        vmin=minimum,
        vmax=maximum,
    )
    figure.colorbar(
        image,
        ax=axis,
        extend=colorbar_extend,
        label=label,
    )
    axis.set_xlim(
        display_x_minimum,
        extent[1],
    )
    axis.set_xlabel(
        "x [m]"
    )
    axis.set_ylabel(
        "y [m]"
    )

    display_note = (
        f"Displayed domain: x >= {display_x_minimum:.1f} m; "
        "inlet-adjustment region omitted; stored values unchanged"
    )

    title = axis.set_title(
        f"{title_name}, "
        f"t = {snapshot_times[0]:.3f} s\n"
        f"{scale_note}\n"
        f"{display_note}"
    )

    def update(
        frame_index: int,
    ) -> tuple:
        image.set_data(
            fields[frame_index]
        )
        title.set_text(
            f"{title_name}, "
            f"t = {snapshot_times[frame_index]:.3f} s\n"
            f"{scale_note}\n"
            f"{display_note}"
        )
        return image, title

    animation = FuncAnimation(
        figure,
        update,
        frames=snapshot_times.size,
        interval=frame_interval_ms,
        repeat=repeat,
        blit=False,
    )
    figure.tight_layout()

    if show:
        plt.show()

    return figure, animation


def positive_log_plot_copy(
    values: np.ndarray,
) -> np.ndarray:
    """Replace nonpositive plotting values with a data-based floor."""
    values = np.asarray(
        values,
        dtype=float,
    )
    positive = values[
        values > 0.0
    ]
    floor = (
        max(
            float(np.min(positive)) * 0.1,
            np.finfo(float).tiny,
        )
        if positive.size
        else 1.0e-16
    )
    plotted = values.copy()
    plotted[
        plotted <= 0.0
    ] = floor
    return plotted


def fixed_log_limits(
    *arrays: np.ndarray,
) -> tuple[float, float]:
    """Return fixed padded limits for logarithmic axes."""
    combined = np.concatenate(
        [
            positive_log_plot_copy(
                array
            ).ravel()
            for array in arrays
        ]
    )
    minimum = float(
        np.min(combined)
    )
    maximum = float(
        np.max(combined)
    )

    if minimum == maximum:
        return (
            minimum / 10.0,
            maximum * 10.0,
        )

    return (
        minimum / 1.5,
        maximum * 1.5,
    )


def fixed_linear_limits(
    values: np.ndarray,
) -> tuple[float, float]:
    """Return fixed padded limits for a linear axis."""
    values = np.asarray(
        values,
        dtype=float,
    )
    minimum = min(
        float(np.min(values)),
        0.0,
    )
    maximum = max(
        float(np.max(values)),
        0.0,
    )

    if minimum == maximum:
        padding = max(
            1.0e-12,
            abs(minimum) * 0.1,
        )
    else:
        padding = 0.08 * (
            maximum - minimum
        )

    return (
        minimum - padding,
        maximum + padding,
    )


def animate_residuals(
    residual_times: np.ndarray,
    residual_h: np.ndarray,
    residual_hu: np.ndarray,
    residual_hv: np.ndarray,
    discharge_imbalance: np.ndarray,
    diagnostic_times: np.ndarray,
    mass_residuals: np.ndarray,
    frame_interval_ms: int = 100,
    repeat: bool = True,
    show: bool = True,
) -> tuple[
    plt.Figure,
    FuncAnimation,
]:
    """Animate residual curves progressively through stored time."""
    residual_times = np.asarray(
        residual_times,
        dtype=float,
    )
    residual_h = np.asarray(
        residual_h,
        dtype=float,
    )
    residual_hu = np.asarray(
        residual_hu,
        dtype=float,
    )
    residual_hv = np.asarray(
        residual_hv,
        dtype=float,
    )
    discharge_imbalance = np.asarray(
        discharge_imbalance,
        dtype=float,
    )
    diagnostic_times = np.asarray(
        diagnostic_times,
        dtype=float,
    )
    mass_residuals = np.asarray(
        mass_residuals,
        dtype=float,
    )

    residual_shape = residual_times.shape
    if (
        residual_times.size == 0
        or residual_h.shape != residual_shape
        or residual_hu.shape != residual_shape
        or residual_hv.shape != residual_shape
        or discharge_imbalance.shape != residual_shape
    ):
        raise ValueError(
            "Residual histories are missing or not aligned."
        )
    if (
        diagnostic_times.size == 0
        or diagnostic_times.shape
        != mass_residuals.shape
    ):
        raise ValueError(
            "Mass-residual history is missing or not aligned."
        )

    plotted_h = positive_log_plot_copy(
        residual_h
    )
    plotted_hu = positive_log_plot_copy(
        residual_hu
    )
    plotted_hv = positive_log_plot_copy(
        residual_hv
    )
    plotted_q = positive_log_plot_copy(
        discharge_imbalance
    )

    state_limits = fixed_log_limits(
        plotted_h,
        plotted_hu,
        plotted_hv,
    )
    discharge_limits = fixed_log_limits(
        plotted_q
    )
    mass_limits = fixed_linear_limits(
        mass_residuals
    )

    final_time = float(
        max(
            residual_times[-1],
            diagnostic_times[-1],
        )
    )
    x_limits = (
        0.0,
        final_time
        if final_time > 0.0
        else 1.0,
    )

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(12, 10),
        sharex=True,
    )

    line_h, = axes[0].plot(
        [],
        [],
        color="royalblue",
        label=r"$R_h$ [m/s]",
    )
    line_hu, = axes[0].plot(
        [],
        [],
        color="darkorange",
        label=r"$R_{hu}$ [m$^2$/s$^2$]",
    )
    line_hv, = axes[0].plot(
        [],
        [],
        color="seagreen",
        label=r"$R_{hv}$ [m$^2$/s$^2$]",
    )
    axes[0].set_yscale(
        "log"
    )
    axes[0].set_ylim(
        state_limits
    )
    axes[0].set_ylabel(
        "State residual"
    )
    axes[0].set_title(
        "State residuals"
    )
    axes[0].legend()
    axes[0].grid(
        alpha=0.3
    )

    line_q, = axes[1].plot(
        [],
        [],
        color="firebrick",
    )
    axes[1].set_yscale(
        "log"
    )
    axes[1].set_ylim(
        discharge_limits
    )
    axes[1].set_ylabel(
        r"$|Q_{\mathrm{in}}-Q_{\mathrm{out}}|$ [m$^3$/s]"
    )
    axes[1].set_title(
        "Discharge imbalance"
    )
    axes[1].grid(
        alpha=0.3
    )

    line_mass, = axes[2].plot(
        [],
        [],
        color="purple",
    )
    axes[2].axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
    )
    axes[2].set_ylim(
        mass_limits
    )
    axes[2].set_ylabel(
        "Mass residual [m$^3$]"
    )
    axes[2].set_xlabel(
        "Simulation time [s]"
    )
    axes[2].set_title(
        "Corrected cumulative mass-balance residual"
    )
    axes[2].grid(
        alpha=0.3
    )

    for axis in axes:
        axis.set_xlim(
            x_limits
        )

    title = figure.suptitle(
        "Residual histories"
    )

    def update(
        frame_index: int,
    ) -> tuple:
        current_time = residual_times[
            frame_index
        ]
        residual_end = (
            frame_index + 1
        )
        diagnostic_end = int(
            np.searchsorted(
                diagnostic_times,
                current_time,
                side="right",
            )
        )

        line_h.set_data(
            residual_times[:residual_end],
            plotted_h[:residual_end],
        )
        line_hu.set_data(
            residual_times[:residual_end],
            plotted_hu[:residual_end],
        )
        line_hv.set_data(
            residual_times[:residual_end],
            plotted_hv[:residual_end],
        )
        line_q.set_data(
            residual_times[:residual_end],
            plotted_q[:residual_end],
        )
        line_mass.set_data(
            diagnostic_times[:diagnostic_end],
            mass_residuals[:diagnostic_end],
        )
        title.set_text(
            "Residual histories, "
            f"t = {current_time:.3f} s"
        )

        return (
            line_h,
            line_hu,
            line_hv,
            line_q,
            line_mass,
            title,
        )

    animation = FuncAnimation(
        figure,
        update,
        frames=residual_times.size,
        interval=frame_interval_ms,
        repeat=repeat,
        blit=False,
    )
    figure.tight_layout(
        rect=(0.0, 0.0, 1.0, 0.96)
    )

    if show:
        plt.show()

    return figure, animation