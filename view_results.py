"""Command-line viewer for saved Part 4 wet/dry results."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.animation import (
    FFMpegWriter,
    PillowWriter,
    writers,
)
import numpy as np

from plotting import (
    animate_residuals,
    animate_solution,
    plot_fields,
    plot_roughness_3d,
    plot_summary,
    plot_surface_3d,
)


RESULT_FORMAT_VERSION = "part4_wet_dry_result_v1"
GEOMETRY_FORMAT_VERSION = "symmetric_trapezoid_v1"
ROUGHNESS_FORMAT_VERSION = "ordered_rectangular_regions_v1"
WETTING_DRYING_FORMAT_VERSION = (
    "conservative_draining_limiter_v1"
)
FRICTION_FORMAT_VERSION = (
    "strang_analytic_manning_v1"
)


DIAGNOSTIC_HISTORY_NAMES = (
    "diagnostic_times",
    "time_steps",
    "minimum_depths",
    "minimum_positive_depths",
    "maximum_depths",
    "maximum_speeds",
    "mean_depths",
    "mean_downstream_velocities",
    "inflow_discharges",
    "nominal_inflow_discharges",
    "outflow_discharges",
    "wetted_inflow_widths",
    "total_volumes",
    "mass_residuals",
    "normalization_volume_corrections",
    "wet_cell_counts",
    "dry_cell_counts",
    "wet_fractions",
)

RESIDUAL_HISTORY_NAMES = (
    "residual_times",
    "residual_h",
    "residual_hu",
    "residual_hv",
    "discharge_imbalance",
)


@dataclass
class StoredResult:
    """Validated data loaded from one Part 4 result archive."""

    source_path: Path
    case_name: str
    source_configuration_filename: str

    x_centers: np.ndarray
    y_centers: np.ndarray
    bed: np.ndarray
    roughness: np.ndarray
    roughness_region_ids: np.ndarray
    final_state: np.ndarray

    final_time: float
    completed_steps: int
    wall_clock_runtime: float
    maximum_state_changes: np.ndarray
    cumulative_boundary_volume: float
    cumulative_normalization_volume: float

    diagnostic_histories: dict[str, np.ndarray]
    residual_histories: dict[str, np.ndarray]

    history_enabled: bool
    history_interval: float
    snapshot_times: np.ndarray
    snapshot_states: np.ndarray

    channel_length: float
    channel_width: float
    nx: int
    ny: int
    dx: float
    dy: float

    bottom_width: float
    bank_height: float
    bank_run: float
    side_slope: float

    flow_mode: str
    gravity: float
    discharge_per_width: float
    base_manning_n: float

    dry_depth: float
    velocity_depth: float
    negative_depth_tolerance: float

    cfl: float
    simulation_end_time: float
    maximum_steps: int
    print_every: int


def script_directory() -> Path:
    """Return the directory containing this viewer."""
    return Path(
        __file__
    ).resolve().parent


def resolve_result_path(
    path: str | Path,
) -> Path:
    """Resolve a relative result path from part4_scripts."""
    resolved = Path(
        path
    ).expanduser()

    if not resolved.is_absolute():
        resolved = (
            script_directory()
            / resolved
        )

    return resolved.resolve()


def parse_arguments(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    """Parse result-viewer controls."""
    parser = argparse.ArgumentParser(
        description=(
            "View a saved Part 4 wetting-and-drying result "
            "without rerunning the solver."
        )
    )

    parser.add_argument(
        "result_file",
        type=Path,
        help="Saved Part 4 NumPy NPZ result file.",
    )

    display_group = (
        parser.add_mutually_exclusive_group()
    )
    display_group.add_argument(
        "--plot",
        choices=(
            "summary",
            "fields",
            "surface-3d",
            "roughness-3d",
        ),
        help=(
            "Static plot to display. If no display option is "
            "given, the summary plot is used."
        ),
    )
    display_group.add_argument(
        "--animate",
        choices=(
            "depth",
            "speed",
            "residuals",
        ),
        help=(
            "Animation to display or save from stored numerical "
            "history."
        ),
    )

    parser.add_argument(
        "--no-wireframe",
        action="store_true",
        help=(
            "Hide finite-volume cell edges on 3D block plots."
        ),
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=100,
        metavar="MILLISECONDS",
        help=(
            "Animation delay between frames. Default: 100 ms."
        ),
    )
    parser.add_argument(
        "--no-repeat",
        action="store_true",
        help="Play a displayed animation only once.",
    )
    parser.add_argument(
        "--save-animation",
        type=Path,
        metavar="PATH",
        help=(
            "Save the selected animation instead of opening it. "
            "Supported extensions: .gif and .mp4."
        ),
    )
    parser.add_argument(
        "--animation-dpi",
        type=int,
        default=120,
        metavar="DPI",
        help=(
            "Resolution used when saving an animation. "
            "Default: 120."
        ),
    )

    return parser.parse_args(
        arguments
    )


def required_archive_keys() -> set[str]:
    """Return all required Part 4 result keys."""
    return {
        "format_version",
        "case_name",
        "source_configuration_filename",
        "x_centers",
        "y_centers",
        "bed",
        "roughness",
        "roughness_region_ids",
        "final_state",
        "final_time",
        "completed_steps",
        "wall_clock_runtime",
        "maximum_state_changes",
        "cumulative_boundary_volume",
        "cumulative_normalization_volume",
        "history_enabled",
        "history_interval",
        "snapshot_times",
        "snapshot_states",
        "channel_length",
        "channel_width",
        "nx",
        "ny",
        "dx",
        "dy",
        "bed_slope",
        "bed_elevation_at_x0",
        "geometry_format_version",
        "geometry_type",
        "bottom_width",
        "bank_height",
        "bank_run",
        "side_slope",
        "centerline_bed",
        "cross_section_bed",
        "flow_mode",
        "gravity",
        "discharge_per_width",
        "initial_water_surface_elevation",
        "initial_centerline_depth",
        "downstream_centerline_depth",
        "roughness_format_version",
        "base_manning_n",
        "roughness_region_count",
        "roughness_region_names",
        "roughness_region_manning_n",
        "roughness_region_x_limits",
        "roughness_region_y_limits",
        "wetting_drying_format_version",
        "friction_format_version",
        "dry_depth",
        "velocity_depth",
        "negative_depth_tolerance",
        "cfl",
        "simulation_end_time",
        "maximum_steps",
        "print_every",
        *DIAGNOSTIC_HISTORY_NAMES,
        *RESIDUAL_HISTORY_NAMES,
    }


def scalar_string(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> str:
    """Read a scalar string."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Result entry {key!r} must be scalar."
        )

    return str(
        value.item()
    )


def scalar_float(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> float:
    """Read a finite scalar float."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Result entry {key!r} must be scalar."
        )

    converted = float(
        value.item()
    )

    if not np.isfinite(converted):
        raise ValueError(
            f"Result entry {key!r} must be finite."
        )

    return converted


def scalar_int(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> int:
    """Read a scalar integer."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Result entry {key!r} must be scalar."
        )

    return int(
        value.item()
    )


def scalar_bool(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> bool:
    """Read a scalar Boolean."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Result entry {key!r} must be scalar."
        )

    return bool(
        value.item()
    )


def finite_array(
    archive: np.lib.npyio.NpzFile,
    key: str,
    dtype=float,
) -> np.ndarray:
    """Read a finite numeric array."""
    array = np.asarray(
        archive[key],
        dtype=dtype,
    )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            f"Result entry {key!r} contains nonfinite values."
        )

    return array


def require_keys(
    archive: np.lib.npyio.NpzFile,
) -> None:
    """Reject incomplete archives with a clear message."""
    missing = sorted(
        required_archive_keys()
        - set(
            archive.files
        )
    )

    if missing:
        raise ValueError(
            "The result file is missing required Part 4 data: "
            + ", ".join(missing)
        )


def validate_coordinates(
    coordinates: np.ndarray,
    expected_size: int,
    name: str,
) -> None:
    """Validate one cell-center coordinate array."""
    if coordinates.shape != (
        expected_size,
    ):
        raise ValueError(
            f"{name} must have shape ({expected_size},)."
        )

    if (
        coordinates.size > 1
        and np.any(
            np.diff(
                coordinates
            ) <= 0.0
        )
    ):
        raise ValueError(
            f"{name} must be strictly increasing."
        )


def validate_result(
    result: StoredResult,
) -> None:
    """Validate array alignment and wet/dry state invariants."""
    validate_coordinates(
        result.x_centers,
        result.nx,
        "x_centers",
    )
    validate_coordinates(
        result.y_centers,
        result.ny,
        "y_centers",
    )

    field_shape = (
        result.ny,
        result.nx,
    )
    state_shape = (
        3,
        result.ny,
        result.nx,
    )

    for name, array in (
        ("bed", result.bed),
        ("roughness", result.roughness),
        (
            "roughness_region_ids",
            result.roughness_region_ids,
        ),
    ):
        if array.shape != field_shape:
            raise ValueError(
                f"{name} must have shape {field_shape}."
            )

    if result.final_state.shape != state_shape:
        raise ValueError(
            f"final_state must have shape {state_shape}."
        )

    h = result.final_state[0]
    if np.min(h) < -result.negative_depth_tolerance:
        raise ValueError(
            "The result contains depth below the permitted "
            "negative tolerance."
        )

    dry = h <= result.dry_depth
    if np.any(
        h[dry] != 0.0
    ):
        raise ValueError(
            "The result contains a dry cell whose depth is not "
            "exactly zero."
        )
    if np.any(
        result.final_state[1, dry] != 0.0
    ) or np.any(
        result.final_state[2, dry] != 0.0
    ):
        raise ValueError(
            "The result contains nonzero momentum in a dry cell."
        )

    diagnostic_length = result.diagnostic_histories[
        "diagnostic_times"
    ].size
    for name in DIAGNOSTIC_HISTORY_NAMES:
        if (
            result.diagnostic_histories[name].shape
            != (diagnostic_length,)
        ):
            raise ValueError(
                f"Diagnostic history {name!r} is not aligned."
            )

    residual_length = result.residual_histories[
        "residual_times"
    ].size
    for name in RESIDUAL_HISTORY_NAMES:
        if (
            result.residual_histories[name].shape
            != (residual_length,)
        ):
            raise ValueError(
                f"Residual history {name!r} is not aligned."
            )

    if result.snapshot_times.ndim != 1:
        raise ValueError(
            "snapshot_times must be one-dimensional."
        )

    expected_snapshot_shape = (
        result.snapshot_times.size,
        *state_shape,
    )
    if (
        result.snapshot_states.shape
        != expected_snapshot_shape
    ):
        raise ValueError(
            "snapshot_states has an invalid shape."
        )

    if (
        result.snapshot_times.size > 1
        and np.any(
            np.diff(
                result.snapshot_times
            ) <= 0.0
        )
    ):
        raise ValueError(
            "snapshot_times must be strictly increasing."
        )

    if result.history_enabled:
        if result.snapshot_times.size == 0:
            raise ValueError(
                "history_enabled is true but no snapshots exist."
            )

    if result.dry_depth <= 0.0:
        raise ValueError(
            "dry_depth must be positive."
        )
    if (
        result.velocity_depth
        < result.dry_depth
    ):
        raise ValueError(
            "velocity_depth must not be smaller than dry_depth."
        )
    if not (
        0.0
        < result.negative_depth_tolerance
        < result.dry_depth
    ):
        raise ValueError(
            "negative_depth_tolerance must lie between zero "
            "and dry_depth."
        )


def load_result(
    path: str | Path,
) -> StoredResult:
    """Load and validate one Part 4 result file."""
    resolved = resolve_result_path(
        path
    )

    if not resolved.is_file():
        raise FileNotFoundError(
            f"Result file not found: {resolved}"
        )

    with np.load(
        resolved,
        allow_pickle=False,
    ) as archive:
        if "format_version" not in archive.files:
            raise ValueError(
                "The file has no format_version entry and is not "
                "a supported Part 4 result."
            )

        version = scalar_string(
            archive,
            "format_version",
        )

        if version != RESULT_FORMAT_VERSION:
            raise ValueError(
                "Unsupported result format "
                f"{version!r}. This viewer requires "
                f"{RESULT_FORMAT_VERSION!r}. Part 3 results must "
                "be opened with the Part 3 viewer."
            )

        require_keys(
            archive
        )

        if scalar_string(
            archive,
            "geometry_format_version",
        ) != GEOMETRY_FORMAT_VERSION:
            raise ValueError(
                "Unsupported geometry format."
            )

        if scalar_string(
            archive,
            "roughness_format_version",
        ) != ROUGHNESS_FORMAT_VERSION:
            raise ValueError(
                "Unsupported roughness format."
            )

        if scalar_string(
            archive,
            "wetting_drying_format_version",
        ) != WETTING_DRYING_FORMAT_VERSION:
            raise ValueError(
                "Unsupported wetting-and-drying method format."
            )

        if scalar_string(
            archive,
            "friction_format_version",
        ) != FRICTION_FORMAT_VERSION:
            raise ValueError(
                "Unsupported friction-integration format."
            )

        diagnostic_histories = {
            name: finite_array(
                archive,
                name,
            )
            for name in DIAGNOSTIC_HISTORY_NAMES
        }
        residual_histories = {
            name: finite_array(
                archive,
                name,
            )
            for name in RESIDUAL_HISTORY_NAMES
        }

        result = StoredResult(
            source_path=resolved,
            case_name=scalar_string(
                archive,
                "case_name",
            ),
            source_configuration_filename=scalar_string(
                archive,
                "source_configuration_filename",
            ),
            x_centers=finite_array(
                archive,
                "x_centers",
            ),
            y_centers=finite_array(
                archive,
                "y_centers",
            ),
            bed=finite_array(
                archive,
                "bed",
            ),
            roughness=finite_array(
                archive,
                "roughness",
            ),
            roughness_region_ids=finite_array(
                archive,
                "roughness_region_ids",
                dtype=np.int64,
            ),
            final_state=finite_array(
                archive,
                "final_state",
            ),
            final_time=scalar_float(
                archive,
                "final_time",
            ),
            completed_steps=scalar_int(
                archive,
                "completed_steps",
            ),
            wall_clock_runtime=scalar_float(
                archive,
                "wall_clock_runtime",
            ),
            maximum_state_changes=finite_array(
                archive,
                "maximum_state_changes",
            ),
            cumulative_boundary_volume=scalar_float(
                archive,
                "cumulative_boundary_volume",
            ),
            cumulative_normalization_volume=scalar_float(
                archive,
                "cumulative_normalization_volume",
            ),
            diagnostic_histories=diagnostic_histories,
            residual_histories=residual_histories,
            history_enabled=scalar_bool(
                archive,
                "history_enabled",
            ),
            history_interval=scalar_float(
                archive,
                "history_interval",
            ),
            snapshot_times=finite_array(
                archive,
                "snapshot_times",
            ),
            snapshot_states=finite_array(
                archive,
                "snapshot_states",
            ),
            channel_length=scalar_float(
                archive,
                "channel_length",
            ),
            channel_width=scalar_float(
                archive,
                "channel_width",
            ),
            nx=scalar_int(
                archive,
                "nx",
            ),
            ny=scalar_int(
                archive,
                "ny",
            ),
            dx=scalar_float(
                archive,
                "dx",
            ),
            dy=scalar_float(
                archive,
                "dy",
            ),
            bottom_width=scalar_float(
                archive,
                "bottom_width",
            ),
            bank_height=scalar_float(
                archive,
                "bank_height",
            ),
            bank_run=scalar_float(
                archive,
                "bank_run",
            ),
            side_slope=scalar_float(
                archive,
                "side_slope",
            ),
            flow_mode=scalar_string(
                archive,
                "flow_mode",
            ),
            gravity=scalar_float(
                archive,
                "gravity",
            ),
            discharge_per_width=scalar_float(
                archive,
                "discharge_per_width",
            ),
            base_manning_n=scalar_float(
                archive,
                "base_manning_n",
            ),
            dry_depth=scalar_float(
                archive,
                "dry_depth",
            ),
            velocity_depth=scalar_float(
                archive,
                "velocity_depth",
            ),
            negative_depth_tolerance=scalar_float(
                archive,
                "negative_depth_tolerance",
            ),
            cfl=scalar_float(
                archive,
                "cfl",
            ),
            simulation_end_time=scalar_float(
                archive,
                "simulation_end_time",
            ),
            maximum_steps=scalar_int(
                archive,
                "maximum_steps",
            ),
            print_every=scalar_int(
                archive,
                "print_every",
            ),
        )

    validate_result(
        result
    )
    return result


def print_result_information(
    result: StoredResult,
) -> None:
    """Print concise saved-result information."""
    h = result.final_state[0]
    wet = h > result.dry_depth
    wet_count = int(
        np.count_nonzero(wet)
    )
    dry_count = int(
        h.size - wet_count
    )

    if wet_count:
        minimum_positive_depth = float(
            np.min(
                h[wet]
            )
        )
    else:
        minimum_positive_depth = 0.0

    latest_mass_residual = float(
        result.diagnostic_histories[
            "mass_residuals"
        ][-1]
    )
    latest_wet_fraction = float(
        result.diagnostic_histories[
            "wet_fractions"
        ][-1]
    )

    print(
        f"Loaded Part 4 result: {result.source_path}"
    )
    print(
        f"Case: {result.case_name}"
    )
    print(
        f"Configuration: "
        f"{result.source_configuration_filename}"
    )
    print(
        f"Final time: {result.final_time:.10f} s"
    )
    print(
        f"Completed steps: {result.completed_steps}"
    )
    print(
        f"Grid: {result.nx} x {result.ny}"
    )
    print(
        f"Wet cells: {wet_count}"
    )
    print(
        f"Dry cells: {dry_count}"
    )
    print(
        f"Wet fraction: {latest_wet_fraction:.10f}"
    )
    print(
        "Minimum positive wet depth: "
        f"{minimum_positive_depth:.10e} m"
    )
    print(
        "Cumulative dry-state volume correction: "
        f"{result.cumulative_normalization_volume:+.10e} m^3"
    )
    print(
        "Corrected cumulative mass residual: "
        f"{latest_mass_residual:+.10e} m^3"
    )


def show_static_plot(
    result: StoredResult,
    plot_choice: str,
    show_wireframe: bool,
) -> None:
    """Display one selected static plot."""
    if plot_choice == "summary":
        plot_summary(
            x_centers=result.x_centers,
            y_centers=result.y_centers,
            bed=result.bed,
            final_state=result.final_state,
            diagnostic_times=(
                result.diagnostic_histories[
                    "diagnostic_times"
                ]
            ),
            mass_residuals=(
                result.diagnostic_histories[
                    "mass_residuals"
                ]
            ),
            dry_depth=result.dry_depth,
            velocity_depth=(
                result.velocity_depth
            ),
            show=True,
        )
        return

    if plot_choice == "fields":
        plot_fields(
            x_centers=result.x_centers,
            y_centers=result.y_centers,
            roughness=result.roughness,
            final_state=result.final_state,
            dry_depth=result.dry_depth,
            velocity_depth=(
                result.velocity_depth
            ),
            roughness_region_ids=(
                result.roughness_region_ids
            ),
            show=True,
        )
        return

    if plot_choice == "surface-3d":
        plot_surface_3d(
            x_centers=result.x_centers,
            y_centers=result.y_centers,
            bed=result.bed,
            final_state=result.final_state,
            dry_depth=result.dry_depth,
            velocity_depth=(
                result.velocity_depth
            ),
            show_wireframe=show_wireframe,
            show=True,
        )
        return

    if plot_choice == "roughness-3d":
        plot_roughness_3d(
            x_centers=result.x_centers,
            y_centers=result.y_centers,
            bed=result.bed,
            roughness=result.roughness,
            show_wireframe=show_wireframe,
            show=True,
        )
        return

    raise ValueError(
        f"Unsupported plot choice: {plot_choice!r}."
    )


def resolve_animation_path(
    path: str | Path,
) -> Path:
    """Resolve a relative animation path from part4_scripts."""
    resolved = Path(
        path
    ).expanduser()

    if not resolved.is_absolute():
        resolved = (
            script_directory()
            / resolved
        )

    return resolved.resolve()


def save_animation_file(
    animation,
    output_path: Path,
    frame_interval_ms: int,
    dpi: int,
) -> Path:
    """Save one animation as GIF or MP4."""
    resolved = resolve_animation_path(
        output_path
    )
    suffix = resolved.suffix.lower()

    if suffix not in {
        ".gif",
        ".mp4",
    }:
        raise ValueError(
            "--save-animation must use a .gif or .mp4 extension."
        )

    if resolved.exists():
        raise FileExistsError(
            f"Animation output already exists: {resolved}. "
            "Choose another filename or remove the existing file."
        )

    resolved.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frames_per_second = max(
        1.0,
        1000.0 / float(frame_interval_ms),
    )

    if suffix == ".gif":
        if not writers.is_available(
            "pillow"
        ):
            raise RuntimeError(
                "GIF saving requires Matplotlib's Pillow writer, "
                "but it is not available in this environment."
            )

        writer = PillowWriter(
            fps=frames_per_second,
        )
    else:
        if not writers.is_available(
            "ffmpeg"
        ):
            raise RuntimeError(
                "MP4 saving requires FFmpeg, but Matplotlib "
                "cannot find an available FFmpeg installation. "
                "Save as .gif instead or configure FFmpeg."
            )

        writer = FFMpegWriter(
            fps=frames_per_second,
            bitrate=2400,
        )

    print(
        "Saving animation to: "
        f"{resolved}"
    )
    print(
        "This may take several minutes for a refined-grid result."
    )

    animation.save(
        str(resolved),
        writer=writer,
        dpi=dpi,
    )

    print(
        "Animation saved successfully."
    )

    return resolved


def show_animation(
    result: StoredResult,
    animation_choice: str,
    frame_interval_ms: int,
    repeat: bool,
    save_path: Path | None = None,
    animation_dpi: int = 120,
) -> None:
    """Display or save one selected animation."""
    if animation_choice in {
        "depth",
        "speed",
    }:
        if (
            not result.history_enabled
            or result.snapshot_times.size == 0
        ):
            raise ValueError(
                f"The result does not contain solution history "
                f"for the {animation_choice!r} animation. Rerun "
                "the simulation with save_history = true or with "
                "--save-history."
            )

        figure, animation = animate_solution(
            x_centers=result.x_centers,
            y_centers=result.y_centers,
            snapshot_times=(
                result.snapshot_times
            ),
            snapshot_states=(
                result.snapshot_states
            ),
            dry_depth=result.dry_depth,
            velocity_depth=(
                result.velocity_depth
            ),
            field=animation_choice,
            frame_interval_ms=(
                frame_interval_ms
            ),
            repeat=repeat,
            show=False,
        )

        if save_path is not None:
            save_animation_file(
                animation=animation,
                output_path=save_path,
                frame_interval_ms=(
                    frame_interval_ms
                ),
                dpi=animation_dpi,
            )
            plt.close(
                figure
            )
        else:
            plt.show()

        return

    if animation_choice == "residuals":
        residuals = (
            result.residual_histories
        )

        if (
            residuals[
                "residual_times"
            ].size == 0
        ):
            raise ValueError(
                "The result does not contain residual-history "
                "data. Rerun the simulation with the updated "
                "Part 4 solver."
            )

        figure, animation = animate_residuals(
            residual_times=(
                residuals[
                    "residual_times"
                ]
            ),
            residual_h=(
                residuals[
                    "residual_h"
                ]
            ),
            residual_hu=(
                residuals[
                    "residual_hu"
                ]
            ),
            residual_hv=(
                residuals[
                    "residual_hv"
                ]
            ),
            discharge_imbalance=(
                residuals[
                    "discharge_imbalance"
                ]
            ),
            diagnostic_times=(
                result.diagnostic_histories[
                    "diagnostic_times"
                ]
            ),
            mass_residuals=(
                result.diagnostic_histories[
                    "mass_residuals"
                ]
            ),
            frame_interval_ms=(
                frame_interval_ms
            ),
            repeat=repeat,
            show=False,
        )

        if save_path is not None:
            save_animation_file(
                animation=animation,
                output_path=save_path,
                frame_interval_ms=(
                    frame_interval_ms
                ),
                dpi=animation_dpi,
            )
            plt.close(
                figure
            )
        else:
            plt.show()

        return

    raise ValueError(
        "No supported animation was selected."
    )


def main(
    arguments: list[str] | None = None,
) -> int:
    """Run the command-line result viewer."""
    parsed = parse_arguments(
        arguments
    )

    try:
        if parsed.frame_interval <= 0:
            raise ValueError(
                "--frame-interval must be a positive integer."
            )

        if parsed.animation_dpi <= 0:
            raise ValueError(
                "--animation-dpi must be a positive integer."
            )

        if (
            parsed.save_animation is not None
            and parsed.animate is None
        ):
            raise ValueError(
                "--save-animation requires --animate."
            )

        result = load_result(
            parsed.result_file
        )
        print_result_information(
            result
        )

        if parsed.animate is not None:
            show_animation(
                result=result,
                animation_choice=(
                    parsed.animate
                ),
                frame_interval_ms=(
                    parsed.frame_interval
                ),
                repeat=(
                    not parsed.no_repeat
                ),
                save_path=(
                    parsed.save_animation
                ),
                animation_dpi=(
                    parsed.animation_dpi
                ),
            )
        else:
            plot_choice = (
                parsed.plot
                if parsed.plot is not None
                else "summary"
            )
            show_static_plot(
                result=result,
                plot_choice=plot_choice,
                show_wireframe=(
                    not parsed.no_wireframe
                ),
            )

        return 0

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        FloatingPointError,
        OSError,
    ) as error:
        print(
            f"Result-viewer error: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )