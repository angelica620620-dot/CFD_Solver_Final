"""Command-line entry point for the Part 4 wet/dry solver."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from configuration import (
    ConfigurationError,
    SimulationConfig,
    load_configuration,
    validate_configuration,
)
from plotting import plot_summary
from solver import (
    CheckpointState,
    DomainData,
    SimulationInterrupted,
    SimulationResult,
    build_domain,
    run_simulation,
)


CHECKPOINT_FORMAT_VERSION = "part4_wet_dry_checkpoint_v1"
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

CHECKPOINT_HISTORY_NAMES = (
    *DIAGNOSTIC_HISTORY_NAMES,
    *RESIDUAL_HISTORY_NAMES,
)


def script_directory() -> Path:
    """Return the directory containing this script."""
    return Path(__file__).resolve().parent


def default_configuration_path() -> Path:
    """Return the default Part 4 TOML path."""
    return (
        script_directory()
        / "configs"
        / "dramatic_patch_wet_dry.toml"
    )


def parse_arguments(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    """Parse command-line controls."""
    parser = argparse.ArgumentParser(
        description=(
            "Run or restart the Part 4 conservative "
            "wetting-and-drying shallow-water solver."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=default_configuration_path(),
        metavar="PATH",
        help=(
            "TOML configuration file. Default: "
            "configs/dramatic_patch_wet_dry.toml."
        ),
    )
    parser.add_argument(
        "--restart",
        type=Path,
        metavar="CHECKPOINT",
        help="Restart from a compatible Part 4 checkpoint.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Suppress the post-simulation health-check figure.",
    )
    parser.add_argument(
        "--save-history",
        action="store_true",
        help=(
            "Enable full-field history regardless of the TOML value."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not save the completed final-result file. "
            "Checkpoint controls are unaffected."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="Override only the completed final-result path.",
    )

    return parser.parse_args(arguments)


def resolve_from_script_directory(
    path: str | Path,
) -> Path:
    """Resolve a relative path from part4_scripts."""
    resolved = Path(path).expanduser()

    if not resolved.is_absolute():
        resolved = script_directory() / resolved

    return resolved.resolve()


def apply_command_line_overrides(
    configuration: SimulationConfig,
    arguments: argparse.Namespace,
) -> SimulationConfig:
    """Apply explicit command-line output overrides."""
    output = configuration.output

    if arguments.no_summary:
        output = replace(
            output,
            show_summary=False,
        )

    if arguments.save_history:
        output = replace(
            output,
            save_history=True,
        )

    if arguments.no_save:
        output = replace(
            output,
            save_results=False,
        )

    updated = replace(
        configuration,
        output=output,
    )
    validate_configuration(updated)
    return updated


def case_paths(
    configuration: SimulationConfig,
    output_override: Path | None,
) -> dict[str, Path]:
    """Return output paths for one case."""
    base_directory = resolve_from_script_directory(
        configuration.output.directory
    )
    case_directory = (
        base_directory
        / configuration.simulation.name
    )
    checkpoint_directory = (
        case_directory
        / "checkpoints"
    )
    animation_directory = (
        case_directory
        / "animations"
    )

    if output_override is None:
        final_result = (
            case_directory
            / "final_result.npz"
        )
    else:
        final_result = resolve_from_script_directory(
            output_override
        )

    return {
        "base_directory": base_directory,
        "case_directory": case_directory,
        "checkpoint_directory": checkpoint_directory,
        "animation_directory": animation_directory,
        "final_result": final_result,
    }


def roughness_metadata(
    configuration: SimulationConfig,
) -> dict[str, np.ndarray]:
    """Return non-object arrays describing roughness regions."""
    regions = configuration.roughness.regions

    if regions:
        names = np.asarray(
            [region.name for region in regions],
            dtype=str,
        )
        values = np.asarray(
            [region.manning_n for region in regions],
            dtype=float,
        )
        x_limits = np.asarray(
            [region.x_limits for region in regions],
            dtype=float,
        )
        y_limits = np.asarray(
            [region.y_limits for region in regions],
            dtype=float,
        )
    else:
        names = np.empty(
            (0,),
            dtype=str,
        )
        values = np.empty(
            (0,),
            dtype=float,
        )
        x_limits = np.empty(
            (0, 2),
            dtype=float,
        )
        y_limits = np.empty(
            (0, 2),
            dtype=float,
        )

    return {
        "roughness_region_count": np.asarray(
            len(regions),
            dtype=np.int64,
        ),
        "roughness_region_names": names,
        "roughness_region_manning_n": values,
        "roughness_region_x_limits": x_limits,
        "roughness_region_y_limits": y_limits,
    }


def optional_float_array(
    value: float | None,
) -> np.ndarray:
    """Represent an optional scalar without object arrays."""
    return np.asarray(
        np.nan if value is None else value,
        dtype=float,
    )


def common_metadata(
    configuration: SimulationConfig,
    domain: DomainData,
) -> dict[str, np.ndarray]:
    """Return geometry, flow, wet/dry, and numerical metadata."""
    domain_config = configuration.domain
    geometry = configuration.geometry
    flow = configuration.flow
    roughness = configuration.roughness
    wetting = configuration.wetting_drying
    numerics = configuration.numerics

    metadata: dict[str, np.ndarray] = {
        "case_name": np.asarray(
            configuration.simulation.name,
            dtype=str,
        ),
        "x_centers": np.asarray(
            domain.x_centers,
            dtype=float,
        ),
        "y_centers": np.asarray(
            domain.y_centers,
            dtype=float,
        ),
        "bed": np.asarray(
            domain.bed,
            dtype=float,
        ),
        "roughness": np.asarray(
            domain.roughness,
            dtype=float,
        ),
        "roughness_region_ids": np.asarray(
            domain.roughness_region_ids,
            dtype=np.int64,
        ),
        "channel_length": np.asarray(
            domain_config.length,
            dtype=float,
        ),
        "channel_width": np.asarray(
            domain_config.width,
            dtype=float,
        ),
        "nx": np.asarray(
            domain_config.nx,
            dtype=np.int64,
        ),
        "ny": np.asarray(
            domain_config.ny,
            dtype=np.int64,
        ),
        "dx": np.asarray(
            domain.dx,
            dtype=float,
        ),
        "dy": np.asarray(
            domain.dy,
            dtype=float,
        ),
        "bed_slope": np.asarray(
            domain_config.bed_slope,
            dtype=float,
        ),
        "bed_elevation_at_x0": np.asarray(
            domain_config.bed_elevation_at_x0,
            dtype=float,
        ),
        "geometry_format_version": np.asarray(
            GEOMETRY_FORMAT_VERSION,
            dtype=str,
        ),
        "geometry_type": np.asarray(
            "symmetric_trapezoid",
            dtype=str,
        ),
        "bottom_width": np.asarray(
            geometry.bottom_width,
            dtype=float,
        ),
        "bank_height": np.asarray(
            geometry.bank_height,
            dtype=float,
        ),
        "bank_run": np.asarray(
            domain.bank_run,
            dtype=float,
        ),
        "side_slope": np.asarray(
            domain.side_slope,
            dtype=float,
        ),
        "centerline_bed": np.asarray(
            domain.centerline_bed,
            dtype=float,
        ),
        "cross_section_bed": np.asarray(
            domain.cross_section_bed,
            dtype=float,
        ),
        "flow_mode": np.asarray(
            flow.mode,
            dtype=str,
        ),
        "gravity": np.asarray(
            flow.gravity,
            dtype=float,
        ),
        "discharge_per_width": np.asarray(
            flow.discharge_per_width,
            dtype=float,
        ),
        "initial_water_surface_elevation": (
            optional_float_array(
                flow.initial_water_surface_elevation
            )
        ),
        "initial_centerline_depth": (
            optional_float_array(
                flow.initial_centerline_depth
            )
        ),
        "downstream_centerline_depth": (
            optional_float_array(
                flow.downstream_centerline_depth
            )
        ),
        "roughness_format_version": np.asarray(
            ROUGHNESS_FORMAT_VERSION,
            dtype=str,
        ),
        "base_manning_n": np.asarray(
            roughness.base_manning_n,
            dtype=float,
        ),
        "wetting_drying_format_version": np.asarray(
            WETTING_DRYING_FORMAT_VERSION,
            dtype=str,
        ),
        "friction_format_version": np.asarray(
            FRICTION_FORMAT_VERSION,
            dtype=str,
        ),
        "dry_depth": np.asarray(
            wetting.dry_depth,
            dtype=float,
        ),
        "velocity_depth": np.asarray(
            wetting.velocity_depth,
            dtype=float,
        ),
        "negative_depth_tolerance": np.asarray(
            wetting.negative_depth_tolerance,
            dtype=float,
        ),
        "cfl": np.asarray(
            numerics.cfl,
            dtype=float,
        ),
        "simulation_end_time": np.asarray(
            numerics.simulation_end_time,
            dtype=float,
        ),
        "maximum_steps": np.asarray(
            numerics.maximum_steps,
            dtype=np.int64,
        ),
        "print_every": np.asarray(
            numerics.print_every,
            dtype=np.int64,
        ),
    }

    metadata.update(
        roughness_metadata(configuration)
    )
    return metadata


def result_payload(
    configuration: SimulationConfig,
    domain: DomainData,
    result: SimulationResult,
    source_configuration: Path,
) -> dict[str, np.ndarray]:
    """Return the complete Part 4 final-result payload."""
    payload = common_metadata(
        configuration,
        domain,
    )
    payload.update(
        {
            "format_version": np.asarray(
                RESULT_FORMAT_VERSION,
                dtype=str,
            ),
            "source_configuration_filename": np.asarray(
                source_configuration.name,
                dtype=str,
            ),
            "final_state": np.asarray(
                result.final_state,
                dtype=float,
            ),
            "final_time": np.asarray(
                result.final_time,
                dtype=float,
            ),
            "completed_steps": np.asarray(
                result.completed_steps,
                dtype=np.int64,
            ),
            "wall_clock_runtime": np.asarray(
                result.wall_clock_runtime,
                dtype=float,
            ),
            "maximum_state_changes": np.asarray(
                result.maximum_state_changes,
                dtype=float,
            ),
            "cumulative_boundary_volume": np.asarray(
                result.cumulative_boundary_volume,
                dtype=float,
            ),
            "cumulative_normalization_volume": np.asarray(
                result.cumulative_normalization_volume,
                dtype=float,
            ),
            "history_enabled": np.asarray(
                configuration.output.save_history,
                dtype=bool,
            ),
            "history_interval": np.asarray(
                configuration.output.history_interval,
                dtype=float,
            ),
            "snapshot_times": np.asarray(
                result.snapshot_times,
                dtype=float,
            ),
            "snapshot_states": np.asarray(
                result.snapshot_states,
                dtype=float,
            ),
        }
    )

    for name in CHECKPOINT_HISTORY_NAMES:
        payload[name] = np.asarray(
            getattr(result, name),
            dtype=float,
        )

    return payload


def checkpoint_payload(
    configuration: SimulationConfig,
    domain: DomainData,
    state: CheckpointState,
    source_configuration: Path,
) -> dict[str, np.ndarray]:
    """Return one restart checkpoint payload."""
    payload = common_metadata(
        configuration,
        domain,
    )
    payload.update(
        {
            "format_version": np.asarray(
                CHECKPOINT_FORMAT_VERSION,
                dtype=str,
            ),
            "source_configuration_filename": np.asarray(
                source_configuration.name,
                dtype=str,
            ),
            "physical_state": np.asarray(
                state.physical_state,
                dtype=float,
            ),
            "simulation_time": np.asarray(
                state.simulation_time,
                dtype=float,
            ),
            "completed_steps": np.asarray(
                state.completed_steps,
                dtype=np.int64,
            ),
            "initial_state": np.asarray(
                state.initial_state,
                dtype=float,
            ),
            "initial_volume": np.asarray(
                state.initial_volume,
                dtype=float,
            ),
            "cumulative_boundary_volume": np.asarray(
                state.cumulative_boundary_volume,
                dtype=float,
            ),
            "cumulative_normalization_volume": np.asarray(
                state.cumulative_normalization_volume,
                dtype=float,
            ),
            "last_dt": np.asarray(
                state.last_dt,
                dtype=float,
            ),
            "last_q_in": np.asarray(
                state.last_q_in,
                dtype=float,
            ),
            "last_nominal_q_in": np.asarray(
                state.last_nominal_q_in,
                dtype=float,
            ),
            "last_q_out": np.asarray(
                state.last_q_out,
                dtype=float,
            ),
            "last_wetted_inflow_width": np.asarray(
                state.last_wetted_inflow_width,
                dtype=float,
            ),
            "snapshot_times": np.asarray(
                state.snapshot_times,
                dtype=float,
            ),
            "snapshot_states": np.asarray(
                state.snapshot_states,
                dtype=float,
            ),
            "history_enabled": np.asarray(
                state.history_enabled,
                dtype=bool,
            ),
            "history_interval": np.asarray(
                state.history_interval,
                dtype=float,
            ),
            "next_history_time": np.asarray(
                state.next_history_time,
                dtype=float,
            ),
            "checkpoint_interval": np.asarray(
                state.checkpoint_interval,
                dtype=float,
            ),
            "next_checkpoint_time": np.asarray(
                state.next_checkpoint_time,
                dtype=float,
            ),
        }
    )

    for name in CHECKPOINT_HISTORY_NAMES:
        payload[name] = np.asarray(
            getattr(state, name),
            dtype=float,
        )

    return payload


def atomic_save_npz(
    path: Path,
    payload: dict[str, np.ndarray],
) -> None:
    """Atomically write one compressed NPZ archive."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_name: str | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=path.stem + "_",
            suffix=".npz",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_name = (
                temporary_file.name
            )
            np.savez_compressed(
                temporary_file,
                **payload,
            )

        os.replace(
            temporary_name,
            path,
        )

    except BaseException:
        if temporary_name is not None:
            temporary_path = Path(
                temporary_name
            )
            if temporary_path.exists():
                temporary_path.unlink()
        raise


def scalar_string(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> str:
    """Read a scalar string from an NPZ archive."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Checkpoint entry {key!r} must be scalar."
        )

    return str(value.item())


def scalar_float(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> float:
    """Read one finite scalar float."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Checkpoint entry {key!r} must be scalar."
        )

    converted = float(value.item())

    if not np.isfinite(converted):
        raise ValueError(
            f"Checkpoint entry {key!r} must be finite."
        )

    return converted


def scalar_float_allow_infinity(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> float:
    """Read a finite scalar or positive infinity."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Checkpoint entry {key!r} must be scalar."
        )

    converted = float(value.item())

    if np.isnan(converted) or np.isneginf(converted):
        raise ValueError(
            f"Checkpoint entry {key!r} must be finite or "
            "positive infinity."
        )

    return converted


def scalar_int(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> int:
    """Read one scalar integer."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Checkpoint entry {key!r} must be scalar."
        )

    return int(value.item())


def scalar_bool(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> bool:
    """Read one scalar Boolean."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Checkpoint entry {key!r} must be scalar."
        )

    return bool(value.item())


def finite_array(
    archive: np.lib.npyio.NpzFile,
    key: str,
) -> np.ndarray:
    """Read a finite numeric array."""
    array = np.asarray(
        archive[key],
        dtype=float,
    )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"Checkpoint entry {key!r} contains nonfinite values."
        )

    return array


def require_archive_keys(
    archive: np.lib.npyio.NpzFile,
    required: set[str],
) -> None:
    """Reject an incomplete archive with a clear message."""
    missing = sorted(
        required - set(archive.files)
    )

    if missing:
        raise ValueError(
            "Checkpoint is missing required entries: "
            + ", ".join(missing)
        )


def compare_string(
    archive: np.lib.npyio.NpzFile,
    key: str,
    expected: str,
) -> None:
    """Require compatible string checkpoint metadata."""
    stored = scalar_string(
        archive,
        key,
    )

    if stored != expected:
        raise ValueError(
            f"Checkpoint {key}={stored!r} does not match "
            f"the required value {expected!r}."
        )


def compare_scalar(
    archive: np.lib.npyio.NpzFile,
    key: str,
    expected: float,
) -> None:
    """Require compatible finite floating-point metadata."""
    stored = scalar_float(
        archive,
        key,
    )

    if not np.isclose(
        stored,
        expected,
        rtol=1.0e-12,
        atol=1.0e-14,
    ):
        raise ValueError(
            f"Checkpoint {key}={stored!r} does not match "
            f"the selected configuration value {expected!r}."
        )


def compare_optional_scalar(
    archive: np.lib.npyio.NpzFile,
    key: str,
    expected: float | None,
) -> None:
    """Require compatible optional checkpoint metadata."""
    value = np.asarray(
        archive[key]
    )

    if value.shape != ():
        raise ValueError(
            f"Checkpoint entry {key!r} must be scalar."
        )

    stored = float(value.item())

    if expected is None:
        if not np.isnan(stored):
            raise ValueError(
                f"Checkpoint {key}={stored!r} does not match "
                "the selected configuration value None."
            )
        return

    if (
        not np.isfinite(stored)
        or not np.isclose(
            stored,
            expected,
            rtol=1.0e-12,
            atol=1.0e-14,
        )
    ):
        raise ValueError(
            f"Checkpoint {key}={stored!r} does not match "
            f"the selected configuration value {expected!r}."
        )


def compare_array(
    archive: np.lib.npyio.NpzFile,
    key: str,
    expected: np.ndarray,
) -> None:
    """Require compatible numeric checkpoint metadata."""
    stored = np.asarray(
        archive[key]
    )
    expected_array = np.asarray(
        expected
    )

    if (
        stored.shape != expected_array.shape
        or not np.allclose(
            stored,
            expected_array,
            rtol=1.0e-12,
            atol=1.0e-14,
        )
    ):
        raise ValueError(
            f"Checkpoint entry {key!r} is incompatible with "
            "the selected configuration."
        )


def load_checkpoint(
    path: Path,
    configuration: SimulationConfig,
    domain: DomainData,
) -> CheckpointState:
    """Load and validate one Part 4 restart checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found: {path}"
        )

    required = {
        "format_version",
        "case_name",
        "source_configuration_filename",
        "geometry_format_version",
        "roughness_format_version",
        "wetting_drying_format_version",
        "friction_format_version",
        "physical_state",
        "simulation_time",
        "completed_steps",
        "initial_state",
        "initial_volume",
        "cumulative_boundary_volume",
        "cumulative_normalization_volume",
        "last_dt",
        "last_q_in",
        "last_nominal_q_in",
        "last_q_out",
        "last_wetted_inflow_width",
        "history_enabled",
        "history_interval",
        "next_history_time",
        "checkpoint_interval",
        "next_checkpoint_time",
        "snapshot_times",
        "snapshot_states",
        "bed",
        "roughness",
        "nx",
        "ny",
        "channel_length",
        "channel_width",
        "bed_slope",
        "bed_elevation_at_x0",
        "bottom_width",
        "bank_height",
        "gravity",
        "flow_mode",
        "discharge_per_width",
        "initial_water_surface_elevation",
        "initial_centerline_depth",
        "downstream_centerline_depth",
        "base_manning_n",
        "dry_depth",
        "velocity_depth",
        "negative_depth_tolerance",
        "cfl",
        "roughness_region_names",
        "roughness_region_manning_n",
        "roughness_region_x_limits",
        "roughness_region_y_limits",
        *CHECKPOINT_HISTORY_NAMES,
    }

    with np.load(
        path,
        allow_pickle=False,
    ) as archive:
        require_archive_keys(
            archive,
            required,
        )

        compare_string(
            archive,
            "format_version",
            CHECKPOINT_FORMAT_VERSION,
        )
        compare_string(
            archive,
            "geometry_format_version",
            GEOMETRY_FORMAT_VERSION,
        )
        compare_string(
            archive,
            "roughness_format_version",
            ROUGHNESS_FORMAT_VERSION,
        )
        compare_string(
            archive,
            "wetting_drying_format_version",
            WETTING_DRYING_FORMAT_VERSION,
        )
        compare_string(
            archive,
            "friction_format_version",
            FRICTION_FORMAT_VERSION,
        )

        stored_case = scalar_string(
            archive,
            "case_name",
        )
        if stored_case != configuration.simulation.name:
            raise ValueError(
                f"Checkpoint case {stored_case!r} does not match "
                f"configuration case "
                f"{configuration.simulation.name!r}."
            )

        if scalar_int(
            archive,
            "nx",
        ) != configuration.domain.nx:
            raise ValueError(
                "Checkpoint nx does not match the configuration."
            )

        if scalar_int(
            archive,
            "ny",
        ) != configuration.domain.ny:
            raise ValueError(
                "Checkpoint ny does not match the configuration."
            )

        scalar_expectations = {
            "channel_length": configuration.domain.length,
            "channel_width": configuration.domain.width,
            "bed_slope": configuration.domain.bed_slope,
            "bed_elevation_at_x0": (
                configuration.domain.bed_elevation_at_x0
            ),
            "bottom_width": (
                configuration.geometry.bottom_width
            ),
            "bank_height": (
                configuration.geometry.bank_height
            ),
            "gravity": configuration.flow.gravity,
            "discharge_per_width": (
                configuration.flow.discharge_per_width
            ),
            "base_manning_n": (
                configuration.roughness.base_manning_n
            ),
            "dry_depth": (
                configuration.wetting_drying.dry_depth
            ),
            "velocity_depth": (
                configuration.wetting_drying.velocity_depth
            ),
            "negative_depth_tolerance": (
                configuration.wetting_drying
                .negative_depth_tolerance
            ),
            "cfl": configuration.numerics.cfl,
        }

        for key, expected in scalar_expectations.items():
            compare_scalar(
                archive,
                key,
                expected,
            )

        compare_string(
            archive,
            "flow_mode",
            configuration.flow.mode,
        )

        compare_optional_scalar(
            archive,
            "initial_water_surface_elevation",
            configuration.flow.initial_water_surface_elevation,
        )
        compare_optional_scalar(
            archive,
            "initial_centerline_depth",
            configuration.flow.initial_centerline_depth,
        )
        compare_optional_scalar(
            archive,
            "downstream_centerline_depth",
            configuration.flow.downstream_centerline_depth,
        )

        expected_roughness = roughness_metadata(
            configuration
        )

        compare_array(
            archive,
            "roughness_region_manning_n",
            expected_roughness[
                "roughness_region_manning_n"
            ],
        )
        compare_array(
            archive,
            "roughness_region_x_limits",
            expected_roughness[
                "roughness_region_x_limits"
            ],
        )
        compare_array(
            archive,
            "roughness_region_y_limits",
            expected_roughness[
                "roughness_region_y_limits"
            ],
        )

        stored_names = np.asarray(
            archive[
                "roughness_region_names"
            ],
            dtype=str,
        )
        expected_names = expected_roughness[
            "roughness_region_names"
        ]

        if (
            stored_names.shape != expected_names.shape
            or not np.array_equal(
                stored_names,
                expected_names,
            )
        ):
            raise ValueError(
                "Checkpoint roughness-region names or order "
                "do not match the selected configuration."
            )

        compare_array(
            archive,
            "bed",
            domain.bed,
        )
        compare_array(
            archive,
            "roughness",
            domain.roughness,
        )

        physical_state = finite_array(
            archive,
            "physical_state",
        )
        initial_state = finite_array(
            archive,
            "initial_state",
        )
        expected_state_shape = (
            3,
            configuration.domain.ny,
            configuration.domain.nx,
        )

        if physical_state.shape != expected_state_shape:
            raise ValueError(
                "Checkpoint physical_state has shape "
                f"{physical_state.shape}; expected "
                f"{expected_state_shape}."
            )

        if initial_state.shape != expected_state_shape:
            raise ValueError(
                "Checkpoint initial_state has shape "
                f"{initial_state.shape}; expected "
                f"{expected_state_shape}."
            )

        simulation_time = scalar_float(
            archive,
            "simulation_time",
        )

        if (
            simulation_time
            > configuration.numerics.simulation_end_time
        ):
            raise ValueError(
                "Checkpoint time lies beyond the selected "
                "simulation_end_time."
            )

        histories = {
            name: finite_array(
                archive,
                name,
            )
            for name in CHECKPOINT_HISTORY_NAMES
        }

        diagnostic_length = histories[
            "diagnostic_times"
        ].size

        for name in DIAGNOSTIC_HISTORY_NAMES:
            if histories[name].shape != (
                diagnostic_length,
            ):
                raise ValueError(
                    f"Checkpoint diagnostic history {name!r} "
                    "is not aligned."
                )

        residual_length = histories[
            "residual_times"
        ].size

        for name in RESIDUAL_HISTORY_NAMES:
            if histories[name].shape != (
                residual_length,
            ):
                raise ValueError(
                    f"Checkpoint residual history {name!r} "
                    "is not aligned."
                )

        snapshot_times = finite_array(
            archive,
            "snapshot_times",
        )
        snapshot_states = finite_array(
            archive,
            "snapshot_states",
        )
        expected_snapshot_shape = (
            snapshot_times.size,
            *expected_state_shape,
        )

        if snapshot_times.ndim != 1:
            raise ValueError(
                "Checkpoint snapshot_times must be one-dimensional."
            )

        if (
            snapshot_states.shape
            != expected_snapshot_shape
        ):
            raise ValueError(
                "Checkpoint snapshot_states has shape "
                f"{snapshot_states.shape}; expected "
                f"{expected_snapshot_shape}."
            )

        if (
            snapshot_times.size > 1
            and np.any(
                np.diff(snapshot_times) <= 0.0
            )
        ):
            raise ValueError(
                "Checkpoint snapshot_times must be strictly increasing."
            )

        return CheckpointState(
            physical_state=physical_state,
            simulation_time=simulation_time,
            completed_steps=scalar_int(
                archive,
                "completed_steps",
            ),
            initial_state=initial_state,
            initial_volume=scalar_float(
                archive,
                "initial_volume",
            ),
            cumulative_boundary_volume=scalar_float(
                archive,
                "cumulative_boundary_volume",
            ),
            cumulative_normalization_volume=scalar_float(
                archive,
                "cumulative_normalization_volume",
            ),
            last_dt=scalar_float(
                archive,
                "last_dt",
            ),
            last_q_in=scalar_float(
                archive,
                "last_q_in",
            ),
            last_nominal_q_in=scalar_float(
                archive,
                "last_nominal_q_in",
            ),
            last_q_out=scalar_float(
                archive,
                "last_q_out",
            ),
            last_wetted_inflow_width=scalar_float(
                archive,
                "last_wetted_inflow_width",
            ),
            snapshot_times=snapshot_times,
            snapshot_states=snapshot_states,
            history_enabled=scalar_bool(
                archive,
                "history_enabled",
            ),
            history_interval=scalar_float(
                archive,
                "history_interval",
            ),
            next_history_time=scalar_float_allow_infinity(
                archive,
                "next_history_time",
            ),
            checkpoint_interval=scalar_float(
                archive,
                "checkpoint_interval",
            ),
            next_checkpoint_time=scalar_float_allow_infinity(
                archive,
                "next_checkpoint_time",
            ),
            **histories,
        )


def checkpoint_filename(
    simulation_time: float,
) -> str:
    """Return a sortable time-labelled checkpoint filename."""
    return (
        "checkpoint_t"
        f"{simulation_time:012.6f}"
        ".npz"
    )


def main(
    arguments: list[str] | None = None,
) -> int:
    """Run the command-line program."""
    parsed = parse_arguments(
        arguments
    )

    try:
        configuration_path = (
            resolve_from_script_directory(
                parsed.config
            )
        )
        configuration = load_configuration(
            configuration_path
        )
        configuration = apply_command_line_overrides(
            configuration,
            parsed,
        )

        domain = build_domain(
            configuration
        )
        paths = case_paths(
            configuration,
            parsed.output,
        )

        restart_state: CheckpointState | None = None

        if parsed.restart is not None:
            restart_path = (
                resolve_from_script_directory(
                    parsed.restart
                )
            )
            restart_state = load_checkpoint(
                restart_path,
                configuration,
                domain,
            )
            print(
                f"Loaded checkpoint: {restart_path}"
            )

        checkpointing_active = (
            configuration.checkpoint.enabled
        )

        if (
            configuration.output.save_results
            or checkpointing_active
        ):
            paths[
                "case_directory"
            ].mkdir(
                parents=True,
                exist_ok=True,
            )

        if checkpointing_active:
            paths[
                "checkpoint_directory"
            ].mkdir(
                parents=True,
                exist_ok=True,
            )

        def save_checkpoint(
            state: CheckpointState,
        ) -> None:
            payload = checkpoint_payload(
                configuration,
                domain,
                state,
                configuration_path,
            )
            latest_path = (
                paths[
                    "checkpoint_directory"
                ]
                / "latest_checkpoint.npz"
            )
            atomic_save_npz(
                latest_path,
                payload,
            )

            if configuration.checkpoint.keep_all:
                labelled_path = (
                    paths[
                        "checkpoint_directory"
                    ]
                    / checkpoint_filename(
                        state.simulation_time
                    )
                )
                atomic_save_npz(
                    labelled_path,
                    payload,
                )

            print(
                "Saved accepted-state checkpoint: "
                f"{latest_path}"
            )

        callback = (
            save_checkpoint
            if checkpointing_active
            else None
        )

        try:
            result = run_simulation(
                configuration=configuration,
                domain=domain,
                record_history=(
                    configuration.output.save_history
                ),
                restart_state=restart_state,
                checkpoint_callback=callback,
            )

        except SimulationInterrupted as error:
            if (
                configuration
                .checkpoint
                .save_on_interrupt
            ):
                save_checkpoint(
                    error.checkpoint_state
                )
                print(
                    "Interrupt checkpoint saved successfully."
                )
            else:
                print(
                    "Simulation interrupted; save_on_interrupt "
                    "is disabled."
                )

            return 130

        if configuration.output.save_results:
            final_path = paths[
                "final_result"
            ]
            payload = result_payload(
                configuration,
                domain,
                result,
                configuration_path,
            )
            atomic_save_npz(
                final_path,
                payload,
            )
            print(
                f"Saved final result: {final_path}"
            )
        else:
            print(
                "Final-result saving disabled."
            )

        if configuration.output.show_summary:
            plot_summary(
                x_centers=domain.x_centers,
                y_centers=domain.y_centers,
                bed=domain.bed,
                final_state=result.final_state,
                diagnostic_times=(
                    result.diagnostic_times
                ),
                mass_residuals=(
                    result.mass_residuals
                ),
                dry_depth=(
                    configuration
                    .wetting_drying
                    .dry_depth
                ),
                velocity_depth=(
                    configuration
                    .wetting_drying
                    .velocity_depth
                ),
                show=True,
            )

        return 0

    except (
        ConfigurationError,
        FileNotFoundError,
        KeyError,
        ValueError,
        RuntimeError,
        FloatingPointError,
        OSError,
    ) as error:
        print(
            f"Part 4 solver error: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )