"""Conservative wetting-and-drying shallow-water solver for Part 4."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time as wall_time
from typing import Callable

import numpy as np

from configuration import SimulationConfig


@dataclass
class DomainData:
    """Computational grid, trapezoidal bed, and roughness fields."""

    dx: float
    dy: float
    x_centers: np.ndarray
    y_centers: np.ndarray
    bed: np.ndarray
    bed_with_ghosts: np.ndarray
    cross_section_bed: np.ndarray
    centerline_bed: np.ndarray
    roughness: np.ndarray
    roughness_region_ids: np.ndarray
    bank_run: float
    side_slope: float


@dataclass
class SimulationResult:
    """Final accepted solution and stored histories."""

    domain: DomainData
    final_state: np.ndarray
    final_time: float
    completed_steps: int
    wall_clock_runtime: float

    diagnostic_times: np.ndarray
    time_steps: np.ndarray
    minimum_depths: np.ndarray
    minimum_positive_depths: np.ndarray
    maximum_depths: np.ndarray
    maximum_speeds: np.ndarray
    mean_depths: np.ndarray
    mean_downstream_velocities: np.ndarray
    inflow_discharges: np.ndarray
    nominal_inflow_discharges: np.ndarray
    outflow_discharges: np.ndarray
    wetted_inflow_widths: np.ndarray
    total_volumes: np.ndarray
    mass_residuals: np.ndarray
    normalization_volume_corrections: np.ndarray
    wet_cell_counts: np.ndarray
    dry_cell_counts: np.ndarray
    wet_fractions: np.ndarray

    residual_times: np.ndarray
    residual_h: np.ndarray
    residual_hu: np.ndarray
    residual_hv: np.ndarray
    discharge_imbalance: np.ndarray

    snapshot_times: np.ndarray
    snapshot_states: np.ndarray
    maximum_state_changes: np.ndarray
    cumulative_boundary_volume: float
    cumulative_normalization_volume: float


@dataclass
class CheckpointState:
    """Accepted state and histories needed for a consistent restart."""

    physical_state: np.ndarray
    simulation_time: float
    completed_steps: int

    initial_state: np.ndarray
    initial_volume: float
    cumulative_boundary_volume: float
    cumulative_normalization_volume: float

    last_dt: float
    last_q_in: float
    last_nominal_q_in: float
    last_q_out: float
    last_wetted_inflow_width: float

    diagnostic_times: np.ndarray
    time_steps: np.ndarray
    minimum_depths: np.ndarray
    minimum_positive_depths: np.ndarray
    maximum_depths: np.ndarray
    maximum_speeds: np.ndarray
    mean_depths: np.ndarray
    mean_downstream_velocities: np.ndarray
    inflow_discharges: np.ndarray
    nominal_inflow_discharges: np.ndarray
    outflow_discharges: np.ndarray
    wetted_inflow_widths: np.ndarray
    total_volumes: np.ndarray
    mass_residuals: np.ndarray
    normalization_volume_corrections: np.ndarray
    wet_cell_counts: np.ndarray
    dry_cell_counts: np.ndarray
    wet_fractions: np.ndarray

    residual_times: np.ndarray
    residual_h: np.ndarray
    residual_hu: np.ndarray
    residual_hv: np.ndarray
    discharge_imbalance: np.ndarray

    snapshot_times: np.ndarray
    snapshot_states: np.ndarray

    history_enabled: bool
    history_interval: float
    next_history_time: float

    checkpoint_interval: float
    next_checkpoint_time: float


class SimulationInterrupted(KeyboardInterrupt):
    """Carry the most recently accepted state after Ctrl+C."""

    def __init__(
        self,
        checkpoint_state: CheckpointState,
    ) -> None:
        super().__init__(
            "Simulation interrupted after an accepted time step."
        )
        self.checkpoint_state = checkpoint_state


CheckpointCallback = Callable[
    [CheckpointState],
    None,
]


def trapezoidal_cross_section_bed(
    y_coordinates: np.ndarray,
    total_width: float,
    bottom_width: float,
    bank_height: float,
) -> np.ndarray:
    """Return bed elevation above the channel centerline bed."""
    y_coordinates = np.asarray(
        y_coordinates,
        dtype=float,
    )
    bank_run = 0.5 * (
        total_width - bottom_width
    )
    centerline = 0.5 * total_width
    normalized_bank_distance = (
        np.abs(
            y_coordinates - centerline
        )
        - 0.5 * bottom_width
    ) / bank_run

    return bank_height * np.maximum(
        0.0,
        normalized_bank_distance,
    )


def build_domain(
    configuration: SimulationConfig,
) -> DomainData:
    """Construct the Cartesian grid, trapezoidal bed, and roughness."""
    domain_config = configuration.domain
    geometry_config = configuration.geometry
    roughness_config = configuration.roughness

    dx = (
        domain_config.length
        / domain_config.nx
    )
    dy = (
        domain_config.width
        / domain_config.ny
    )

    x_centers = (
        np.arange(
            domain_config.nx,
            dtype=float,
        )
        + 0.5
    ) * dx
    y_centers = (
        np.arange(
            domain_config.ny,
            dtype=float,
        )
        + 0.5
    ) * dy

    centerline_bed = (
        domain_config.bed_elevation_at_x0
        - domain_config.bed_slope
        * x_centers
    )
    cross_section_bed = (
        trapezoidal_cross_section_bed(
            y_coordinates=y_centers,
            total_width=domain_config.width,
            bottom_width=(
                geometry_config.bottom_width
            ),
            bank_height=(
                geometry_config.bank_height
            ),
        )
    )
    bed = (
        centerline_bed[None, :]
        + cross_section_bed[:, None]
    )

    x_with_ghosts = (
        np.arange(
            domain_config.nx + 2,
            dtype=float,
        )
        - 0.5
    ) * dx
    centerline_bed_with_ghosts = (
        domain_config.bed_elevation_at_x0
        - domain_config.bed_slope
        * x_with_ghosts
    )

    bed_with_ghosts = np.empty(
        (
            domain_config.ny + 2,
            domain_config.nx + 2,
        ),
        dtype=float,
    )
    bed_with_ghosts[1:-1, :] = (
        centerline_bed_with_ghosts[None, :]
        + cross_section_bed[:, None]
    )
    bed_with_ghosts[0, :] = (
        bed_with_ghosts[1, :]
    )
    bed_with_ghosts[-1, :] = (
        bed_with_ghosts[-2, :]
    )

    x_grid, y_grid = np.meshgrid(
        x_centers,
        y_centers,
    )
    roughness = np.full(
        (
            domain_config.ny,
            domain_config.nx,
        ),
        roughness_config.base_manning_n,
        dtype=float,
    )
    roughness_region_ids = np.zeros(
        roughness.shape,
        dtype=np.int64,
    )

    for region_id, region in enumerate(
        roughness_config.regions,
        start=1,
    ):
        in_region = (
            (x_grid >= region.x_limits[0])
            & (x_grid <= region.x_limits[1])
            & (y_grid >= region.y_limits[0])
            & (y_grid <= region.y_limits[1])
        )
        roughness[in_region] = (
            region.manning_n
        )
        roughness_region_ids[in_region] = (
            region_id
        )

    return DomainData(
        dx=dx,
        dy=dy,
        x_centers=x_centers,
        y_centers=y_centers,
        bed=bed,
        bed_with_ghosts=bed_with_ghosts,
        cross_section_bed=cross_section_bed,
        centerline_bed=centerline_bed,
        roughness=roughness,
        roughness_region_ids=roughness_region_ids,
        bank_run=geometry_config.bank_run(
            domain_config.width
        ),
        side_slope=geometry_config.side_slope(
            domain_config.width
        ),
    )


def wet_mask(
    depth: np.ndarray,
    dry_depth: float,
) -> np.ndarray:
    """Return true where stored depth is dynamically wet."""
    return np.asarray(
        depth,
        dtype=float,
    ) > dry_depth


def conservative_to_primitive(
    U: np.ndarray,
    dry_depth: float,
    velocity_depth: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Convert [h, hu, hv] to safely evaluated primitive variables."""
    h = U[0]
    wet = wet_mask(
        h,
        dry_depth,
    )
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
        U[1],
        denominator,
        out=u,
        where=wet,
    )
    np.divide(
        U[2],
        denominator,
        out=v,
        where=wet,
    )

    return h, u, v


def normalize_physical_state(
    state: np.ndarray,
    dry_depth: float,
    negative_depth_tolerance: float,
    cell_area: float,
    label: str,
) -> float:
    """
    Enforce exact dry states and return the signed volume adjustment.

    A positive returned value means water was added; a negative value
    means water was removed. Depths below the negative tolerance are
    rejected rather than repaired.
    """
    if not np.all(
        np.isfinite(state)
    ):
        raise FloatingPointError(
            f"Nonfinite value detected in {label}."
        )

    h = state[0]
    minimum_depth = float(
        np.min(h)
    )

    if minimum_depth < -negative_depth_tolerance:
        raise RuntimeError(
            f"Depth below the permitted negative tolerance in "
            f"{label}: min(h)={minimum_depth:.6e} m, tolerance="
            f"{negative_depth_tolerance:.6e} m."
        )

    old_volume = float(
        np.sum(h) * cell_area
    )
    dry = h <= dry_depth

    state[0, dry] = 0.0
    state[1, dry] = 0.0
    state[2, dry] = 0.0

    new_volume = float(
        np.sum(state[0]) * cell_area
    )
    return new_volume - old_volume


def check_physical_state(
    U: np.ndarray,
    label: str,
    dry_depth: float,
    negative_depth_tolerance: float,
) -> None:
    """Check finiteness, nonnegative depth, and exact dry momentum."""
    physical = U[
        :,
        1:-1,
        1:-1,
    ]

    if not np.all(
        np.isfinite(physical)
    ):
        raise FloatingPointError(
            f"Nonfinite value detected in {label}."
        )

    minimum_depth = float(
        np.min(physical[0])
    )
    if minimum_depth < -negative_depth_tolerance:
        raise RuntimeError(
            f"Invalid negative depth in {label}: "
            f"min(h)={minimum_depth:.6e} m."
        )

    dry = physical[0] <= dry_depth
    if np.any(
        physical[0, dry] != 0.0
    ):
        raise RuntimeError(
            f"Nonzero dry-cell depth detected in {label}."
        )
    if np.any(
        physical[1, dry] != 0.0
    ) or np.any(
        physical[2, dry] != 0.0
    ):
        raise RuntimeError(
            f"Nonzero dry-cell momentum detected in {label}."
        )


def initial_physical_state(
    configuration: SimulationConfig,
    domain: DomainData,
) -> np.ndarray:
    """Construct a partially wet conservative initial state."""
    flow = configuration.flow
    wetting = configuration.wetting_drying
    domain_config = configuration.domain

    state = np.zeros(
        (
            3,
            domain_config.ny,
            domain_config.nx,
        ),
        dtype=float,
    )

    if flow.mode == "still_water":
        if flow.initial_water_surface_elevation is None:
            raise ValueError(
                "Still-water mode requires an initial "
                "water-surface elevation."
            )

        state[0] = np.maximum(
            0.0,
            flow.initial_water_surface_elevation
            - domain.bed,
        )
    else:
        if flow.initial_centerline_depth is None:
            raise ValueError(
                "Discharge mode requires an initial centerline depth."
            )

        local_depth = np.maximum(
            0.0,
            flow.initial_centerline_depth
            - domain.cross_section_bed,
        )
        state[0] = local_depth[:, None]
        wet = state[0] > wetting.dry_depth
        state[1, wet] = (
            flow.discharge_per_width
        )

    normalize_physical_state(
        state=state,
        dry_depth=wetting.dry_depth,
        negative_depth_tolerance=(
            wetting.negative_depth_tolerance
        ),
        cell_area=domain.dx * domain.dy,
        label="initial condition",
    )
    return state


def apply_boundary_conditions(
    U: np.ndarray,
    bed_with_ghosts: np.ndarray,
    configuration: SimulationConfig,
) -> np.ndarray:
    """Fill the ghost layer with wet/dry-aware boundary states."""
    flow = configuration.flow
    domain = configuration.domain
    wetting = configuration.wetting_drying
    dry_depth = wetting.dry_depth

    if flow.mode == "still_water":
        if flow.initial_water_surface_elevation is None:
            raise ValueError(
                "Still-water mode requires an initial "
                "water-surface elevation."
            )

        eta = flow.initial_water_surface_elevation
        U[0, 1:-1, 0] = np.maximum(
            0.0,
            eta - bed_with_ghosts[1:-1, 0],
        )
        U[0, 1:-1, -1] = np.maximum(
            0.0,
            eta - bed_with_ghosts[1:-1, -1],
        )
        U[1:, 1:-1, 0] = 0.0
        U[1:, 1:-1, -1] = 0.0

    else:
        if flow.downstream_centerline_depth is None:
            raise ValueError(
                "Discharge mode requires a downstream depth."
            )

        interior_eta = (
            U[0, 1:-1, 1]
            + bed_with_ghosts[1:-1, 1]
        )
        upstream_depth = np.maximum(
            0.0,
            interior_eta
            - bed_with_ghosts[1:-1, 0],
        )
        upstream_wet = (
            upstream_depth > dry_depth
        )
        U[0, 1:-1, 0] = np.where(
            upstream_wet,
            upstream_depth,
            0.0,
        )
        U[1, 1:-1, 0] = np.where(
            upstream_wet,
            flow.discharge_per_width,
            0.0,
        )
        U[2, 1:-1, 0] = 0.0

        dx = domain.length / domain.nx
        x_downstream_ghost = (
            domain.length + 0.5 * dx
        )
        centerline_bed_downstream = (
            domain.bed_elevation_at_x0
            - domain.bed_slope
            * x_downstream_ghost
        )
        downstream_eta = (
            centerline_bed_downstream
            + flow.downstream_centerline_depth
        )
        downstream_depth = np.maximum(
            0.0,
            downstream_eta
            - bed_with_ghosts[1:-1, -1],
        )
        downstream_wet = (
            downstream_depth > dry_depth
        )
        donor_wet = (
            U[0, 1:-1, -2] > dry_depth
        )
        copy_momentum = (
            downstream_wet & donor_wet
        )

        U[0, 1:-1, -1] = np.where(
            downstream_wet,
            downstream_depth,
            0.0,
        )
        U[1, 1:-1, -1] = np.where(
            copy_momentum,
            U[1, 1:-1, -2],
            0.0,
        )
        U[2, 1:-1, -1] = np.where(
            copy_momentum,
            U[2, 1:-1, -2],
            0.0,
        )

    # Reflective slip walls.
    U[0, 0, :] = U[0, 1, :]
    U[1, 0, :] = U[1, 1, :]
    U[2, 0, :] = -U[2, 1, :]

    U[0, -1, :] = U[0, -2, :]
    U[1, -1, :] = U[1, -2, :]
    U[2, -1, :] = -U[2, -2, :]

    ghost_dry = U[0] <= dry_depth
    U[0, ghost_dry] = 0.0
    U[1, ghost_dry] = 0.0
    U[2, ghost_dry] = 0.0

    return U


def physical_flux_x(
    U: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
) -> np.ndarray:
    """Return the physical shallow-water x-flux."""
    h, u, v = conservative_to_primitive(
        U,
        dry_depth,
        velocity_depth,
    )
    return np.stack(
        (
            U[1],
            U[1] * u
            + 0.5 * gravity * h * h,
            U[1] * v,
        ),
        axis=0,
    )


def physical_flux_y(
    U: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
) -> np.ndarray:
    """Return the physical shallow-water y-flux."""
    h, u, v = conservative_to_primitive(
        U,
        dry_depth,
        velocity_depth,
    )
    return np.stack(
        (
            U[2],
            U[2] * u,
            U[2] * v
            + 0.5 * gravity * h * h,
        ),
        axis=0,
    )


def hll_flux_x(
    U_left: np.ndarray,
    U_right: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
) -> np.ndarray:
    """Compute a wet/dry-aware HLL x-flux."""
    h_left, u_left, _ = conservative_to_primitive(
        U_left,
        dry_depth,
        velocity_depth,
    )
    h_right, u_right, _ = conservative_to_primitive(
        U_right,
        dry_depth,
        velocity_depth,
    )

    c_left = np.sqrt(
        gravity * np.maximum(h_left, 0.0)
    )
    c_right = np.sqrt(
        gravity * np.maximum(h_right, 0.0)
    )
    s_left = np.minimum(
        u_left - c_left,
        u_right - c_right,
    )
    s_right = np.maximum(
        u_left + c_left,
        u_right + c_right,
    )

    flux_left = physical_flux_x(
        U_left,
        gravity,
        dry_depth,
        velocity_depth,
    )
    flux_right = physical_flux_x(
        U_right,
        gravity,
        dry_depth,
        velocity_depth,
    )

    denominator = s_right - s_left
    safe_denominator = np.where(
        denominator > 0.0,
        denominator,
        1.0,
    )
    middle_flux = (
        s_right[None, ...] * flux_left
        - s_left[None, ...] * flux_right
        + (s_left * s_right)[None, ...]
        * (U_right - U_left)
    ) / safe_denominator[None, ...]

    result = np.where(
        (s_left >= 0.0)[None, ...],
        flux_left,
        np.where(
            (s_right <= 0.0)[None, ...],
            flux_right,
            middle_flux,
        ),
    )
    both_dry = (
        (h_left <= dry_depth)
        & (h_right <= dry_depth)
    )
    result[:, both_dry] = 0.0
    return result


def hll_flux_y(
    U_lower: np.ndarray,
    U_upper: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
) -> np.ndarray:
    """Compute a wet/dry-aware HLL y-flux."""
    h_lower, _, v_lower = conservative_to_primitive(
        U_lower,
        dry_depth,
        velocity_depth,
    )
    h_upper, _, v_upper = conservative_to_primitive(
        U_upper,
        dry_depth,
        velocity_depth,
    )

    c_lower = np.sqrt(
        gravity * np.maximum(h_lower, 0.0)
    )
    c_upper = np.sqrt(
        gravity * np.maximum(h_upper, 0.0)
    )
    s_lower = np.minimum(
        v_lower - c_lower,
        v_upper - c_upper,
    )
    s_upper = np.maximum(
        v_lower + c_lower,
        v_upper + c_upper,
    )

    flux_lower = physical_flux_y(
        U_lower,
        gravity,
        dry_depth,
        velocity_depth,
    )
    flux_upper = physical_flux_y(
        U_upper,
        gravity,
        dry_depth,
        velocity_depth,
    )

    denominator = s_upper - s_lower
    safe_denominator = np.where(
        denominator > 0.0,
        denominator,
        1.0,
    )
    middle_flux = (
        s_upper[None, ...] * flux_lower
        - s_lower[None, ...] * flux_upper
        + (s_lower * s_upper)[None, ...]
        * (U_upper - U_lower)
    ) / safe_denominator[None, ...]

    result = np.where(
        (s_lower >= 0.0)[None, ...],
        flux_lower,
        np.where(
            (s_upper <= 0.0)[None, ...],
            flux_upper,
            middle_flux,
        ),
    )
    both_dry = (
        (h_lower <= dry_depth)
        & (h_upper <= dry_depth)
    )
    result[:, both_dry] = 0.0
    return result


def hydrostatic_reconstruction(
    U_first: np.ndarray,
    U_second: np.ndarray,
    bed_first: np.ndarray,
    bed_second: np.ndarray,
    dry_depth: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Reconstruct nonnegative states above the higher face bed."""
    h_first = U_first[0]
    h_second = U_second[0]
    face_bed = np.maximum(
        bed_first,
        bed_second,
    )

    h_first_star = np.maximum(
        0.0,
        h_first + bed_first - face_bed,
    )
    h_second_star = np.maximum(
        0.0,
        h_second + bed_second - face_bed,
    )

    first_ratio = np.zeros_like(
        h_first
    )
    second_ratio = np.zeros_like(
        h_second
    )
    np.divide(
        h_first_star,
        h_first,
        out=first_ratio,
        where=h_first > dry_depth,
    )
    np.divide(
        h_second_star,
        h_second,
        out=second_ratio,
        where=h_second > dry_depth,
    )

    U_first_star = U_first.copy()
    U_second_star = U_second.copy()

    U_first_star[0] = h_first_star
    U_first_star[1] = U_first[1] * first_ratio
    U_first_star[2] = U_first[2] * first_ratio

    U_second_star[0] = h_second_star
    U_second_star[1] = U_second[1] * second_ratio
    U_second_star[2] = U_second[2] * second_ratio

    first_dry = h_first_star <= dry_depth
    second_dry = h_second_star <= dry_depth

    U_first_star[:, first_dry] = 0.0
    U_second_star[:, second_dry] = 0.0

    return (
        U_first_star,
        U_second_star,
        h_first_star,
        h_second_star,
    )


def hydrostatic_hll_flux_x(
    U_left: np.ndarray,
    U_right: np.ndarray,
    bed_left: np.ndarray,
    bed_right: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return common HLL flux and side-specific x corrections."""
    (
        U_left_star,
        U_right_star,
        h_left_star,
        h_right_star,
    ) = hydrostatic_reconstruction(
        U_left,
        U_right,
        bed_left,
        bed_right,
        dry_depth,
    )

    common_flux = hll_flux_x(
        U_left_star,
        U_right_star,
        gravity,
        dry_depth,
        velocity_depth,
    )

    left_correction = np.zeros_like(
        common_flux
    )
    right_correction = np.zeros_like(
        common_flux
    )
    left_correction[1] = (
        0.5 * gravity
        * (
            U_left[0] ** 2
            - h_left_star**2
        )
    )
    right_correction[1] = (
        0.5 * gravity
        * (
            U_right[0] ** 2
            - h_right_star**2
        )
    )

    return (
        common_flux,
        left_correction,
        right_correction,
    )


def hydrostatic_hll_flux_y(
    U_lower: np.ndarray,
    U_upper: np.ndarray,
    bed_lower: np.ndarray,
    bed_upper: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return common HLL flux and side-specific y corrections."""
    (
        U_lower_star,
        U_upper_star,
        h_lower_star,
        h_upper_star,
    ) = hydrostatic_reconstruction(
        U_lower,
        U_upper,
        bed_lower,
        bed_upper,
        dry_depth,
    )

    common_flux = hll_flux_y(
        U_lower_star,
        U_upper_star,
        gravity,
        dry_depth,
        velocity_depth,
    )

    lower_correction = np.zeros_like(
        common_flux
    )
    upper_correction = np.zeros_like(
        common_flux
    )
    lower_correction[2] = (
        0.5 * gravity
        * (
            U_lower[0] ** 2
            - h_lower_star**2
        )
    )
    upper_correction[2] = (
        0.5 * gravity
        * (
            U_upper[0] ** 2
            - h_upper_star**2
        )
    )

    return (
        common_flux,
        lower_correction,
        upper_correction,
    )


def limit_face_fluxes(
    flux_x: np.ndarray,
    flux_y: np.ndarray,
    physical_depth: np.ndarray,
    dt: float,
    dx: float,
    dy: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Apply one conservative donor-cell draining limiter per face.

    The same factor multiplies all components of the common HLL flux.
    Hydrostatic pressure corrections are added afterward.
    """
    mass_x = flux_x[0]
    mass_y = flux_y[0]

    outgoing_rate = (
        np.maximum(
            mass_x[:, 1:],
            0.0,
        )
        + np.maximum(
            -mass_x[:, :-1],
            0.0,
        )
    ) / dx + (
        np.maximum(
            mass_y[1:, :],
            0.0,
        )
        + np.maximum(
            -mass_y[:-1, :],
            0.0,
        )
    ) / dy

    theta = np.ones_like(
        physical_depth
    )
    draining = outgoing_rate > 0.0
    theta[draining] = np.minimum(
        1.0,
        physical_depth[draining]
        / (
            dt * outgoing_rate[draining]
        ),
    )

    # x-face donors: left for positive flux, right for negative flux.
    theta_left = np.ones_like(
        mass_x
    )
    theta_right = np.ones_like(
        mass_x
    )
    theta_left[:, 1:] = theta
    theta_right[:, :-1] = theta
    theta_x = np.where(
        mass_x >= 0.0,
        theta_left,
        theta_right,
    )

    # y-face donors: lower for positive flux, upper for negative flux.
    theta_lower = np.ones_like(
        mass_y
    )
    theta_upper = np.ones_like(
        mass_y
    )
    theta_lower[1:, :] = theta
    theta_upper[:-1, :] = theta
    theta_y = np.where(
        mass_y >= 0.0,
        theta_lower,
        theta_upper,
    )

    return (
        flux_x * theta_x[None, ...],
        flux_y * theta_y[None, ...],
        theta,
    )


def spatial_operator(
    U: np.ndarray,
    bed_with_ghosts: np.ndarray,
    dx: float,
    dy: float,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
    dt: float,
) -> tuple[
    np.ndarray,
    float,
    float,
]:
    """Return the positivity-limited hydrostatic operator and discharge."""
    (
        common_x,
        correction_x_left,
        correction_x_right,
    ) = hydrostatic_hll_flux_x(
        U_left=U[:, 1:-1, :-1],
        U_right=U[:, 1:-1, 1:],
        bed_left=bed_with_ghosts[
            1:-1,
            :-1,
        ],
        bed_right=bed_with_ghosts[
            1:-1,
            1:,
        ],
        gravity=gravity,
        dry_depth=dry_depth,
        velocity_depth=velocity_depth,
    )

    (
        common_y,
        correction_y_lower,
        correction_y_upper,
    ) = hydrostatic_hll_flux_y(
        U_lower=U[:, :-1, 1:-1],
        U_upper=U[:, 1:, 1:-1],
        bed_lower=bed_with_ghosts[
            :-1,
            1:-1,
        ],
        bed_upper=bed_with_ghosts[
            1:,
            1:-1,
        ],
        gravity=gravity,
        dry_depth=dry_depth,
        velocity_depth=velocity_depth,
    )

    limited_x, limited_y, _ = limit_face_fluxes(
        flux_x=common_x,
        flux_y=common_y,
        physical_depth=U[0, 1:-1, 1:-1],
        dt=dt,
        dx=dx,
        dy=dy,
    )

    flux_x_left = (
        limited_x + correction_x_left
    )
    flux_x_right = (
        limited_x + correction_x_right
    )
    flux_y_lower = (
        limited_y + correction_y_lower
    )
    flux_y_upper = (
        limited_y + correction_y_upper
    )

    operator = -(
        (
            flux_x_left[:, :, 1:]
            - flux_x_right[:, :, :-1]
        ) / dx
        + (
            flux_y_lower[:, 1:, :]
            - flux_y_upper[:, :-1, :]
        ) / dy
    )

    q_in = float(
        np.sum(
            limited_x[0, :, 0]
        ) * dy
    )
    q_out = float(
        np.sum(
            limited_x[0, :, -1]
        ) * dy
    )

    return operator, q_in, q_out


def apply_manning_friction(
    physical_state: np.ndarray,
    roughness: np.ndarray,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
    duration: float,
) -> None:
    """Apply analytic direction-preserving Manning momentum damping."""
    if duration <= 0.0:
        return

    h = physical_state[0]
    wet = h > dry_depth
    momentum_magnitude = np.sqrt(
        physical_state[1] ** 2
        + physical_state[2] ** 2
    )
    effective_depth = np.maximum(
        h,
        velocity_depth,
    )

    coefficient = np.zeros_like(
        h
    )
    coefficient[wet] = (
        gravity
        * roughness[wet] ** 2
        / effective_depth[wet] ** (7.0 / 3.0)
    )
    damping = (
        1.0
        + duration
        * coefficient
        * momentum_magnitude
    )

    physical_state[1, wet] /= damping[wet]
    physical_state[2, wet] /= damping[wet]
    physical_state[1, ~wet] = 0.0
    physical_state[2, ~wet] = 0.0


def calculate_cfl_timestep(
    U: np.ndarray,
    dx: float,
    dy: float,
    gravity: float,
    dry_depth: float,
    velocity_depth: float,
    cfl: float,
) -> float:
    """Compute the unsplit two-dimensional wet-cell CFL time step."""
    h, u, v = conservative_to_primitive(
        U[:, 1:-1, 1:-1],
        dry_depth,
        velocity_depth,
    )
    wet = h > dry_depth
    wave_speed = np.zeros_like(
        h
    )
    wave_speed[wet] = np.sqrt(
        gravity * h[wet]
    )

    inverse_dt_field = (
        (
            np.abs(u) + wave_speed
        ) / dx
        + (
            np.abs(v) + wave_speed
        ) / dy
    )
    inverse_dt = float(
        np.max(
            inverse_dt_field
        )
    )

    if (
        not np.isfinite(inverse_dt)
        or inverse_dt <= 0.0
    ):
        raise FloatingPointError(
            "Invalid wet-cell CFL wave-speed measure: "
            f"{inverse_dt}."
        )

    return cfl / inverse_dt


def advance_ssp_rk2(
    U: np.ndarray,
    dt: float,
    domain: DomainData,
    configuration: SimulationConfig,
) -> tuple[
    np.ndarray,
    float,
    float,
    float,
]:
    """
    Advance one Strang-split, positivity-preserving SSP-RK2 step.

    Manning friction is applied for half a step before and after the
    hydrostatic SSP-RK2 update. The returned volume correction contains
    only exact-dry normalization performed during the RK stages.
    """
    flow = configuration.flow
    wetting = configuration.wetting_drying
    area = domain.dx * domain.dy

    start = U.copy()
    apply_manning_friction(
        physical_state=start[:, 1:-1, 1:-1],
        roughness=domain.roughness,
        gravity=flow.gravity,
        dry_depth=wetting.dry_depth,
        velocity_depth=wetting.velocity_depth,
        duration=0.5 * dt,
    )
    apply_boundary_conditions(
        start,
        domain.bed_with_ghosts,
        configuration,
    )

    rhs_0, q_in_0, q_out_0 = spatial_operator(
        U=start,
        bed_with_ghosts=domain.bed_with_ghosts,
        dx=domain.dx,
        dy=domain.dy,
        gravity=flow.gravity,
        dry_depth=wetting.dry_depth,
        velocity_depth=wetting.velocity_depth,
        dt=dt,
    )

    stage_1 = start.copy()
    stage_1[:, 1:-1, 1:-1] = (
        start[:, 1:-1, 1:-1]
        + dt * rhs_0
    )
    correction_1 = normalize_physical_state(
        state=stage_1[:, 1:-1, 1:-1],
        dry_depth=wetting.dry_depth,
        negative_depth_tolerance=(
            wetting.negative_depth_tolerance
        ),
        cell_area=area,
        label="SSP-RK2 stage 1",
    )
    apply_boundary_conditions(
        stage_1,
        domain.bed_with_ghosts,
        configuration,
    )

    rhs_1, q_in_1, q_out_1 = spatial_operator(
        U=stage_1,
        bed_with_ghosts=domain.bed_with_ghosts,
        dx=domain.dx,
        dy=domain.dy,
        gravity=flow.gravity,
        dry_depth=wetting.dry_depth,
        velocity_depth=wetting.velocity_depth,
        dt=dt,
    )

    stage_2 = stage_1.copy()
    stage_2[:, 1:-1, 1:-1] = (
        stage_1[:, 1:-1, 1:-1]
        + dt * rhs_1
    )
    correction_2 = normalize_physical_state(
        state=stage_2[:, 1:-1, 1:-1],
        dry_depth=wetting.dry_depth,
        negative_depth_tolerance=(
            wetting.negative_depth_tolerance
        ),
        cell_area=area,
        label="SSP-RK2 stage 2 Euler state",
    )

    updated = start.copy()
    updated[:, 1:-1, 1:-1] = (
        0.5 * start[:, 1:-1, 1:-1]
        + 0.5 * stage_2[:, 1:-1, 1:-1]
    )
    correction_3 = normalize_physical_state(
        state=updated[:, 1:-1, 1:-1],
        dry_depth=wetting.dry_depth,
        negative_depth_tolerance=(
            wetting.negative_depth_tolerance
        ),
        cell_area=area,
        label="completed SSP-RK2 flux update",
    )

    apply_manning_friction(
        physical_state=updated[:, 1:-1, 1:-1],
        roughness=domain.roughness,
        gravity=flow.gravity,
        dry_depth=wetting.dry_depth,
        velocity_depth=wetting.velocity_depth,
        duration=0.5 * dt,
    )
    apply_boundary_conditions(
        updated,
        domain.bed_with_ghosts,
        configuration,
    )
    check_physical_state(
        updated,
        "completed time step",
        wetting.dry_depth,
        wetting.negative_depth_tolerance,
    )

    accepted_correction = (
        0.5 * (
            correction_1 + correction_2
        )
        + correction_3
    )

    return (
        updated,
        0.5 * (q_in_0 + q_in_1),
        0.5 * (q_out_0 + q_out_1),
        accepted_correction,
    )


def inflow_wetting_diagnostics(
    U: np.ndarray,
    configuration: SimulationConfig,
    dy: float,
) -> tuple[
    float,
    float,
]:
    """Return discrete wet inlet width and nominal imposed discharge."""
    wetting = configuration.wetting_drying
    flow = configuration.flow
    wet_rows = (
        U[0, 1:-1, 0]
        > wetting.dry_depth
    )
    width = float(
        np.count_nonzero(wet_rows)
        * dy
    )

    if flow.mode == "discharge":
        nominal_discharge = (
            flow.discharge_per_width
            * width
        )
    else:
        nominal_discharge = 0.0

    return width, nominal_discharge


def compute_diagnostics(
    U: np.ndarray,
    dx: float,
    dy: float,
    dry_depth: float,
    velocity_depth: float,
) -> dict[str, float]:
    """Compute domain and wet-cell diagnostics."""
    h, u, v = conservative_to_primitive(
        U[:, 1:-1, 1:-1],
        dry_depth,
        velocity_depth,
    )
    wet = h > dry_depth
    wet_count = int(
        np.count_nonzero(wet)
    )
    total_count = int(
        h.size
    )
    dry_count = total_count - wet_count

    if wet_count:
        minimum_positive_depth = float(
            np.min(h[wet])
        )
        maximum_speed = float(
            np.max(
                np.sqrt(
                    u[wet] ** 2
                    + v[wet] ** 2
                )
            )
        )
        mean_u = float(
            np.mean(
                u[wet]
            )
        )
    else:
        minimum_positive_depth = 0.0
        maximum_speed = 0.0
        mean_u = 0.0

    return {
        "h_min": float(np.min(h)),
        "h_min_positive": minimum_positive_depth,
        "h_max": float(np.max(h)),
        "speed_max": maximum_speed,
        "mean_h": float(np.mean(h)),
        "mean_u": mean_u,
        "volume": float(
            np.sum(h) * dx * dy
        ),
        "wet_count": float(wet_count),
        "dry_count": float(dry_count),
        "wet_fraction": float(
            wet_count / total_count
        ),
    }


def print_diagnostic_line(
    step: int,
    simulation_time: float,
    dt: float,
    values: dict[str, float],
    q_in: float,
    nominal_q_in: float,
    q_out: float,
    wetted_inflow_width: float,
    residual: float,
    normalization_correction: float,
) -> None:
    """Print one runtime diagnostic record."""
    print(
        f"step={step:6d}  "
        f"t={simulation_time:10.3f} s  "
        f"dt={dt:9.5f} s  "
        f"h+_min={values['h_min_positive']:.6e} m  "
        f"h_max={values['h_max']:.6f} m\n"
        f"               "
        f"wet={int(values['wet_count'])}  "
        f"dry={int(values['dry_count'])}  "
        f"wet fraction={values['wet_fraction']:.4f}  "
        f"|V|_max={values['speed_max']:.6f} m/s\n"
        f"               "
        f"Wwet,in={wetted_inflow_width:.6f} m  "
        f"Qin={q_in:.8f}  "
        f"Qnom={nominal_q_in:.8f}  "
        f"Qout={q_out:.8f} m^3/s\n"
        f"               "
        f"volume={values['volume']:.10f} m^3  "
        f"mass residual={residual:+.3e} m^3  "
        f"dry correction={normalization_correction:+.3e} m^3"
    )


def _next_scheduled_time(
    current_time: float,
    interval: float,
) -> float:
    """Return the first interval multiple strictly after current time."""
    tolerance = (
        10.0
        * np.finfo(float).eps
        * max(
            1.0,
            abs(current_time),
            interval,
        )
    )
    completed = math.floor(
        (current_time + tolerance)
        / interval
    )
    next_time = (
        completed + 1
    ) * interval

    if next_time <= current_time + tolerance:
        next_time += interval

    return float(
        next_time
    )


def _snapshot_array(
    states: list[np.ndarray],
    ny: int,
    nx: int,
) -> np.ndarray:
    """Convert a snapshot list to a consistently shaped array."""
    if states:
        return np.stack(
            states,
            axis=0,
        )

    return np.empty(
        (
            0,
            3,
            ny,
            nx,
        ),
        dtype=float,
    )


def _record_interpolated_snapshots(
    previous_state: np.ndarray,
    current_state: np.ndarray,
    previous_time: float,
    current_time: float,
    next_snapshot_time: float,
    history_interval: float,
    simulation_end_time: float,
    snapshot_times: list[float],
    snapshot_states: list[np.ndarray],
    configuration: SimulationConfig,
    cell_area: float,
) -> float:
    """Record plotting-only conservative snapshots at physical times."""
    tolerance = (
        10.0
        * np.finfo(float).eps
        * max(
            1.0,
            simulation_end_time,
        )
    )
    wetting = configuration.wetting_drying

    while (
        next_snapshot_time
        <= current_time + tolerance
        and next_snapshot_time
        <= simulation_end_time + tolerance
    ):
        if current_time > previous_time:
            fraction = (
                next_snapshot_time
                - previous_time
            ) / (
                current_time
                - previous_time
            )
        else:
            fraction = 1.0

        fraction = float(
            np.clip(
                fraction,
                0.0,
                1.0,
            )
        )
        snapshot = (
            (1.0 - fraction)
            * previous_state
            + fraction
            * current_state
        )
        normalize_physical_state(
            state=snapshot,
            dry_depth=wetting.dry_depth,
            negative_depth_tolerance=(
                wetting.negative_depth_tolerance
            ),
            cell_area=cell_area,
            label="interpolated history snapshot",
        )

        snapshot_times.append(
            min(
                next_snapshot_time,
                simulation_end_time,
            )
        )
        snapshot_states.append(
            snapshot.copy()
        )
        next_snapshot_time += (
            history_interval
        )

    return next_snapshot_time


def run_simulation(
    configuration: SimulationConfig,
    domain: DomainData | None = None,
    record_history: bool | None = None,
    restart_state: CheckpointState | None = None,
    checkpoint_callback: CheckpointCallback | None = None,
) -> SimulationResult:
    """Run or restart the Part 4 wetting-and-drying calculation."""
    domain_config = configuration.domain
    geometry = configuration.geometry
    flow = configuration.flow
    roughness = configuration.roughness
    wetting = configuration.wetting_drying
    numerics = configuration.numerics
    output = configuration.output
    checkpoint = configuration.checkpoint

    if domain is None:
        domain = build_domain(
            configuration
        )

    if record_history is None:
        record_history = (
            output.save_history
        )

    state_shape = (
        3,
        domain_config.ny,
        domain_config.nx,
    )
    U = np.zeros(
        (
            3,
            domain_config.ny + 2,
            domain_config.nx + 2,
        ),
        dtype=float,
    )
    cell_area = domain.dx * domain.dy

    history_names = (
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
        "residual_times",
        "residual_h",
        "residual_hu",
        "residual_hv",
        "discharge_imbalance",
    )

    histories: dict[str, list[float]] = {
        name: []
        for name in history_names
    }
    snapshot_times: list[float] = []
    snapshot_states: list[np.ndarray] = []

    if restart_state is None:
        U[:, 1:-1, 1:-1] = (
            initial_physical_state(
                configuration,
                domain,
            )
        )
        apply_boundary_conditions(
            U,
            domain.bed_with_ghosts,
            configuration,
        )
        check_physical_state(
            U,
            "initial condition",
            wetting.dry_depth,
            wetting.negative_depth_tolerance,
        )

        initial_state = U[
            :,
            1:-1,
            1:-1,
        ].copy()
        initial_values = compute_diagnostics(
            U,
            domain.dx,
            domain.dy,
            wetting.dry_depth,
            wetting.velocity_depth,
        )
        initial_volume = initial_values["volume"]
        cumulative_boundary_volume = 0.0
        cumulative_normalization_volume = 0.0
        simulation_time = 0.0
        step = 0
        last_dt = 0.0
        last_q_out = 0.0
        (
            last_wetted_inflow_width,
            last_nominal_q_in,
        ) = inflow_wetting_diagnostics(
            U,
            configuration,
            domain.dy,
        )
        last_q_in = last_nominal_q_in

        initial_records = {
            "diagnostic_times": 0.0,
            "time_steps": 0.0,
            "minimum_depths": initial_values["h_min"],
            "minimum_positive_depths": (
                initial_values["h_min_positive"]
            ),
            "maximum_depths": initial_values["h_max"],
            "maximum_speeds": initial_values["speed_max"],
            "mean_depths": initial_values["mean_h"],
            "mean_downstream_velocities": (
                initial_values["mean_u"]
            ),
            "inflow_discharges": last_q_in,
            "nominal_inflow_discharges": last_nominal_q_in,
            "outflow_discharges": last_q_out,
            "wetted_inflow_widths": last_wetted_inflow_width,
            "total_volumes": initial_volume,
            "mass_residuals": 0.0,
            "normalization_volume_corrections": 0.0,
            "wet_cell_counts": initial_values["wet_count"],
            "dry_cell_counts": initial_values["dry_count"],
            "wet_fractions": initial_values["wet_fraction"],
        }
        for name, value in initial_records.items():
            histories[name].append(
                float(value)
            )

        if record_history:
            snapshot_times.append(
                0.0
            )
            snapshot_states.append(
                initial_state.copy()
            )
            next_history_time = (
                output.history_interval
            )
        else:
            next_history_time = float(
                "inf"
            )

        next_checkpoint_time = (
            checkpoint.interval
            if checkpoint.enabled
            else float("inf")
        )

    else:
        if restart_state.physical_state.shape != state_shape:
            raise ValueError(
                "Restart physical_state has shape "
                f"{restart_state.physical_state.shape}; expected "
                f"{state_shape}."
            )

        U[:, 1:-1, 1:-1] = (
            restart_state.physical_state
        )
        apply_boundary_conditions(
            U,
            domain.bed_with_ghosts,
            configuration,
        )
        check_physical_state(
            U,
            "restart state",
            wetting.dry_depth,
            wetting.negative_depth_tolerance,
        )

        initial_state = (
            restart_state.initial_state.copy()
        )
        initial_volume = float(
            restart_state.initial_volume
        )
        cumulative_boundary_volume = float(
            restart_state.cumulative_boundary_volume
        )
        cumulative_normalization_volume = float(
            restart_state.cumulative_normalization_volume
        )
        simulation_time = float(
            restart_state.simulation_time
        )
        step = int(
            restart_state.completed_steps
        )
        last_dt = float(
            restart_state.last_dt
        )
        last_q_in = float(
            restart_state.last_q_in
        )
        last_nominal_q_in = float(
            restart_state.last_nominal_q_in
        )
        last_q_out = float(
            restart_state.last_q_out
        )
        last_wetted_inflow_width = float(
            restart_state.last_wetted_inflow_width
        )

        for name in history_names:
            histories[name] = (
                np.asarray(
                    getattr(
                        restart_state,
                        name,
                    ),
                    dtype=float,
                ).tolist()
            )

        snapshot_times = (
            restart_state.snapshot_times.tolist()
        )
        snapshot_states = [
            state.copy()
            for state in restart_state.snapshot_states
        ]

        if record_history:
            same_schedule = (
                restart_state.history_enabled
                and np.isclose(
                    restart_state.history_interval,
                    output.history_interval,
                    rtol=1.0e-12,
                    atol=0.0,
                )
            )
            next_history_time = (
                float(
                    restart_state.next_history_time
                )
                if same_schedule
                else _next_scheduled_time(
                    simulation_time,
                    output.history_interval,
                )
            )
        else:
            next_history_time = float(
                "inf"
            )

        same_checkpoint_schedule = np.isclose(
            restart_state.checkpoint_interval,
            checkpoint.interval,
            rtol=1.0e-12,
            atol=0.0,
        )
        if checkpoint.enabled:
            next_checkpoint_time = (
                float(
                    restart_state.next_checkpoint_time
                )
                if same_checkpoint_schedule
                else _next_scheduled_time(
                    simulation_time,
                    checkpoint.interval,
                )
            )
        else:
            next_checkpoint_time = float(
                "inf"
            )

    def capture_checkpoint_state() -> CheckpointState:
        """Capture the latest accepted state."""
        values = {
            name: np.asarray(
                histories[name],
                dtype=float,
            )
            for name in history_names
        }

        return CheckpointState(
            physical_state=U[
                :,
                1:-1,
                1:-1,
            ].copy(),
            simulation_time=float(simulation_time),
            completed_steps=int(step),
            initial_state=initial_state.copy(),
            initial_volume=float(initial_volume),
            cumulative_boundary_volume=float(
                cumulative_boundary_volume
            ),
            cumulative_normalization_volume=float(
                cumulative_normalization_volume
            ),
            last_dt=float(last_dt),
            last_q_in=float(last_q_in),
            last_nominal_q_in=float(
                last_nominal_q_in
            ),
            last_q_out=float(last_q_out),
            last_wetted_inflow_width=float(
                last_wetted_inflow_width
            ),
            snapshot_times=np.asarray(
                snapshot_times,
                dtype=float,
            ),
            snapshot_states=_snapshot_array(
                snapshot_states,
                domain_config.ny,
                domain_config.nx,
            ),
            history_enabled=bool(record_history),
            history_interval=float(
                output.history_interval
            ),
            next_history_time=float(
                next_history_time
            ),
            checkpoint_interval=float(
                checkpoint.interval
            ),
            next_checkpoint_time=float(
                next_checkpoint_time
            ),
            **values,
        )

    print(
        "Part 4 conservative wetting-and-drying "
        "trapezoidal shallow-water solver"
    )
    print(
        f"Grid: {domain_config.nx} x {domain_config.ny}, "
        f"dx={domain.dx:.6f} m, dy={domain.dy:.6f} m"
    )
    print(
        "Geometry: "
        f"width={domain_config.width:.6f} m, "
        f"bottom={geometry.bottom_width:.6f} m, "
        f"bank height={geometry.bank_height:.6f} m, "
        f"slope={domain.side_slope:.6f}H:1V"
    )
    print(
        "Wet/dry controls: "
        f"h_dry={wetting.dry_depth:.3e} m, "
        f"h_velocity={wetting.velocity_depth:.3e} m, "
        f"negative tolerance="
        f"{wetting.negative_depth_tolerance:.3e} m"
    )
    print(
        f"Flow mode: {flow.mode}"
    )
    print(
        f"Base Manning n: "
        f"{roughness.base_manning_n:.6f}"
    )
    print(
        f"Roughness regions: "
        f"{len(roughness.regions)}"
    )
    print(
        "Initial/restart inlet wetted width: "
        f"{last_wetted_inflow_width:.6f} m"
    )
    print(
        "Initial/restart nominal inlet discharge: "
        f"{last_nominal_q_in:.8f} m^3/s"
    )

    start_clock = wall_time.perf_counter()

    try:
        while (
            simulation_time
            < numerics.simulation_end_time
            and step < numerics.maximum_steps
        ):
            apply_boundary_conditions(
                U,
                domain.bed_with_ghosts,
                configuration,
            )
            dt = min(
                calculate_cfl_timestep(
                    U=U,
                    dx=domain.dx,
                    dy=domain.dy,
                    gravity=flow.gravity,
                    dry_depth=wetting.dry_depth,
                    velocity_depth=(
                        wetting.velocity_depth
                    ),
                    cfl=numerics.cfl,
                ),
                numerics.simulation_end_time
                - simulation_time,
            )

            previous_time = simulation_time
            old_state = U[
                :,
                1:-1,
                1:-1,
            ].copy()

            (
                U,
                last_q_in,
                last_q_out,
                step_normalization_correction,
            ) = advance_ssp_rk2(
                U=U,
                dt=dt,
                domain=domain,
                configuration=configuration,
            )

            simulation_time += dt
            step += 1
            last_dt = dt

            cumulative_boundary_volume += (
                dt
                * (
                    last_q_in
                    - last_q_out
                )
            )
            cumulative_normalization_volume += (
                step_normalization_correction
            )

            (
                last_wetted_inflow_width,
                last_nominal_q_in,
            ) = inflow_wetting_diagnostics(
                U,
                configuration,
                domain.dy,
            )

            values = compute_diagnostics(
                U,
                domain.dx,
                domain.dy,
                wetting.dry_depth,
                wetting.velocity_depth,
            )
            mass_residual = (
                values["volume"]
                - initial_volume
                - cumulative_boundary_volume
                - cumulative_normalization_volume
            )

            new_state = U[
                :,
                1:-1,
                1:-1,
            ]
            state_residuals = np.max(
                np.abs(
                    new_state - old_state
                ),
                axis=(1, 2),
            ) / dt

            diagnostic_values = {
                "diagnostic_times": simulation_time,
                "time_steps": dt,
                "minimum_depths": values["h_min"],
                "minimum_positive_depths": (
                    values["h_min_positive"]
                ),
                "maximum_depths": values["h_max"],
                "maximum_speeds": values["speed_max"],
                "mean_depths": values["mean_h"],
                "mean_downstream_velocities": (
                    values["mean_u"]
                ),
                "inflow_discharges": last_q_in,
                "nominal_inflow_discharges": (
                    last_nominal_q_in
                ),
                "outflow_discharges": last_q_out,
                "wetted_inflow_widths": (
                    last_wetted_inflow_width
                ),
                "total_volumes": values["volume"],
                "mass_residuals": mass_residual,
                "normalization_volume_corrections": (
                    cumulative_normalization_volume
                ),
                "wet_cell_counts": values["wet_count"],
                "dry_cell_counts": values["dry_count"],
                "wet_fractions": values["wet_fraction"],
            }
            for name, value in diagnostic_values.items():
                histories[name].append(
                    float(value)
                )

            store_residual = (
                step == 1
                or step % numerics.print_every == 0
                or simulation_time
                >= numerics.simulation_end_time
            )

            if store_residual:
                histories["residual_times"].append(
                    simulation_time
                )
                histories["residual_h"].append(
                    float(state_residuals[0])
                )
                histories["residual_hu"].append(
                    float(state_residuals[1])
                )
                histories["residual_hv"].append(
                    float(state_residuals[2])
                )
                histories["discharge_imbalance"].append(
                    abs(
                        last_q_in
                        - last_q_out
                    )
                )

                print_diagnostic_line(
                    step=step,
                    simulation_time=simulation_time,
                    dt=dt,
                    values=values,
                    q_in=last_q_in,
                    nominal_q_in=last_nominal_q_in,
                    q_out=last_q_out,
                    wetted_inflow_width=(
                        last_wetted_inflow_width
                    ),
                    residual=mass_residual,
                    normalization_correction=(
                        cumulative_normalization_volume
                    ),
                )

            if record_history:
                next_history_time = (
                    _record_interpolated_snapshots(
                        previous_state=old_state,
                        current_state=new_state,
                        previous_time=previous_time,
                        current_time=simulation_time,
                        next_snapshot_time=(
                            next_history_time
                        ),
                        history_interval=(
                            output.history_interval
                        ),
                        simulation_end_time=(
                            numerics.simulation_end_time
                        ),
                        snapshot_times=snapshot_times,
                        snapshot_states=snapshot_states,
                        configuration=configuration,
                        cell_area=cell_area,
                    )
                )

            if (
                checkpoint.enabled
                and checkpoint_callback is not None
            ):
                tolerance = (
                    10.0
                    * np.finfo(float).eps
                    * max(
                        1.0,
                        simulation_time,
                        checkpoint.interval,
                    )
                )
                if (
                    simulation_time + tolerance
                    >= next_checkpoint_time
                ):
                    while (
                        next_checkpoint_time
                        <= simulation_time + tolerance
                    ):
                        next_checkpoint_time += (
                            checkpoint.interval
                        )

                    checkpoint_callback(
                        capture_checkpoint_state()
                    )

    except KeyboardInterrupt as error:
        raise SimulationInterrupted(
            capture_checkpoint_state()
        ) from error

    runtime = (
        wall_time.perf_counter()
        - start_clock
    )

    if (
        step >= numerics.maximum_steps
        and simulation_time
        < numerics.simulation_end_time
    ):
        raise RuntimeError(
            "Reached maximum_steps="
            f"{numerics.maximum_steps} before simulation_end_time."
        )

    final_state = U[
        :,
        1:-1,
        1:-1,
    ].copy()
    final_values = compute_diagnostics(
        U,
        domain.dx,
        domain.dy,
        wetting.dry_depth,
        wetting.velocity_depth,
    )
    maximum_state_changes = np.max(
        np.abs(
            final_state - initial_state
        ),
        axis=(1, 2),
    )
    final_mass_residual = (
        final_values["volume"]
        - initial_volume
        - cumulative_boundary_volume
        - cumulative_normalization_volume
    )

    if record_history:
        tolerance = (
            10.0
            * np.finfo(float).eps
            * max(
                1.0,
                simulation_time,
            )
        )
        if (
            not snapshot_times
            or abs(
                snapshot_times[-1]
                - simulation_time
            ) > tolerance
        ):
            snapshot_times.append(
                simulation_time
            )
            snapshot_states.append(
                final_state.copy()
            )

    print("\nFinal wet/dry summary")
    print(
        f"Completed steps: {step}"
    )
    print(
        f"Wall-clock runtime: {runtime:.3f} s"
    )
    print(
        f"Wet cells: {int(final_values['wet_count'])}"
    )
    print(
        f"Dry cells: {int(final_values['dry_count'])}"
    )
    print(
        "Wet fraction: "
        f"{final_values['wet_fraction']:.10f}"
    )
    print(
        "Minimum positive wet depth: "
        f"{final_values['h_min_positive']:.10e} m"
    )
    print(
        "Maximum depth: "
        f"{final_values['h_max']:.10f} m"
    )
    print(
        "Maximum velocity magnitude: "
        f"{final_values['speed_max']:.10f} m/s"
    )
    print(
        "Mean wet-cell downstream velocity: "
        f"{final_values['mean_u']:.10f} m/s"
    )
    print(
        "Final inlet wetted width: "
        f"{last_wetted_inflow_width:.10f} m"
    )
    print(
        "Final nominal inflow discharge: "
        f"{last_nominal_q_in:.10f} m^3/s"
    )
    print(
        "Final numerical inflow discharge: "
        f"{last_q_in:.10f} m^3/s"
    )
    print(
        "Final numerical outflow discharge: "
        f"{last_q_out:.10f} m^3/s"
    )
    print(
        "Final total water volume: "
        f"{final_values['volume']:.10f} m^3"
    )
    print(
        "Cumulative dry-state volume correction: "
        f"{cumulative_normalization_volume:+.10e} m^3"
    )
    print(
        "Corrected cumulative mass residual: "
        f"{final_mass_residual:+.10e} m^3"
    )
    print(
        "Maximum absolute state changes: "
        f"h={maximum_state_changes[0]:.6e}, "
        f"hu={maximum_state_changes[1]:.6e}, "
        f"hv={maximum_state_changes[2]:.6e}"
    )

    if flow.mode == "still_water":
        wet = (
            final_state[0]
            > wetting.dry_depth
        )
        eta = (
            final_state[0]
            + domain.bed
        )
        _, final_u, final_v = (
            conservative_to_primitive(
                final_state,
                wetting.dry_depth,
                wetting.velocity_depth,
            )
        )

        if np.any(wet):
            eta_range = float(
                np.max(eta[wet])
                - np.min(eta[wet])
            )
        else:
            eta_range = 0.0

        print(
            "Wet-cell water-surface elevation range: "
            f"{eta_range:.10e} m"
        )
        print(
            "Maximum |u|: "
            f"{float(np.max(np.abs(final_u))):.10e} m/s"
        )
        print(
            "Maximum |v|: "
            f"{float(np.max(np.abs(final_v))):.10e} m/s"
        )

    arrays = {
        name: np.asarray(
            histories[name],
            dtype=float,
        )
        for name in history_names
    }

    return SimulationResult(
        domain=domain,
        final_state=final_state,
        final_time=float(simulation_time),
        completed_steps=int(step),
        wall_clock_runtime=float(runtime),
        snapshot_times=np.asarray(
            snapshot_times,
            dtype=float,
        ),
        snapshot_states=_snapshot_array(
            snapshot_states,
            domain_config.ny,
            domain_config.nx,
        ),
        maximum_state_changes=(
            maximum_state_changes
        ),
        cumulative_boundary_volume=float(
            cumulative_boundary_volume
        ),
        cumulative_normalization_volume=float(
            cumulative_normalization_volume
        ),
        **arrays,
    )