"""Load and validate TOML controls for the Part 4 wet/dry solver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
import tomllib
from typing import Any


@dataclass(frozen=True)
class SimulationSettings:
    """Case identity used for output organization and restart checks."""

    name: str


@dataclass(frozen=True)
class DomainConfig:
    """Channel planform, grid, and longitudinal bed controls."""

    length: float
    width: float
    nx: int
    ny: int
    bed_slope: float
    bed_elevation_at_x0: float


@dataclass(frozen=True)
class GeometryConfig:
    """Symmetric trapezoidal cross-section controls."""

    bottom_width: float
    bank_height: float

    def bank_run(
        self,
        total_width: float,
    ) -> float:
        """Return the horizontal run of either sloping bank."""
        return 0.5 * (
            total_width - self.bottom_width
        )

    def side_slope(
        self,
        total_width: float,
    ) -> float:
        """Return the bank slope as horizontal-to-vertical."""
        return (
            self.bank_run(total_width)
            / self.bank_height
        )


@dataclass(frozen=True)
class FlowConfig:
    """Still-water or imposed-discharge controls."""

    mode: str
    gravity: float
    discharge_per_width: float
    initial_water_surface_elevation: float | None
    initial_centerline_depth: float | None
    downstream_centerline_depth: float | None


@dataclass(frozen=True)
class RoughnessRegionConfig:
    """One named rectangular Manning-roughness region."""

    name: str
    manning_n: float
    x_limits: tuple[float, float]
    y_limits: tuple[float, float]


@dataclass(frozen=True)
class RoughnessConfig:
    """Base roughness and ordered rectangular regions."""

    base_manning_n: float
    regions: tuple[RoughnessRegionConfig, ...]


@dataclass(frozen=True)
class WettingDryingConfig:
    """Dry-state and shallow-water numerical controls."""

    dry_depth: float
    velocity_depth: float
    negative_depth_tolerance: float


@dataclass(frozen=True)
class NumericsConfig:
    """Time-stepping and diagnostic controls."""

    cfl: float
    simulation_end_time: float
    maximum_steps: int
    print_every: int


@dataclass(frozen=True)
class OutputConfig:
    """Result-storage and post-processing controls."""

    directory: str
    show_summary: bool
    save_results: bool
    save_history: bool
    history_interval: float


@dataclass(frozen=True)
class CheckpointConfig:
    """Periodic and interruption-checkpoint controls."""

    enabled: bool
    interval: float
    keep_all: bool
    save_on_interrupt: bool


@dataclass(frozen=True)
class SimulationConfig:
    """Complete validated Part 4 solver configuration."""

    simulation: SimulationSettings
    domain: DomainConfig
    geometry: GeometryConfig
    flow: FlowConfig
    roughness: RoughnessConfig
    wetting_drying: WettingDryingConfig
    numerics: NumericsConfig
    output: OutputConfig
    checkpoint: CheckpointConfig


class ConfigurationError(ValueError):
    """Raised when a TOML configuration is missing or invalid."""


def _require_section(
    document: dict[str, Any],
    section_name: str,
) -> dict[str, Any]:
    """Return a required TOML table."""
    if section_name not in document:
        raise ConfigurationError(
            f"Missing required TOML section [{section_name}]."
        )

    section = document[section_name]

    if not isinstance(section, dict):
        raise ConfigurationError(
            f"TOML entry [{section_name}] must be a table."
        )

    return section


def _optional_section(
    document: dict[str, Any],
    section_name: str,
) -> dict[str, Any]:
    """Return an optional TOML table or an empty table."""
    if section_name not in document:
        return {}

    section = document[section_name]

    if not isinstance(section, dict):
        raise ConfigurationError(
            f"TOML entry [{section_name}] must be a table."
        )

    return section


def _require_value(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> Any:
    """Return a required value from a TOML table."""
    if key not in section:
        raise ConfigurationError(
            f"Missing required setting [{section_name}].{key}."
        )

    return section[key]


def _number(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> float:
    """Read a required finite number."""
    value = _require_value(
        section,
        section_name,
        key,
    )

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise ConfigurationError(
            f"[{section_name}].{key} must be a number."
        )

    converted = float(value)

    if not math.isfinite(converted):
        raise ConfigurationError(
            f"[{section_name}].{key} must be finite."
        )

    return converted


def _optional_number(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> float | None:
    """Read an optional finite number."""
    if key not in section:
        return None

    value = section[key]

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise ConfigurationError(
            f"[{section_name}].{key} must be a number."
        )

    converted = float(value)

    if not math.isfinite(converted):
        raise ConfigurationError(
            f"[{section_name}].{key} must be finite."
        )

    return converted


def _integer(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> int:
    """Read an integer without silently truncating a float."""
    value = _require_value(
        section,
        section_name,
        key,
    )

    if isinstance(value, bool) or not isinstance(
        value,
        int,
    ):
        raise ConfigurationError(
            f"[{section_name}].{key} must be an integer."
        )

    return value


def _boolean(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> bool:
    """Read a required Boolean setting."""
    value = _require_value(
        section,
        section_name,
        key,
    )

    if not isinstance(value, bool):
        raise ConfigurationError(
            f"[{section_name}].{key} must be true or false."
        )

    return value


def _string(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> str:
    """Read a required nonempty string."""
    value = _require_value(
        section,
        section_name,
        key,
    )

    if not isinstance(value, str):
        raise ConfigurationError(
            f"[{section_name}].{key} must be a string."
        )

    stripped = value.strip()

    if not stripped:
        raise ConfigurationError(
            f"[{section_name}].{key} cannot be empty."
        )

    return stripped


def _number_pair(
    section: dict[str, Any],
    section_name: str,
    key: str,
) -> tuple[float, float]:
    """Read a two-element numeric TOML array."""
    value = _require_value(
        section,
        section_name,
        key,
    )

    if not isinstance(value, list) or len(value) != 2:
        raise ConfigurationError(
            f"[{section_name}].{key} must be a "
            "two-element numeric array."
        )

    converted: list[float] = []

    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(
            item,
            (int, float),
        ):
            raise ConfigurationError(
                f"[{section_name}].{key}[{index}] "
                "must be a number."
            )

        numeric_item = float(item)

        if not math.isfinite(numeric_item):
            raise ConfigurationError(
                f"[{section_name}].{key}[{index}] "
                "must be finite."
            )

        converted.append(
            numeric_item
        )

    return converted[0], converted[1]


def _reject_unknown_keys(
    table: dict[str, Any],
    table_name: str,
    allowed_keys: set[str],
) -> None:
    """Reject unrecognized settings in a TOML table."""
    unknown_keys = sorted(
        set(table) - allowed_keys
    )

    if unknown_keys:
        raise ConfigurationError(
            f"Unknown setting(s) in [{table_name}]: "
            + ", ".join(unknown_keys)
        )


def _validated_case_name(
    simulation_table: dict[str, Any],
    configuration_path: Path,
) -> str:
    """Return a safe explicit case name or configuration-file stem."""
    _reject_unknown_keys(
        simulation_table,
        "simulation",
        {"name"},
    )

    raw_name = simulation_table.get(
        "name",
        "",
    )

    if not isinstance(raw_name, str):
        raise ConfigurationError(
            "[simulation].name must be a string when provided."
        )

    candidate = raw_name.strip()

    if not candidate:
        candidate = configuration_path.stem

    if candidate in {".", ".."}:
        raise ConfigurationError(
            "The simulation case name cannot be '.' or '..'."
        )

    if "/" in candidate or "\\" in candidate:
        raise ConfigurationError(
            "The simulation case name cannot contain path separators."
        )

    if re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*",
        candidate,
    ) is None:
        raise ConfigurationError(
            "The simulation case name may contain only letters, "
            "digits, periods, underscores, and hyphens, and must "
            "begin with a letter or digit."
        )

    return candidate


def _load_roughness_regions(
    roughness_table: dict[str, Any],
) -> tuple[RoughnessRegionConfig, ...]:
    """Load ordered rectangular roughness regions."""
    legacy_keys = {
        "case",
        "patch_manning_n",
        "patch_x_limits",
        "patch_y_limits",
    }
    supplied_legacy_keys = sorted(
        legacy_keys.intersection(
            roughness_table
        )
    )

    if supplied_legacy_keys:
        raise ConfigurationError(
            "The legacy single-patch roughness format is not "
            "supported. Replace "
            + ", ".join(supplied_legacy_keys)
            + " with one or more [[roughness.regions]] tables."
        )

    _reject_unknown_keys(
        roughness_table,
        "roughness",
        {
            "base_manning_n",
            "regions",
        },
    )

    if "regions" not in roughness_table:
        return ()

    raw_regions = roughness_table["regions"]

    if not isinstance(raw_regions, list):
        raise ConfigurationError(
            "[roughness].regions must be an array of tables "
            "created with [[roughness.regions]]."
        )

    regions: list[RoughnessRegionConfig] = []
    used_names: set[str] = set()

    for index, raw_region in enumerate(
        raw_regions
    ):
        table_name = (
            f"roughness.regions[{index}]"
        )

        if not isinstance(raw_region, dict):
            raise ConfigurationError(
                f"[{table_name}] must be a TOML table."
            )

        _reject_unknown_keys(
            raw_region,
            table_name,
            {
                "name",
                "manning_n",
                "x_limits",
                "y_limits",
            },
        )

        name = _string(
            raw_region,
            table_name,
            "name",
        )

        if name in used_names:
            raise ConfigurationError(
                "Roughness-region names must be unique; "
                f"{name!r} appears more than once."
            )

        used_names.add(
            name
        )

        regions.append(
            RoughnessRegionConfig(
                name=name,
                manning_n=_number(
                    raw_region,
                    table_name,
                    "manning_n",
                ),
                x_limits=_number_pair(
                    raw_region,
                    table_name,
                    "x_limits",
                ),
                y_limits=_number_pair(
                    raw_region,
                    table_name,
                    "y_limits",
                ),
            )
        )

    return tuple(
        regions
    )


def _validate_positive(
    value: float,
    setting_name: str,
) -> None:
    """Require a finite, strictly positive number."""
    if not math.isfinite(value) or value <= 0.0:
        raise ConfigurationError(
            f"{setting_name} must be finite and greater than "
            f"zero; received {value!r}."
        )


def _validate_nonnegative(
    value: float,
    setting_name: str,
) -> None:
    """Require a finite, nonnegative number."""
    if not math.isfinite(value) or value < 0.0:
        raise ConfigurationError(
            f"{setting_name} must be finite and nonnegative; "
            f"received {value!r}."
        )


def _validate_positive_integer(
    value: int,
    setting_name: str,
) -> None:
    """Require a strictly positive integer."""
    if value <= 0:
        raise ConfigurationError(
            f"{setting_name} must be a positive integer; "
            f"received {value!r}."
        )


def _validate_region_limits(
    limits: tuple[float, float],
    lower_domain_bound: float,
    upper_domain_bound: float,
    setting_name: str,
) -> None:
    """Require ordered finite limits within the domain."""
    lower_limit, upper_limit = limits

    if not (
        math.isfinite(lower_limit)
        and math.isfinite(upper_limit)
    ):
        raise ConfigurationError(
            f"{setting_name} must contain finite values; "
            f"received {limits!r}."
        )

    if lower_limit >= upper_limit:
        raise ConfigurationError(
            f"{setting_name} must be strictly ordered from "
            f"lower to upper; received {limits!r}."
        )

    if (
        lower_limit < lower_domain_bound
        or upper_limit > upper_domain_bound
    ):
        raise ConfigurationError(
            f"{setting_name}={limits!r} must lie within "
            f"[{lower_domain_bound}, {upper_domain_bound}]."
        )


def _validate_flow_mode(
    flow: FlowConfig,
    domain: DomainConfig,
    wetting_drying: WettingDryingConfig,
) -> None:
    """Validate mode-specific flow controls for wet/dry operation."""
    valid_modes = {
        "still_water",
        "discharge",
    }

    if flow.mode not in valid_modes:
        raise ConfigurationError(
            "[flow].mode must be either 'still_water' or "
            f"'discharge'; received {flow.mode!r}."
        )

    _validate_positive(
        flow.gravity,
        "[flow].gravity",
    )
    _validate_nonnegative(
        flow.discharge_per_width,
        "[flow].discharge_per_width",
    )

    if flow.mode == "still_water":
        if flow.discharge_per_width != 0.0:
            raise ConfigurationError(
                "[flow].discharge_per_width must be exactly 0.0 "
                "when [flow].mode is 'still_water'."
            )

        if flow.initial_water_surface_elevation is None:
            raise ConfigurationError(
                "[flow].initial_water_surface_elevation is "
                "required when [flow].mode is 'still_water'."
            )

        if flow.initial_centerline_depth is not None:
            raise ConfigurationError(
                "[flow].initial_centerline_depth must not be "
                "provided when [flow].mode is 'still_water'."
            )

        if flow.downstream_centerline_depth is not None:
            raise ConfigurationError(
                "[flow].downstream_centerline_depth must not be "
                "provided when [flow].mode is 'still_water'."
            )

        # The lowest continuous bed point is the downstream
        # centerline bed. Requiring eta above it ensures that the
        # initial condition contains at least some water.
        lowest_centerline_bed = (
            domain.bed_elevation_at_x0
            - domain.bed_slope
            * domain.length
        )
        maximum_centerline_depth = (
            flow.initial_water_surface_elevation
            - lowest_centerline_bed
        )

        if (
            maximum_centerline_depth
            <= wetting_drying.dry_depth
        ):
            raise ConfigurationError(
                "The still-water elevation does not submerge any "
                "part of the channel. Its maximum possible "
                "centerline depth would be "
                f"{maximum_centerline_depth:.6e} m, which must be "
                "greater than [wetting_drying].dry_depth="
                f"{wetting_drying.dry_depth:.6e} m."
            )

        return

    if flow.discharge_per_width <= 0.0:
        raise ConfigurationError(
            "[flow].discharge_per_width must be greater than zero "
            "when [flow].mode is 'discharge'."
        )

    if flow.initial_water_surface_elevation is not None:
        raise ConfigurationError(
            "[flow].initial_water_surface_elevation must not be "
            "provided when [flow].mode is 'discharge'."
        )

    if flow.initial_centerline_depth is None:
        raise ConfigurationError(
            "[flow].initial_centerline_depth is required when "
            "[flow].mode is 'discharge'."
        )

    if flow.downstream_centerline_depth is None:
        raise ConfigurationError(
            "[flow].downstream_centerline_depth is required when "
            "[flow].mode is 'discharge'."
        )

    if (
        flow.initial_centerline_depth
        <= wetting_drying.dry_depth
    ):
        raise ConfigurationError(
            "[flow].initial_centerline_depth must be greater than "
            "[wetting_drying].dry_depth so the inflow contains "
            "wet cells."
        )

    if (
        flow.downstream_centerline_depth
        <= wetting_drying.dry_depth
    ):
        raise ConfigurationError(
            "[flow].downstream_centerline_depth must be greater "
            "than [wetting_drying].dry_depth so the downstream "
            "boundary contains wet cells."
        )


def validate_configuration(
    configuration: SimulationConfig,
) -> None:
    """Validate all geometry, wet/dry, numerical, and output controls."""
    domain = configuration.domain
    geometry = configuration.geometry
    flow = configuration.flow
    roughness = configuration.roughness
    wetting_drying = configuration.wetting_drying
    numerics = configuration.numerics
    output = configuration.output
    checkpoint = configuration.checkpoint

    _validate_positive(
        domain.length,
        "[domain].length",
    )
    _validate_positive(
        domain.width,
        "[domain].width",
    )
    _validate_positive_integer(
        domain.nx,
        "[domain].nx",
    )
    _validate_positive_integer(
        domain.ny,
        "[domain].ny",
    )
    _validate_positive(
        domain.bed_slope,
        "[domain].bed_slope",
    )

    if not math.isfinite(
        domain.bed_elevation_at_x0
    ):
        raise ConfigurationError(
            "[domain].bed_elevation_at_x0 must be finite."
        )

    _validate_positive(
        geometry.bottom_width,
        "[geometry].bottom_width",
    )
    _validate_positive(
        geometry.bank_height,
        "[geometry].bank_height",
    )

    if geometry.bottom_width >= domain.width:
        raise ConfigurationError(
            "[geometry].bottom_width must be less than "
            "[domain].width so both trapezoidal banks have "
            "positive horizontal run."
        )

    bank_run = geometry.bank_run(
        domain.width
    )
    side_slope = geometry.side_slope(
        domain.width
    )

    _validate_positive(
        bank_run,
        "Computed trapezoidal bank run",
    )
    _validate_positive(
        side_slope,
        "Computed trapezoidal side slope",
    )

    _validate_positive(
        wetting_drying.dry_depth,
        "[wetting_drying].dry_depth",
    )
    _validate_positive(
        wetting_drying.velocity_depth,
        "[wetting_drying].velocity_depth",
    )
    _validate_positive(
        wetting_drying.negative_depth_tolerance,
        "[wetting_drying].negative_depth_tolerance",
    )

    if (
        wetting_drying.velocity_depth
        < wetting_drying.dry_depth
    ):
        raise ConfigurationError(
            "[wetting_drying].velocity_depth must be greater "
            "than or equal to [wetting_drying].dry_depth."
        )

    if (
        wetting_drying.negative_depth_tolerance
        >= wetting_drying.dry_depth
    ):
        raise ConfigurationError(
            "[wetting_drying].negative_depth_tolerance must be "
            "smaller than [wetting_drying].dry_depth."
        )

    _validate_flow_mode(
        flow,
        domain,
        wetting_drying,
    )

    _validate_positive(
        roughness.base_manning_n,
        "[roughness].base_manning_n",
    )

    used_region_names: set[str] = set()

    for index, region in enumerate(
        roughness.regions
    ):
        region_label = (
            f"[[roughness.regions]] entry {index}"
        )

        if not region.name.strip():
            raise ConfigurationError(
                f"{region_label} has an empty name."
            )

        if region.name in used_region_names:
            raise ConfigurationError(
                "Roughness-region names must be unique; "
                f"{region.name!r} appears more than once."
            )

        used_region_names.add(
            region.name
        )

        _validate_positive(
            region.manning_n,
            f"{region_label}.manning_n",
        )
        _validate_region_limits(
            region.x_limits,
            0.0,
            domain.length,
            f"{region_label}.x_limits",
        )
        _validate_region_limits(
            region.y_limits,
            0.0,
            domain.width,
            f"{region_label}.y_limits",
        )

    if not 0.0 < numerics.cfl < 1.0:
        raise ConfigurationError(
            "[numerics].cfl must be greater than zero and less "
            f"than one; received {numerics.cfl!r}."
        )

    _validate_positive(
        numerics.simulation_end_time,
        "[numerics].simulation_end_time",
    )
    _validate_positive_integer(
        numerics.maximum_steps,
        "[numerics].maximum_steps",
    )
    _validate_positive_integer(
        numerics.print_every,
        "[numerics].print_every",
    )

    if not output.directory.strip():
        raise ConfigurationError(
            "[output].directory cannot be empty."
        )

    if output.save_history:
        _validate_positive(
            output.history_interval,
            "[output].history_interval",
        )

    if checkpoint.enabled:
        _validate_positive(
            checkpoint.interval,
            "[checkpoint].interval",
        )


def load_configuration(
    configuration_path: str | Path,
) -> SimulationConfig:
    """Load and validate one Part 4 TOML configuration file."""
    path = Path(
        configuration_path
    ).expanduser()

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    try:
        with path.open("rb") as configuration_file:
            document = tomllib.load(
                configuration_file
            )
    except tomllib.TOMLDecodeError as error:
        raise ConfigurationError(
            f"Invalid TOML in {path}: {error}"
        ) from error

    if not isinstance(document, dict):
        raise ConfigurationError(
            "The TOML document must contain named tables."
        )

    allowed_sections = {
        "simulation",
        "domain",
        "geometry",
        "flow",
        "roughness",
        "wetting_drying",
        "numerics",
        "output",
        "checkpoint",
    }
    unknown_sections = sorted(
        set(document) - allowed_sections
    )

    if unknown_sections:
        raise ConfigurationError(
            "Unknown top-level TOML section(s): "
            + ", ".join(unknown_sections)
        )

    simulation_table = _optional_section(
        document,
        "simulation",
    )
    domain_table = _require_section(
        document,
        "domain",
    )
    geometry_table = _require_section(
        document,
        "geometry",
    )
    flow_table = _require_section(
        document,
        "flow",
    )
    roughness_table = _require_section(
        document,
        "roughness",
    )
    wetting_drying_table = _require_section(
        document,
        "wetting_drying",
    )
    numerics_table = _require_section(
        document,
        "numerics",
    )
    output_table = _require_section(
        document,
        "output",
    )
    checkpoint_table = _require_section(
        document,
        "checkpoint",
    )

    _reject_unknown_keys(
        domain_table,
        "domain",
        {
            "length",
            "width",
            "nx",
            "ny",
            "bed_slope",
            "bed_elevation_at_x0",
        },
    )
    _reject_unknown_keys(
        geometry_table,
        "geometry",
        {
            "bottom_width",
            "bank_height",
        },
    )
    _reject_unknown_keys(
        flow_table,
        "flow",
        {
            "mode",
            "gravity",
            "discharge_per_width",
            "initial_water_surface_elevation",
            "initial_centerline_depth",
            "downstream_centerline_depth",
        },
    )
    _reject_unknown_keys(
        wetting_drying_table,
        "wetting_drying",
        {
            "dry_depth",
            "velocity_depth",
            "negative_depth_tolerance",
        },
    )

    if "h_min" in numerics_table:
        raise ConfigurationError(
            "[numerics].h_min is a Part 3 setting and is not "
            "accepted by Part 4. Replace it with the separate "
            "[wetting_drying] controls dry_depth, velocity_depth, "
            "and negative_depth_tolerance."
        )

    _reject_unknown_keys(
        numerics_table,
        "numerics",
        {
            "cfl",
            "simulation_end_time",
            "maximum_steps",
            "print_every",
        },
    )
    _reject_unknown_keys(
        output_table,
        "output",
        {
            "directory",
            "show_summary",
            "save_results",
            "save_history",
            "history_interval",
        },
    )
    _reject_unknown_keys(
        checkpoint_table,
        "checkpoint",
        {
            "enabled",
            "interval",
            "keep_all",
            "save_on_interrupt",
        },
    )

    simulation = SimulationSettings(
        name=_validated_case_name(
            simulation_table,
            path,
        )
    )

    domain = DomainConfig(
        length=_number(
            domain_table,
            "domain",
            "length",
        ),
        width=_number(
            domain_table,
            "domain",
            "width",
        ),
        nx=_integer(
            domain_table,
            "domain",
            "nx",
        ),
        ny=_integer(
            domain_table,
            "domain",
            "ny",
        ),
        bed_slope=_number(
            domain_table,
            "domain",
            "bed_slope",
        ),
        bed_elevation_at_x0=_number(
            domain_table,
            "domain",
            "bed_elevation_at_x0",
        ),
    )

    geometry = GeometryConfig(
        bottom_width=_number(
            geometry_table,
            "geometry",
            "bottom_width",
        ),
        bank_height=_number(
            geometry_table,
            "geometry",
            "bank_height",
        ),
    )

    flow = FlowConfig(
        mode=_string(
            flow_table,
            "flow",
            "mode",
        ).lower(),
        gravity=_number(
            flow_table,
            "flow",
            "gravity",
        ),
        discharge_per_width=_number(
            flow_table,
            "flow",
            "discharge_per_width",
        ),
        initial_water_surface_elevation=(
            _optional_number(
                flow_table,
                "flow",
                "initial_water_surface_elevation",
            )
        ),
        initial_centerline_depth=(
            _optional_number(
                flow_table,
                "flow",
                "initial_centerline_depth",
            )
        ),
        downstream_centerline_depth=(
            _optional_number(
                flow_table,
                "flow",
                "downstream_centerline_depth",
            )
        ),
    )

    roughness = RoughnessConfig(
        base_manning_n=_number(
            roughness_table,
            "roughness",
            "base_manning_n",
        ),
        regions=_load_roughness_regions(
            roughness_table
        ),
    )

    wetting_drying = WettingDryingConfig(
        dry_depth=_number(
            wetting_drying_table,
            "wetting_drying",
            "dry_depth",
        ),
        velocity_depth=_number(
            wetting_drying_table,
            "wetting_drying",
            "velocity_depth",
        ),
        negative_depth_tolerance=_number(
            wetting_drying_table,
            "wetting_drying",
            "negative_depth_tolerance",
        ),
    )

    numerics = NumericsConfig(
        cfl=_number(
            numerics_table,
            "numerics",
            "cfl",
        ),
        simulation_end_time=_number(
            numerics_table,
            "numerics",
            "simulation_end_time",
        ),
        maximum_steps=_integer(
            numerics_table,
            "numerics",
            "maximum_steps",
        ),
        print_every=_integer(
            numerics_table,
            "numerics",
            "print_every",
        ),
    )

    output = OutputConfig(
        directory=_string(
            output_table,
            "output",
            "directory",
        ),
        show_summary=_boolean(
            output_table,
            "output",
            "show_summary",
        ),
        save_results=_boolean(
            output_table,
            "output",
            "save_results",
        ),
        save_history=_boolean(
            output_table,
            "output",
            "save_history",
        ),
        history_interval=_number(
            output_table,
            "output",
            "history_interval",
        ),
    )

    checkpoint = CheckpointConfig(
        enabled=_boolean(
            checkpoint_table,
            "checkpoint",
            "enabled",
        ),
        interval=_number(
            checkpoint_table,
            "checkpoint",
            "interval",
        ),
        keep_all=_boolean(
            checkpoint_table,
            "checkpoint",
            "keep_all",
        ),
        save_on_interrupt=_boolean(
            checkpoint_table,
            "checkpoint",
            "save_on_interrupt",
        ),
    )

    configuration = SimulationConfig(
        simulation=simulation,
        domain=domain,
        geometry=geometry,
        flow=flow,
        roughness=roughness,
        wetting_drying=wetting_drying,
        numerics=numerics,
        output=output,
        checkpoint=checkpoint,
    )

    validate_configuration(
        configuration
    )

    return configuration