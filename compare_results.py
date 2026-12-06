from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


PHYSICAL_METRICS = (
    ("total_volumes", "domain volume [m^3]"),
    ("wet_fractions", "wet-cell fraction [-]"),
    ("maximum_depths", "maximum depth [m]"),
    ("maximum_speeds", "maximum speed [m/s]"),
    ("inflow_discharges", "inflow discharge [m^3/s]"),
    ("outflow_discharges", "outflow discharge [m^3/s]"),
)

DIAGNOSTIC_METRICS = (
    ("discharge_imbalance", "discharge imbalance [m^3/s]"),
    ("mass_residuals", "corrected mass residual [m^3]"),
    ("residual_h", "depth residual [m/s]"),
    ("residual_hu", "x-momentum residual [m^2/s^2]"),
    ("residual_hv", "y-momentum residual [m^2/s^2]"),
    ("time_steps", "final timestep [s]"),
)


def scalar(archive: np.lib.npyio.NpzFile, name: str) -> float:
    return float(np.asarray(archive[name]).reshape(-1)[-1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two Part 4 results at their final times."
    )
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    arguments = parser.parse_args()

    with np.load(arguments.first, allow_pickle=False) as first, np.load(
        arguments.second, allow_pickle=False
    ) as second:
        first_time = scalar(first, "final_time")
        second_time = scalar(second, "final_time")

        print(f"First:  {arguments.first}")
        print(
            f"  grid={int(first['nx'])} x {int(first['ny'])}, "
            f"CFL={float(first['cfl']):.6g}, "
            f"t={first_time:.6f} s, "
            f"steps={int(first['completed_steps'])}"
        )

        print(f"Second: {arguments.second}")
        print(
            f"  grid={int(second['nx'])} x {int(second['ny'])}, "
            f"CFL={float(second['cfl']):.6g}, "
            f"t={second_time:.6f} s, "
            f"steps={int(second['completed_steps'])}"
        )

        if not np.isclose(first_time, second_time):
            print(
                "\nWARNING: final physical times differ. "
                "This is not a controlled sensitivity comparison."
            )

        print("\nPhysical-result differences")
        for key, label in PHYSICAL_METRICS:
            a = scalar(first, key)
            b = scalar(second, key)
            difference = b - a
            scale = max(abs(a), abs(b), np.finfo(float).tiny)
            relative = 100.0 * abs(difference) / scale

            print(
                f"{label:34s} "
                f"{a:+.10e}  {b:+.10e}  "
                f"delta={difference:+.3e}  "
                f"relative={relative:.6f}%"
            )

        print("\nConvergence and conservation diagnostics")
        for key, label in DIAGNOSTIC_METRICS:
            a = scalar(first, key)
            b = scalar(second, key)
            print(
                f"{label:34s} "
                f"{a:+.10e}  {b:+.10e}  "
                f"delta={b - a:+.3e}"
            )


if __name__ == "__main__":
    main()