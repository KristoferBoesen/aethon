"""
Evaluation of a single canister design.

:func:`evaluate_passive` is analytic and varies with geology.
:func:`evaluate_encapsulation` needs repeated transient solves and varies with
cooling technology.
"""

from typing import Any

import numpy as np

from aethon.analysis.pipeline import (
    find_min_encap_years,
    find_total_decay_years,
    passive_heat_limits,
    peak_temperatures,
)
from aethon.design.canister import canister_count, heat_output_per_canister


def evaluate_passive(
    R: float, loading_pct: float, surface_limit_C: float, cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fleet size, the two passive milestones, and which limit sets ``t_geo``."""
    frac = loading_pct / 100.0
    Q_centre, Q_surface = passive_heat_limits(R, surface_limit_C, cfg)

    return {
        "N_canisters": canister_count(
            R, frac, cfg["waste_form"]["rho_base"],
            cfg["total_waste_mass_kg"], cfg["canister_aspect_ratio"],
        ),
        "t_coolers_off_yr": find_total_decay_years(R, frac, cfg, np.inf),
        "t_geo_yr": find_total_decay_years(R, frac, cfg, surface_limit_C),
        "Binding_At_Geo": "surface" if Q_surface <= Q_centre else "centre",
    }


def evaluate_encapsulation(
    R: float,
    loading_pct: float,
    archetype: dict[str, Any],
    cfg: dict[str, Any],
    t_coolers_off_yr: float,
) -> dict[str, Any]:
    """
    Earliest encapsulation under one cooling technology, and what follows from it.

    A design that cannot be sealed before the pre-encapsulation window closes is
    infeasible.
    """
    frac = loading_pct / 100.0
    t_encap = max(
        find_min_encap_years(R, frac, archetype, cfg), cfg["pre_encap_min_years"],
    )

    if t_encap > cfg["pre_encap_max_years"]:
        return {
            "t_encap_yr": np.inf,
            "t_active_yr": np.inf,
            "Feasible": False,
            "T_peak_centreline_C": np.nan,
            "T_peak_surface_C": np.nan,
            "Q_per_canister_W": np.nan,
        }

    T_centre_C, T_surface_C = peak_temperatures(
        R, frac, archetype["h"], archetype["ambient_C"], t_encap, cfg,
    )
    material = cfg["waste_form"]
    return {
        "t_encap_yr": t_encap,
        "t_active_yr": max(0.0, t_coolers_off_yr - t_encap),
        "Feasible": True,
        "T_peak_centreline_C": T_centre_C,
        "T_peak_surface_C": T_surface_C,
        "Q_per_canister_W": heat_output_per_canister(
            R, frac, material["rho_base"], material["decay"], t_encap,
            cfg["canister_aspect_ratio"],
        ),
    }
