"""
Exact results for named designs.

Candidates are listed in the config and need not lie on the swept grid:

.. code-block:: yaml

   candidates:
     - {name: A, radius_m: 0.080, loading_pct: 15}
"""

from typing import Any

import numpy as np
import pandas as pd

from aethon.analysis.pipeline import find_min_h_active
from aethon.design.objectives import evaluate_encapsulation, evaluate_passive

_REQUIRED = ("radius_m", "loading_pct")

_COLUMNS = [
    "Name", "Radius_m", "Loading_Pct", "Material", "Geology", "Archetype",
    "N_canisters", "t_encap_yr", "t_coolers_off_yr", "t_active_yr", "t_geo_yr",
    "Feasible", "Binding_At_Geo", "T_peak_centreline_C", "T_peak_surface_C",
    "Q_per_canister_W", "Facility_Duty_W", "Min_H_Active", "h_active",
    "T_ambient_active_C", "h_passive", "T_ambient_passive_C",
]


def _parse_candidate(index: int, entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(
            f"Candidate {index} is not a mapping. Each entry needs "
            "'radius_m' and 'loading_pct', e.g. "
            "{name: A, radius_m: 0.08, loading_pct: 15}"
        )

    label = entry.get("name", index)
    missing = [k for k in _REQUIRED if entry.get(k) is None]
    if missing:
        raise ValueError(f"Candidate {label} is missing {', '.join(missing)}.")

    radius = float(entry["radius_m"])
    loading = float(entry["loading_pct"])
    if radius <= 0.0:
        raise ValueError(
            f"Candidate {label}: radius_m must be positive, got {radius:g}."
        )
    if not 0.0 < loading < 100.0:
        raise ValueError(
            f"Candidate {label}: loading_pct must be between 0 and 100, "
            f"got {loading:g}."
        )

    return {
        "name": str(entry.get("name", f"C{index}")),
        "radius_m": radius,
        "loading_pct": loading,
    }


def parse_candidates(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Read and validate the config's ``candidates`` block, if any."""
    return [
        _parse_candidate(i, entry)
        for i, entry in enumerate(cfg.get("candidates") or [], start=1)
    ]


def _min_h(R, loading_pct, archetype, encap, cfg) -> float:
    """HTC the design would need, or ``nan`` if infeasible or unsolvable."""
    if not encap["Feasible"]:
        return np.nan
    try:
        return find_min_h_active(
            R, loading_pct / 100.0, cfg, archetype["ambient_C"], encap["t_encap_yr"],
        )
    except (ValueError, RuntimeError):
        return np.nan


def evaluate_candidates(
    cfg: dict[str, Any],
    repositories: dict[str, float],
    archetypes: dict[str, dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """
    One row per (candidate, geology, technology), or an empty frame.

    *repositories* maps geology name to surface limit [°C].  *candidates*
    defaults to those in *cfg*.
    """
    if candidates is None:
        candidates = parse_candidates(cfg)
    if not candidates:
        return pd.DataFrame()

    rows = []

    for cand in candidates:
        R, loading_pct = cand["radius_m"], cand["loading_pct"]
        for geology, surface_limit_C in repositories.items():
            passive = evaluate_passive(R, loading_pct, surface_limit_C, cfg)
            for arch_name, archetype in archetypes.items():
                encap = evaluate_encapsulation(
                    R, loading_pct, archetype, cfg, passive["t_coolers_off_yr"],
                )
                rows.append({
                    **passive,
                    **encap,
                    "Name": cand["name"],
                    "Radius_m": R,
                    "Loading_Pct": loading_pct,
                    "Material": cfg["waste_form_name"],
                    "Geology": geology,
                    "Archetype": arch_name,
                    "Facility_Duty_W": encap["Q_per_canister_W"] * passive["N_canisters"],
                    "Min_H_Active": _min_h(R, loading_pct, archetype, encap, cfg),
                    "h_active": float(archetype["h"]),
                    "T_ambient_active_C": float(archetype["ambient_C"]),
                    "h_passive": cfg["passive_h"],
                    "T_ambient_passive_C": cfg["passive_ambient_C"],
                })

    return pd.DataFrame(rows, columns=_COLUMNS)
