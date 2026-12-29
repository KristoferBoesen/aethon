"""
Exhaustive sweep over canister radius and waste loading.

Every design is evaluated for every geology and cooling technology; nothing is
filtered or ranked.  The passive milestones depend on geology but not on
technology, and ``t_encap`` the reverse, so the two are swept separately and
joined.  That keeps the transient solves to ``grid x technologies``.
"""

from contextlib import nullcontext
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from aethon import console
from aethon.design.archetypes import select_archetypes
from aethon.design.objectives import evaluate_encapsulation, evaluate_passive


def build_grid(
    cfg: dict[str, Any],
    radii: np.ndarray | None = None,
    loadings_pct: list[float] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """
    Radius [m] and loading [wt%] grids, from config where not given.

    Radii are log-spaced because the thermal behaviour changes fastest when the
    canister is small.
    """
    if radii is None:
        radii = np.geomspace(cfg["radii_min"], cfg["radii_max"], cfg["radii_steps"])
    if loadings_pct is None:
        loadings_pct = resolve_loadings(cfg)
    return np.asarray(radii, dtype=float), [float(x) for x in loadings_pct]


def resolve_loadings(cfg: dict[str, Any]) -> list[float]:
    """Loading grid [wt%]: an explicit ``loadings_pct`` list, else the range."""
    loadings = cfg.get("loadings_pct") or np.linspace(
        cfg["loadings_min"], cfg["loadings_max"], cfg["loadings_steps"],
    )
    return [float(x) for x in loadings]


def resolve_selection(
    cfg: dict[str, Any],
    repositories: list[str] | None = None,
    archetype_names: list[str] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """
    The geologies (name -> surface limit) and cooling technologies to compare.

    Each falls back to the config's selection list, then to everything defined.
    """
    archetypes = select_archetypes(cfg, archetype_names)

    available = cfg["surface_limits_C"]
    source = "--repo"
    if not repositories:
        repositories = cfg.get("geology_names")
        source = "the config's 'geologies' list"
    if not repositories:
        return dict(available), archetypes

    unknown = [r for r in repositories if r not in available]
    if unknown:
        raise ValueError(
            f"Unknown repository geology in {source}: {', '.join(unknown)}. "
            f"Available: {', '.join(available)}"
        )
    return {r: available[r] for r in repositories}, archetypes


def sweep_passive(
    cfg: dict[str, Any],
    repositories: dict[str, float],
    radii: np.ndarray,
    loadings_pct: list[float],
) -> pd.DataFrame:
    """Fleet size and passive milestones, one row per (geology, radius, loading)."""
    rows = []
    for (geology, limit_C), R, loading in product(
        repositories.items(), map(float, radii), loadings_pct,
    ):
        rows.append({
            **evaluate_passive(R, loading, limit_C, cfg),
            "Geology": geology,
            "Radius_m": R,
            "Loading_Pct": loading,
        })
    return pd.DataFrame(rows)


def sweep_encapsulation(
    cfg: dict[str, Any],
    archetypes: dict[str, dict[str, Any]],
    radii: np.ndarray,
    loadings_pct: list[float],
    t_coolers_off: dict[tuple[float, float], float],
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Encapsulation times, one row per (technology, radius, loading).

    This is the expensive pass.  *t_coolers_off* maps (radius, loading) to the
    milestone already found by :func:`sweep_passive`.
    """
    total = len(archetypes) * len(radii) * len(loadings_pct)
    progress = (
        console.progress_bar("Solving encapsulation gate", total)
        if verbose else nullcontext(lambda: None)
    )

    rows = []
    with progress as advance:
        for (name, archetype), R, loading in product(
            archetypes.items(), map(float, radii), loadings_pct,
        ):
            rows.append({
                **evaluate_encapsulation(
                    R, loading, archetype, cfg, t_coolers_off[R, loading],
                ),
                "Archetype": name,
                "Radius_m": R,
                "Loading_Pct": loading,
                "h_active": float(archetype["h"]),
                "T_ambient_active_C": float(archetype["ambient_C"]),
            })
            advance()
    return pd.DataFrame(rows)


def run_exploration(
    cfg: dict[str, Any],
    repositories: list[str] | None = None,
    archetype_names: list[str] | None = None,
    radii: np.ndarray | None = None,
    loadings_pct: list[float] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Sweep the design space.

    Arguments left as ``None`` come from *cfg*.  Returns one row per (geology,
    technology, radius, loading), infeasible designs included.  *verbose* shows
    a progress bar.
    """
    repos, archetypes = resolve_selection(cfg, repositories, archetype_names)

    if cfg.get("total_waste_mass_kg") is None:
        raise ValueError(
            "No total waste mass available. Set campaign.total_waste_mass_kg "
            "in the config or pass --total-mass."
        )

    radii, loadings_pct = build_grid(cfg, radii, loadings_pct)

    passive = sweep_passive(cfg, repos, radii, loadings_pct)
    designs = zip(passive["Radius_m"], passive["Loading_Pct"])
    t_coolers_off = dict(zip(designs, passive["t_coolers_off_yr"]))
    encap = sweep_encapsulation(
        cfg, archetypes, radii, loadings_pct, t_coolers_off, verbose,
    )

    full = passive.merge(encap, on=["Radius_m", "Loading_Pct"], how="left")
    full["Material"] = cfg["waste_form_name"]
    full["h_passive"] = cfg["passive_h"]
    full["T_ambient_passive_C"] = cfg["passive_ambient_C"]
    full["Facility_Duty_W"] = full["Q_per_canister_W"] * full["N_canisters"]

    return full.sort_values(
        ["Geology", "Archetype", "Radius_m", "Loading_Pct"], ignore_index=True,
    )
