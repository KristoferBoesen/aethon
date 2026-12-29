"""
Storage milestones, all in years from reactor shutdown.

``t_encap``
    Earliest the waste can be sealed and actively cooled.  Limited by the peak
    centreline temperature under the chosen cooling technology.

``t_coolers_off``
    Earliest the coolers can stop.  Limited by the steady-state centreline
    temperature under passive conditions; nothing touches the canister surface
    in the interim store, so the surface is unconstrained.

``t_geo``
    Earliest the repository will accept the canister.  Limited by both the
    centreline and, through the buffer material, the surface temperature.

Only ``t_encap`` needs the transient solver.  The other two invert the decay
curve against a closed-form steady-state limit.
"""

from typing import Any

import numpy as np
from scipy.optimize import brentq

from aethon.constants import (
    H_SEARCH_MAX,
    KELVIN_OFFSET,
    MIN_H_MARGIN_C,
    T_SEARCH_MAX_YEARS,
)
from aethon.physics.analytical import (
    allowable_heat_rate_components,
    effective_density,
)
from aethon.physics.fem_solver import WasteForm

_TIME_XTOL_YEARS = 1e-4


def _limit_K(limit_C: float, cfg: dict[str, Any]) -> float:
    return limit_C / cfg["safety_factor"] + KELVIN_OFFSET


def passive_heat_limits(
    R: float, surface_limit_C: float, cfg: dict[str, Any],
) -> tuple[float, float]:
    """Heat rates [W/m³] the (centreline, surface) limits allow passively."""
    return allowable_heat_rate_components(
        R=R,
        h=cfg["passive_h"],
        T_inf=cfg["passive_ambient_C"] + KELVIN_OFFSET,
        T_limit_center=_limit_K(cfg["centerline_limit_C"], cfg),
        T_limit_surface=_limit_K(surface_limit_C, cfg),
        k_func=cfg["waste_form"]["k"],
    )


def _peak_temperatures_K(
    R, loading_fraction, h, ambient_C, cooling_years, cfg,
) -> tuple[float, float]:
    material = cfg["waste_form"]
    sim = WasteForm(
        R=R,
        ambient_T=ambient_C + KELVIN_OFFSET,
        h_coeff=h,
        loading_fraction=loading_fraction,
        properties=material,
        cooling_years=cooling_years,
        effective_density=effective_density(material["rho_base"], loading_fraction),
        n_nodes=cfg["nodes"],
    )
    _, T_center_K, T_surface_K = sim.solve_for_peak(max_years=cfg["max_years"])
    return T_center_K, T_surface_K


def peak_temperatures(
    R: float,
    loading_fraction: float,
    h: float,
    ambient_C: float,
    cooling_years: float,
    cfg: dict[str, Any],
) -> tuple[float, float]:
    """Peak centreline and coincident surface temperature [°C]."""
    T_center_K, T_surface_K = _peak_temperatures_K(
        R, loading_fraction, h, ambient_C, cooling_years, cfg,
    )
    return T_center_K - KELVIN_OFFSET, T_surface_K - KELVIN_OFFSET


def find_min_h_active(
    R: float,
    loading_fraction: float,
    cfg: dict[str, Any],
    ambient_C: float,
    cooling_years: float,
) -> float:
    """
    Least HTC [W/(m²·K)] that keeps the peak centreline within its limit.

    Only meaningful together with the *ambient_C* it was computed at.  Targets
    ``MIN_H_MARGIN_C`` below the limit, because at the limit itself any
    deviation puts the design over.

    Returns ``nan`` if passive cooling suffices and ``inf`` if no practical HTC
    is enough.
    """
    target_K = _limit_K(cfg["centerline_limit_C"] - MIN_H_MARGIN_C, cfg)

    def residual(h: float) -> float:
        T_center_K, _ = _peak_temperatures_K(
            R, loading_fraction, h, ambient_C, cooling_years, cfg,
        )
        return T_center_K - target_K

    if residual(cfg["passive_h"]) <= 0.0:
        return np.nan
    if residual(H_SEARCH_MAX) > 0.0:
        return np.inf
    return brentq(residual, cfg["passive_h"], H_SEARCH_MAX, xtol=0.01, rtol=1e-3)


def find_total_decay_years(
    R: float,
    loading_fraction: float,
    cfg: dict[str, Any],
    surface_limit_C: float,
) -> float:
    """
    Decay time [years from shutdown] until the canister is passively safe.

    A geology's *surface_limit_C* gives ``t_geo``; ``np.inf`` constrains the
    centreline alone and gives ``t_coolers_off``.

    Returns ``0.0`` if safe at shutdown and ``inf`` if never safe within the
    search window.
    """
    material = cfg["waste_form"]
    Q_allowable = min(passive_heat_limits(R, surface_limit_C, cfg))
    rho_eff = effective_density(material["rho_base"], loading_fraction)

    def excess_heat(t: float) -> float:
        return material["decay"](t) * rho_eff * loading_fraction - Q_allowable

    if excess_heat(0.0) <= 0.0:
        return 0.0
    if excess_heat(T_SEARCH_MAX_YEARS) > 0.0:
        return np.inf
    return brentq(
        excess_heat, 0.0, T_SEARCH_MAX_YEARS, xtol=_TIME_XTOL_YEARS, rtol=1e-8,
    )


def find_min_encap_years(
    R: float,
    loading_fraction: float,
    archetype: dict[str, Any],
    cfg: dict[str, Any],
) -> float:
    """
    Earliest encapsulation time [years from shutdown] for a cooling technology.

    Returns ``0.0`` if the technology copes immediately and ``inf`` if it cannot
    before the pre-encapsulation window closes.
    """
    t_max = cfg["pre_encap_max_years"]
    limit_K = _limit_K(cfg["centerline_limit_C"], cfg)

    def residual(t_encap: float) -> float:
        T_center_C, _ = peak_temperatures(
            R, loading_fraction, archetype["h"], archetype["ambient_C"], t_encap, cfg,
        )
        return T_center_C + KELVIN_OFFSET - limit_K

    if residual(0.0) <= 0.0:
        return 0.0
    if residual(t_max) > 0.0:
        return np.inf
    return brentq(residual, 0.0, t_max, xtol=_TIME_XTOL_YEARS, rtol=1e-6)
