"""
Steady-state solutions for a solid cylinder with uniform heat generation.

With conductivity k, radius R and convection h to a far field at T_∞:

    T_surface = T_∞ + Q·R/(2h)
    T_center  = T_∞ + Q·R/(2h) + Q·R²/(4k)

Temperatures are in kelvin and heat rates in W/m³.
"""

from collections.abc import Callable

import numpy as np


def effective_density(rho_base: float, loading_fraction: float) -> float:
    """Density of the loaded matrix [kg/m³]: ρ_base / (1 − f)."""
    return rho_base / (1.0 - loading_fraction)


def allowable_heat_rate_components(
    R: float,
    h: float,
    T_inf: float,
    T_limit_center: float,
    T_limit_surface: float,
    k_func: Callable,
) -> tuple[float, float]:
    """
    Allowable heat rates [W/m³] under the (centreline, surface) limits.

    Pass ``T_limit_surface=np.inf`` where the surface is unconstrained.
    k(T) is evaluated midway between ambient and the centreline limit, which is
    adequate over the narrow temperature range of the passive phases.
    """
    Q_max_surface = (T_limit_surface - T_inf) / (R / (2.0 * h))

    k_avg = float(np.asarray(k_func(0.5 * (T_inf + T_limit_center))).flat[0])
    Q_max_center = (T_limit_center - T_inf) / (R / (2.0 * h) + R**2 / (4.0 * k_avg))

    return Q_max_center, Q_max_surface
