"""
Canister geometry and fleet size.

Canisters are solid cylinders of height ``aspect_ratio · R``.  Height only
enters through volume, because the thermal solver is radial.
"""

import math
from collections.abc import Callable

import numpy as np

from aethon.physics.analytical import effective_density


def canister_volume(R: float, aspect_ratio: float = 6.0) -> float:
    """Volume of one canister [m³]."""
    return math.pi * R**2 * (aspect_ratio * R)


def waste_mass_per_canister(
    R: float,
    loading_fraction: float,
    rho_base: float,
    aspect_ratio: float = 6.0,
) -> float:
    """Mass of waste, excluding the matrix, in one canister [kg]."""
    volume = canister_volume(R, aspect_ratio)
    return volume * effective_density(rho_base, loading_fraction) * loading_fraction


def canister_count(
    R: float,
    loading_fraction: float,
    rho_base: float,
    total_waste_mass_kg: float,
    aspect_ratio: float = 6.0,
) -> int | float:
    """Canisters needed for the campaign, or ``nan`` if each would hold no waste."""
    per_canister = waste_mass_per_canister(
        R, loading_fraction, rho_base, aspect_ratio,
    )
    if per_canister <= 0.0:
        return np.nan
    return math.ceil(total_waste_mass_kg / per_canister)


def heat_output_per_canister(
    R: float,
    loading_fraction: float,
    rho_base: float,
    decay_func: Callable[[float], float],
    t_years: float,
    aspect_ratio: float = 6.0,
) -> float:
    """Heat output of one canister [W] at a time since reactor shutdown."""
    mass = waste_mass_per_canister(R, loading_fraction, rho_base, aspect_ratio)
    return float(mass * decay_func(t_years))
