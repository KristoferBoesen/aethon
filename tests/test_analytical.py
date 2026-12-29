"""Tests for the analytical steady-state solver."""

import numpy as np
import pytest

from aethon.physics.analytical import allowable_heat_rate_components


def test_centerline_limit_by_hand():
    """
    Inverting T_center = T_inf + Q*R/(2h) + Q*R^2/(4k), with 460 K of headroom:

        Q = 460 / (0.2/10 + 0.04/8) = 460 / 0.025 = 18400 W/m3
    """
    Q_center, _ = allowable_heat_rate_components(
        R=0.2, h=5.0, T_inf=313.15,
        T_limit_center=773.15,
        T_limit_surface=np.inf,
        k_func=lambda T: 2.0,
    )
    assert Q_center == pytest.approx(18400.0)


def test_surface_limit_by_hand():
    """
    Inverting T_surface = T_inf + Q*R/(2h), with 60 K of headroom:

        Q = 60 / (0.2/10) = 3000 W/m3
    """
    Q_center, Q_surface = allowable_heat_rate_components(
        R=0.2, h=5.0, T_inf=313.15,
        T_limit_center=773.15,
        T_limit_surface=373.15,
        k_func=lambda T: 2.0,
    )
    assert Q_surface == pytest.approx(3000.0)
    assert Q_surface < Q_center


def test_unconstrained_surface_allows_any_heat():
    _, Q_surface = allowable_heat_rate_components(
        R=0.2, h=5.0, T_inf=313.15,
        T_limit_center=773.15,
        T_limit_surface=np.inf,
        k_func=lambda T: 2.0,
    )
    assert Q_surface == np.inf
