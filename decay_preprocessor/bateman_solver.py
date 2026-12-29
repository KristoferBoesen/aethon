"""Bateman equations for radioactive decay chains, integrated as dN/dt = A·N."""


import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.integrate import solve_ivp

_EV_TO_J = 1.60218e-19
_SEC_PER_YEAR = 365.25 * 24 * 3600


def solve_decay(
    inventory_df: pd.DataFrame,
    nuc_to_idx: dict[str, int],
    decay_constants: np.ndarray,
    q_values: np.ndarray,
    matrix_A: sp.csc_matrix,
    sample_mass_kg: float,
    duration_years: float,
    n_points: int = 2000,
    start_time_s: float = 1.0,
) -> pd.DataFrame:
    """
    Decay heat of an isotope inventory over time.

    *inventory_df* has ``Isotope`` and ``Atoms`` columns; nuclides missing from
    the chain are ignored.  The chain arguments come from
    :func:`chain_parser.parse_chain`.  Output times are log-spaced from
    *start_time_s*, so early and late behaviour are resolved alike.

    Returns columns ``Time_Years``, ``Heat_Watts`` and ``Specific_Power_W_kg``.
    """
    N0 = np.zeros(matrix_A.shape[0])
    for name, atoms in zip(inventory_df["Isotope"].astype(str), inventory_df["Atoms"]):
        if name in nuc_to_idx:
            N0[nuc_to_idx[name]] = atoms

    stop_time_s = duration_years * _SEC_PER_YEAR
    sol = solve_ivp(
        fun=lambda t, y: matrix_A.dot(y),
        t_span=(0.0, stop_time_s),
        y0=N0,
        method="BDF",
        t_eval=np.geomspace(start_time_s, stop_time_s, n_points),
        jac=matrix_A,
        rtol=1e-6,
        atol=1e-10,
    )

    heat_watts = np.array([
        np.dot(atoms * decay_constants, q_values) * _EV_TO_J for atoms in sol.y.T
    ])
    return pd.DataFrame({
        "Time_Years": sol.t / _SEC_PER_YEAR,
        "Heat_Watts": heat_watts,
        "Specific_Power_W_kg": heat_watts / sample_mass_kg,
    })
