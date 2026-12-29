"""Fits Q(t) = Σ Aᵢ·exp(−λᵢ·t), with three terms, to a decay heat curve."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import curve_fit


def _triple_exp(t, a, b, c, d, e, f):
    return a * np.exp(-b * t) + c * np.exp(-d * t) + e * np.exp(-f * t)


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0


def fit_decay_curve(
    time_years: np.ndarray,
    specific_power_W_kg: np.ndarray,
    cutoff_years: float = 1.0 / 12.0,
) -> tuple[list[list[float]], float, float]:
    """
    Fit the decay curve, ignoring data before *cutoff_years*.

    The early transient comes from nuclides with half-lives of days, which do
    not govern canister cooling over years.

    Returns ``(terms, r2, rmse)``, where terms are ``[amplitude [W/kg], decay
    constant [1/yr]]`` pairs and the fit quality covers the retained data.
    """
    t = np.asarray(time_years, dtype=float)
    Q = np.asarray(specific_power_W_kg, dtype=float)
    retained = t >= cutoff_years
    t, Q = t[retained], Q[retained]

    p0 = [Q[0], 1.0, Q[0], 0.1, Q[0], 0.01]
    try:
        popt, _ = curve_fit(_triple_exp, t, Q, p0=p0, maxfev=50000)
    except RuntimeError as exc:
        raise RuntimeError(
            "Triple-exponential fitting failed to converge.  "
            "Check the input data or increase maxfev."
        ) from exc

    Q_fit = _triple_exp(t, *popt)
    rmse = float(np.sqrt(np.mean((Q - Q_fit) ** 2)))
    return popt.reshape(3, 2).tolist(), _r_squared(Q, Q_fit), rmse


def plot_fit(
    time_years: np.ndarray,
    specific_power_W_kg: np.ndarray,
    terms: list[list[float]],
    r2: float,
    output_path: Path,
) -> None:
    """Plot the computed curve against its fit."""
    t_pos = time_years[time_years > 0]
    t_plot = np.geomspace(t_pos[0], t_pos[-1], 500)

    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()
    ax.semilogy(
        time_years, specific_power_W_kg,
        "k.", markersize=2, alpha=0.5, label="Bateman solution",
    )
    ax.semilogy(
        t_plot, _triple_exp(t_plot, *np.ravel(terms)),
        "r-", linewidth=2,
        label=f"Fitted (3-term exponential,  R² = {r2:.6f})",
    )
    ax.text(
        0.02, 0.05,
        "\n".join(
            f"  A{i} = {A:.4g} W/kg,   λ{i} = {lam:.4g} yr⁻¹"
            for i, (A, lam) in enumerate(terms, start=1)
        ),
        transform=ax.transAxes, fontsize=8, verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
    )
    ax.set_xlabel("Time [years]")
    ax.set_ylabel("Specific Decay Power [W/kg]")
    ax.set_title("Decay Heat Curve — Bateman Solution vs Fitted Exponential")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
