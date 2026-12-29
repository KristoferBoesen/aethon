"""
Contour maps of the design space, and summary statistics of a sweep.

Both figures plot canister radius against waste loading:

- the passive map shows ``t_coolers_off``, then ``t_geo`` for each geology
- the encapsulation map shows ``t_encap`` for each cooling technology, shading
  designs it cannot hold within the pre-encapsulation window
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.figure import Figure

_FONT_SIZE = 12
_CONTOUR_COLOR = "#0072B2"
_INFEASIBLE_COLOR = "#dcdcdc"

_ROUND_YEARS = (
    0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0,
    50.0, 100.0, 250.0, 500.0, 1000.0,
)
_TARGET_LEVELS = 4

_RADIUS_TICKS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)

_STYLE = {
    "font.size": _FONT_SIZE,
    "axes.labelsize": _FONT_SIZE,
    "xtick.labelsize": _FONT_SIZE - 1,
    "ytick.labelsize": _FONT_SIZE - 1,
    "legend.fontsize": _FONT_SIZE - 2,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "lines.linewidth": 1.4,
    "savefig.dpi": 300,
    "text.usetex": False,
}

_DESIGN = ["Radius_m", "Loading_Pct"]


class _Panel(NamedTuple):
    title: str
    radii: np.ndarray
    loadings: np.ndarray
    Z: np.ndarray
    infeasible: np.ndarray | None = None


def choose_levels(
    values: np.ndarray, target: int = _TARGET_LEVELS,
) -> list[float]:
    """
    About *target* round contour levels, log-spaced across the finite data.

    Data too narrow to hold two round values is divided evenly instead.  Empty
    if the data has no spread.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return []

    lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo:
        return []

    levels = [x for x in _ROUND_YEARS if lo < x < hi]

    if len(levels) > target:
        positive_lo = max(lo, levels[0] * 0.5)
        positions = np.logspace(np.log10(positive_lo), np.log10(hi), target + 2)[1:-1]
        levels = sorted({
            min(levels, key=lambda rung: abs(np.log10(rung) - np.log10(p)))
            for p in positions
        })

    if len(levels) < 2:
        evenly_spaced = np.linspace(lo, hi, target + 2)[1:-1]
        levels = sorted({float(f"{x:.2g}") for x in evenly_spaced})

    return levels


def format_years(value: float) -> str:
    """Contour label for a time in years."""
    return f"{value:.0f} yr" if value >= 10 else f"{value:g} yr"


def pivot_field(
    df: pd.DataFrame, value_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reshape long-format results into ``(radii, loadings, Z)`` for contouring.

    ``Z`` has shape ``(len(loadings), len(radii))``, with infinities as NaN.
    Repeated (radius, loading) pairs are averaged.
    """
    table = df.pivot_table(
        index="Loading_Pct", columns="Radius_m", values=value_col,
        aggfunc="mean", dropna=False,
    ).sort_index().sort_index(axis=1)

    Z = np.array(table, dtype=float)
    Z[~np.isfinite(Z)] = np.nan
    return table.columns.to_numpy(float), table.index.to_numpy(float), Z


def _set_radius_ticks(ax, radii: np.ndarray) -> None:
    """Label round radii; the default log locator marks only whole decades."""
    ticks = [t for t in _RADIUS_TICKS if np.min(radii) <= t <= np.max(radii)]
    if len(ticks) < 2:
        return
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def _contourable(Z: np.ndarray) -> bool:
    finite = Z[np.isfinite(Z)]
    return min(Z.shape) >= 2 and finite.size >= 2 and np.ptp(finite) > 0.0


def _draw_panel(ax, panel: _Panel, levels: Sequence[float]) -> bool:
    """Draw one field as labelled isolines.  Returns True if any were drawn."""
    title, radii, loadings, Z, infeasible = panel

    ax.set_title(title, fontsize=_FONT_SIZE, pad=8)
    ax.set_xscale("log")
    _set_radius_ticks(ax, radii)

    if infeasible is not None and infeasible.any():
        ax.contourf(
            radii, loadings, infeasible.astype(float),
            levels=[0.5, 1.5], colors=[_INFEASIBLE_COLOR], zorder=0,
        )

    if not _contourable(Z):
        ax.text(
            0.5, 0.5, "no variation to contour",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=_FONT_SIZE - 2, color="#888888",
        )
        return False

    levels = [v for v in levels if np.nanmin(Z) < v < np.nanmax(Z)]
    if not levels:
        return False

    contours = ax.contour(
        radii, loadings, Z, levels=levels,
        colors=_CONTOUR_COLOR, linewidths=1.4, zorder=2,
    )
    ax.clabel(contours, inline=True, fontsize=_FONT_SIZE - 3, fmt=format_years)
    return True


def _plot_panels(panels: list[_Panel], suptitle: str, path: Path) -> Path | None:
    """
    Draw a row of panels and save it, or return None if all are blank.

    The panels share contour levels so that they can be compared.
    """
    levels = choose_levels(np.concatenate([p.Z.ravel() for p in panels]))

    fig = Figure(figsize=(4.6 * len(panels), 4.8))
    axes = fig.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)[0]

    drawn = [_draw_panel(ax, panel, levels) for ax, panel in zip(axes, panels)]
    if not any(drawn):
        return None

    fig.suptitle(suptitle, fontsize=_FONT_SIZE + 1)
    for ax in axes:
        ax.set_xlabel("Canister Radius (m)")
    axes[0].set_ylabel("Waste Loading (wt%)")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return path


def plot_passive_map(
    full_df: pd.DataFrame, output_dir: Path, material: str,
) -> Path | None:
    """When the coolers can stop, and when each repository will accept."""
    if full_df.empty:
        return None

    by_geology = dict(list(
        full_df.drop_duplicates(["Geology", *_DESIGN]).groupby("Geology")
    ))
    any_geology = next(iter(by_geology.values()))

    panels = [_Panel(
        "Coolers off\n(centreline only)", *pivot_field(any_geology, "t_coolers_off_yr"),
    )]
    panels += [
        _Panel(
            f"Repository: {geology}\n(centreline + surface)",
            *pivot_field(group, "t_geo_yr"),
        )
        for geology, group in by_geology.items()
    ]

    return _plot_panels(
        panels,
        f"{material}: passive storage milestones (years from shutdown)",
        Path(output_dir) / f"design_map_passive_{material}.png",
    )


def plot_encapsulation_map(
    full_df: pd.DataFrame, output_dir: Path, material: str,
) -> Path | None:
    """Earliest encapsulation, per cooling technology."""
    if full_df.empty:
        return None

    panels = []
    designs = full_df.drop_duplicates(["Archetype", *_DESIGN])
    for name, group in designs.groupby("Archetype", sort=False):
        _, _, feasible = pivot_field(group.astype({"Feasible": float}), "Feasible")
        conditions = group.iloc[0]
        panels.append(_Panel(
            f"{name}\nh = {conditions['h_active']:g}, "
            f"ambient {conditions['T_ambient_active_C']:g} degC",
            *pivot_field(group, "t_encap_yr"),
            infeasible=~(feasible > 0.5),
        ))

    return _plot_panels(
        panels,
        f"{material}: earliest encapsulation (years from shutdown); "
        "shaded = not achievable in window",
        Path(output_dir) / f"design_map_encapsulation_{material}.png",
    )


def plot_design_maps(
    full_df: pd.DataFrame, output_dir: Path, material: str,
) -> list[Path]:
    """Write both maps and return the paths of those that had anything to show."""
    with matplotlib.rc_context(_STYLE):
        paths = (
            plot_passive_map(full_df, output_dir, material),
            plot_encapsulation_map(full_df, output_dir, material),
        )
    return [path for path in paths if path is not None]


def _archetype_stats(name: str, group: pd.DataFrame) -> dict[str, Any]:
    feasible = group.loc[group["Feasible"], "t_encap_yr"]
    return {
        "name": name,
        "n_feasible": len(feasible),
        "n_total": len(group),
        "share_pct": 100.0 * len(feasible) / len(group),
        "earliest_encap": None if feasible.empty else float(feasible.min()),
    }


def _geology_stats(name: str, group: pd.DataFrame) -> dict[str, Any]:
    finite = group.loc[np.isfinite(group["t_geo_yr"]), "t_geo_yr"]
    return {
        "name": name,
        "t_geo_min": None if finite.empty else float(finite.min()),
        "t_geo_max": None if finite.empty else float(finite.max()),
    }


def sweep_stats(full_df: pd.DataFrame) -> dict[str, Any]:
    """
    The headline numbers of a sweep, as plain data.  Empty if nothing was run.

    ``n_unexpected_binding`` counts designs whose emplacement is limited by the
    centreline rather than the surface.
    """
    if full_df.empty:
        return {}

    by_archetype = full_df.drop_duplicates(["Archetype", *_DESIGN])
    by_geology = full_df.drop_duplicates(["Geology", *_DESIGN])

    return {
        "n_designs": len(full_df.drop_duplicates(_DESIGN)),
        "radius_min": float(full_df["Radius_m"].min()),
        "radius_max": float(full_df["Radius_m"].max()),
        "loading_min": float(full_df["Loading_Pct"].min()),
        "loading_max": float(full_df["Loading_Pct"].max()),
        "archetypes": [
            _archetype_stats(name, group)
            for name, group in by_archetype.groupby("Archetype", sort=False)
        ],
        "geologies": [
            _geology_stats(name, group)
            for name, group in by_geology.groupby("Geology", sort=False)
        ],
        "n_unexpected_binding": int(
            (by_geology["Binding_At_Geo"] != "surface").sum()
        ),
    }
