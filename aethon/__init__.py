"""
AETHON: Analysis of Encapsulated Thermal Heat and Optimised Nuclides.

Sweeps canister designs for vitrified nuclear waste and maps the storage
milestones over canister radius and waste loading::

    from aethon import load_config, run_exploration

    cfg = load_config("solver_config.yaml")
    full_df = run_exploration(cfg, repositories=["Bentonite", "Salt"])

All times in the results are years from reactor shutdown.
"""

from aethon.config_loader import load_config
from aethon.design.archetypes import BUILTIN_ARCHETYPES, resolve_archetypes
from aethon.design.candidates import evaluate_candidates, parse_candidates
from aethon.design.report import plot_design_maps, sweep_stats
from aethon.design.search import run_exploration

__all__ = [
    "load_config",
    "run_exploration",
    "evaluate_candidates",
    "parse_candidates",
    "plot_design_maps",
    "sweep_stats",
    "resolve_archetypes",
    "BUILTIN_ARCHETYPES",
]
