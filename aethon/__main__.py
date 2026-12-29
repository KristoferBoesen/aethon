"""Command-line entry point: ``aethon`` or ``python -m aethon``."""

import argparse
import sys
from pathlib import Path
from typing import Any

from aethon import console
from aethon.config_loader import load_config
from aethon.design.archetypes import resolve_archetypes
from aethon.design.candidates import evaluate_candidates, parse_candidates
from aethon.design.report import plot_design_maps, sweep_stats
from aethon.design.search import build_grid, resolve_selection, run_exploration
from aethon.run_record import write_run_record

_CONFIG_KEY_BY_FLAG = {
    "t_pre_min": "pre_encap_min_years",
    "t_pre_max": "pre_encap_max_years",
    "total_mass": "total_waste_mass_kg",
    "safety_factor": "safety_factor",
    "aspect_ratio": "canister_aspect_ratio",
}
_LOADING_RANGE_FLAGS = ("loadings_min", "loadings_max", "loadings_steps")
_GRID_FLAGS = ("radii_min", "radii_max", "radii_steps", *_LOADING_RANGE_FLAGS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aethon",
        description=(
            "Sweep canister radius against waste loading and map when the "
            "waste can be encapsulated, when the coolers can stop, and when "
            "the repository will accept it. Cooling technologies and "
            "repository geologies are enumerated and compared rather than "
            "optimised over."
        ),
    )
    add = parser.add_argument

    add("--config", help="Path to solver_config.yaml (default: ./solver_config.yaml).")
    add("--output-dir", default="results",
        help="Output directory for CSVs and plots (default: results/).")
    add("--no-plot", action="store_true", help="Skip plot generation.")

    add("--material", help="Waste form material from the config's materials library.")
    add("--repo", nargs="+",
        help="Repository geologies to evaluate (default: all defined).")
    add("--archetype", nargs="+",
        help="Cooling technologies to evaluate (default: all available).")
    add("--t-pre-min", type=float,
        help="Earliest the waste can be encapsulated [years from shutdown].")
    add("--t-pre-max", type=float,
        help="Latest acceptable encapsulation [years from shutdown].")
    add("--total-mass", type=float,
        help="Total campaign waste mass [kg]; overrides the config value.")
    add("--safety-factor", type=float,
        help="Divisor applied to all temperature limits; 1.25 gives 20 percent "
             "margin. Overrides the config value.")
    add("--aspect-ratio", type=float,
        help="Canister height / radius; overrides the config value.")

    add("--loadings", type=float, nargs="+",
        help="Explicit waste loading percentages (e.g. 5 10 15 20); overrides "
             "the loading range. Fast, but too coarse to contour.")
    add("--loadings-min", type=float, help="Minimum waste loading [wt%%].")
    add("--loadings-max", type=float, help="Maximum waste loading [wt%%].")
    add("--loadings-steps", type=int, help="Number of loading points to evaluate.")
    add("--radii-min", type=float, help="Minimum canister radius [m].")
    add("--radii-max", type=float, help="Maximum canister radius [m].")
    add("--radii-steps", type=int, help="Number of radius points to evaluate.")

    add("--list-archetypes", action="store_true",
        help="Print the available cooling technologies and exit.")
    return parser


def _given(args: argparse.Namespace, flag: str) -> bool:
    return getattr(args, flag) is not None


def _apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Fold the setting flags into *cfg* and check the result makes sense."""
    for flag, key in _CONFIG_KEY_BY_FLAG.items():
        if _given(args, flag):
            cfg[key] = getattr(args, flag)

    if cfg["safety_factor"] <= 0.0:
        raise ValueError(
            f"safety_factor must be positive, got {cfg['safety_factor']:g}. "
            "It divides every temperature limit, so 1.0 means no margin."
        )
    if cfg["pre_encap_min_years"] > cfg["pre_encap_max_years"]:
        raise ValueError(
            f"Pre-encapsulation window is empty: min "
            f"({cfg['pre_encap_min_years']:g} yr) exceeds max "
            f"({cfg['pre_encap_max_years']:g} yr)."
        )


def _resolve_grid(cfg: dict[str, Any], args: argparse.Namespace):
    """
    Radius and loading grids, from flags where given and config otherwise.

    A loading range flag beats an explicit list in the config.
    """
    grid = {**cfg, **{f: getattr(args, f) for f in _GRID_FLAGS if _given(args, f)}}
    if any(_given(args, flag) for flag in _LOADING_RANGE_FLAGS):
        grid["loadings_pct"] = None
    return build_grid(grid, loadings_pct=args.loadings)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, material=args.material)

    if args.list_archetypes:
        console.print_archetypes(resolve_archetypes(cfg))
        return 0

    _apply_overrides(cfg, args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    material = cfg["waste_form_name"]
    radii, loadings = _resolve_grid(cfg, args)
    candidates = parse_candidates(cfg)
    repos, archetypes = resolve_selection(cfg, args.repo, args.archetype)

    console.blank()
    console.print_provenance(cfg)
    console.print_plan(radii, loadings, repos, archetypes)

    full_df = run_exploration(
        cfg, list(repos), list(archetypes), radii=radii, loadings_pct=loadings,
    )
    full_path = output_dir / f"explore_full_{material}.csv"
    full_df.to_csv(full_path, index=False)
    record_path = write_run_record(
        output_dir, cfg, repos, archetypes, radii, loadings,
    )
    written = [(full_path, "every design evaluated, one row per combination")]

    console.blank()
    console.rule("Results")
    console.print_sweep_summary(sweep_stats(full_df))

    if candidates:
        candidates_df = evaluate_candidates(cfg, repos, archetypes, candidates)
        console.blank()
        console.print_candidates(candidates_df)
        candidates_path = output_dir / f"candidates_{material}.csv"
        candidates_df.to_csv(candidates_path, index=False)
        written.append((candidates_path, "the named designs, in full"))

    console.blank()
    console.print_milestone_glossary()

    if not args.no_plot:
        for path in plot_design_maps(full_df, output_dir, material):
            label = ("when the coolers can stop, and when each repository "
                     "will accept" if "passive" in path.name
                     else "earliest encapsulation, per cooling technology")
            written.append((path, label))
    written.append((record_path, "the settings that produced all of this"))

    console.blank()
    console.rule("Written")
    console.file_list(written)
    console.blank()
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        console.error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
