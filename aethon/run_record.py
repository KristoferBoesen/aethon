"""
Writes ``run_config.yaml``: the settings that produced a set of results.

The record is a valid config with the decay curve and material written out in
full, so it reproduces the run even if the files it came from change.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from aethon.config_loader import waste_source_label
from aethon.design.search import build_grid

FILENAME = "run_config.yaml"


def build_run_record(
    cfg: dict[str, Any],
    repositories: dict[str, float],
    archetypes: dict[str, dict[str, Any]],
    radii: Any | None = None,
    loadings_pct: list[float] | None = None,
) -> dict[str, Any]:
    """
    The settings of a completed run, as valid input to ``load_config``.

    *repositories* and *archetypes* are those actually evaluated.  The grids
    default to the ones *cfg* describes.
    """
    material = cfg["waste_form_name"]
    radii, loadings_pct = build_grid(cfg, radii, loadings_pct)

    record = {
        "decay_terms": cfg["decay_terms"],
        "material": material,
        "materials": {material: dict(cfg["material_spec"])},
        "campaign": {
            "total_waste_mass_kg": cfg["total_waste_mass_kg"],
            "canister_aspect_ratio": cfg["canister_aspect_ratio"],
        },
        "pre_encapsulation_years": {
            "min": cfg["pre_encap_min_years"],
            "max": cfg["pre_encap_max_years"],
        },
        "safety_factor": cfg["safety_factor"],
        "passive": {
            "ambient_C": cfg["passive_ambient_C"],
            "h": cfg["passive_h"],
        },
        "repositories": {
            name: {"surface_limit_C": float(limit)}
            for name, limit in repositories.items()
        },
        "cooling_archetypes": {
            name: {"h": float(spec["h"]), "ambient_C": float(spec["ambient_C"])}
            for name, spec in archetypes.items()
        },
        "geologies": list(repositories),
        "archetypes": list(archetypes),
        "nodes": cfg["nodes"],
        "max_years": cfg["max_years"],
        "radii": {
            "min": float(min(radii)),
            "max": float(max(radii)),
            "steps": len(radii),
        },
        "loadings": {
            "min": cfg["loadings_min"],
            "max": cfg["loadings_max"],
            "steps": cfg["loadings_steps"],
        },
        "loadings_pct": loadings_pct,
    }
    if cfg.get("candidates"):
        record["candidates"] = [dict(c) for c in cfg["candidates"]]
    return record


def write_run_record(
    output_dir: Path,
    cfg: dict[str, Any],
    repositories: dict[str, float],
    archetypes: dict[str, dict[str, Any]],
    radii: Any | None = None,
    loadings_pct: list[float] | None = None,
) -> Path:
    """Write the run record into *output_dir* and return its path."""
    record = build_run_record(cfg, repositories, archetypes, radii, loadings_pct)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = [
        "# Settings that produced the results in this directory.",
        f"# Written by AETHON on {stamp}.",
        "#",
        "#   Reproduce with:",
        f"#     aethon --config {FILENAME}",
        "#",
        "# Self-contained: the decay curve and material coefficients are",
        "# written out in full, not referenced, so this stays accurate even if",
        "# the files they came from are regenerated.",
    ]
    source = waste_source_label(cfg)
    if source:
        header += ["#", f"# Decay curve originally from: {source}"]

    body = yaml.safe_dump(record, sort_keys=False, default_flow_style=None)
    path = Path(output_dir) / FILENAME
    path.write_text("\n".join(header) + "\n\n" + body, encoding="utf-8")
    return path
