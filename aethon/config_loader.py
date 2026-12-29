"""
Loader for ``solver_config.yaml``.

Merges the immobilisation matrix, chosen from the ``materials`` library, with
the waste stream's decay curve, which usually comes from the preprocessor's
``waste_source.yaml``.  Every key is documented in ``docs/reference.md``.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _make_expression(expr_str: str) -> Callable:
    """
    Vectorised callable from a Python expression in ``T`` [K] and ``np``.

    The result is broadcast to the shape of ``T``, because the solver indexes
    it per node and an expression such as ``"1.2"`` would otherwise be a scalar.
    """
    code = compile(expr_str.strip(), "<material expression>", "eval")

    def expr_func(T):
        T_arr = np.asarray(T, dtype=float)
        result = eval(code, {"__builtins__": {}}, {"np": np, "T": T_arr})  # noqa: S307
        return np.broadcast_to(np.asarray(result, dtype=float), T_arr.shape)

    return expr_func


def _make_decay(terms: list) -> Callable[[float], float]:
    """``Q(t) = Σ Aᵢ·exp(−λᵢ·t)`` [W/kg], with t in years."""
    amplitudes, constants = np.array(terms, dtype=float).T

    def decay(t):
        return np.sum(amplitudes * np.exp(-constants * t))

    return decay


def _load_waste_source(
    raw: dict[str, Any], config_dir: Path,
) -> tuple[list | None, str | None]:
    """
    Decay terms and path of the ``waste_source`` file, or ``(None, None)``.

    Relative paths resolve against the config file's directory.
    """
    if not raw.get("waste_source"):
        return None, None

    path = config_dir / raw["waste_source"]
    if not path.exists():
        raise FileNotFoundError(
            f"waste_source file not found: {path}\n"
            "Run the decay preprocessor to generate it, or remove the "
            "'waste_source' key to use inline decay_terms."
        )
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return payload.get("decay_terms"), str(path)


def _flatten_range(
    raw: dict[str, Any], key: str,
) -> dict[str, Any]:
    """Validate a ``{min, max, steps}`` block and prefix its keys with *key*."""
    wanted = ("min", "max", "steps")
    block = raw.get(key)

    if not isinstance(block, dict) or any(k not in block for k in wanted):
        example = "\n".join(f"      {k}: ..." for k in wanted)
        raise KeyError(
            f"'{key}' must be a block with "
            f"{', '.join(wanted)}:\n\n    {key}:\n{example}\n"
        )
    if float(block["min"]) > float(block["max"]):
        raise ValueError(
            f"'{key}' has min ({block['min']:g}) greater than max "
            f"({block['max']:g})."
        )
    if int(block["steps"]) < 1:
        raise ValueError(
            f"'{key}.steps' must be at least 1, got {block['steps']}."
        )

    return {
        f"{key}_min": float(block["min"]),
        f"{key}_max": float(block["max"]),
        f"{key}_steps": int(block["steps"]),
    }


def _select_material(raw: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Name and entry of the chosen material, or of an inline ``waste_form``."""
    materials = raw.get("materials")
    if not materials:
        return str(raw.get("waste_form_name", "WasteForm")), raw["waste_form"]

    available = ", ".join(sorted(materials))
    name = raw.get("material")
    if name is None:
        if len(materials) != 1:
            raise ValueError(
                f"Multiple materials defined ({available}). "
                "Set 'material:' in the config or pass --material."
            )
        name = next(iter(materials))
    if name not in materials:
        raise ValueError(
            f"Material '{name}' not found in config. Available: {available}"
        )
    return name, materials[name]


def _surface_limits(raw: dict[str, Any]) -> dict[str, float]:
    """Geology name -> surface temperature limit [°C]."""
    if raw.get("repositories"):
        return {
            name: float(spec["surface_limit_C"])
            for name, spec in raw["repositories"].items()
        }
    return {name: float(v) for name, v in raw["surface_limits_C"].items()}


def _optional_list(raw: dict[str, Any], key: str, cast: Callable) -> list | None:
    return [cast(x) for x in raw[key]] if raw.get(key) else None


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"No configuration file at {path}\n"
            "  solver_config.yaml is read from the directory you run in.\n"
            "  Either cd into the repository, or point at it directly:\n"
            "      aethon --config /path/to/solver_config.yaml"
        )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_config(
    yaml_path: str | None = None,
    material: str | None = None,
) -> dict[str, Any]:
    """
    Load a config file into the flat dictionary the solver reads.

    *yaml_path* defaults to ``solver_config.yaml`` in the working directory.
    *material* overrides the file's ``material`` key.  ``geology_names`` and
    ``archetype_names`` are None when everything defined is to be compared.
    """
    path = Path(yaml_path or Path.cwd() / "solver_config.yaml")
    raw = _read_yaml(path)
    if material is not None:
        raw["material"] = material

    source_terms, source_path = _load_waste_source(raw, path.parent)
    name, spec = _select_material(raw)

    decay_terms = source_terms or raw.get("decay_terms")
    if decay_terms is None and not raw.get("materials"):
        decay_terms = spec["decay_terms"]
    if decay_terms is None:
        raise ValueError(
            "No decay_terms found. Provide them inline or via a "
            "'waste_source' file from the preprocessor."
        )

    material_spec = {
        "rho_base": float(spec["rho_base"]),
        "k": str(spec["k"]),
        "cp": str(spec["cp"]),
    }
    limit_C = spec.get("centerline_limit_C")
    if limit_C is None:
        limit_C = raw["centerline_limit_C"]
    else:
        material_spec["centerline_limit_C"] = float(limit_C)

    passive = raw.get("passive", {})
    campaign = raw.get("campaign", {})
    total_mass = campaign.get("total_waste_mass_kg")
    pre_encap = raw.get("pre_encapsulation_years", {})

    return {
        "waste_form_name": name,
        "waste_form": {
            "rho_base": material_spec["rho_base"],
            "decay": _make_decay(decay_terms),
            "cp": _make_expression(material_spec["cp"]),
            "k": _make_expression(material_spec["k"]),
        },
        "material_spec": material_spec,
        "decay_terms": [[float(A), float(lam)] for A, lam in decay_terms],
        "waste_source_path": source_path,
        "centerline_limit_C": float(limit_C),
        "safety_factor": float(raw["safety_factor"]),
        "surface_limits_C": _surface_limits(raw),
        "passive_ambient_C": float(
            passive.get("ambient_C", raw.get("ambient_temp_C", 50.0))
        ),
        "passive_h": float(passive.get("h", raw.get("h_passive", 5.0))),
        "cooling_archetypes": raw.get("cooling_archetypes") or {},
        "geology_names": _optional_list(raw, "geologies", str),
        "archetype_names": _optional_list(raw, "archetypes", str),
        "total_waste_mass_kg": None if total_mass is None else float(total_mass),
        "canister_aspect_ratio": float(campaign.get("canister_aspect_ratio", 6.0)),
        "pre_encap_min_years": float(pre_encap.get("min", 0.0)),
        "pre_encap_max_years": float(pre_encap.get("max", 10.0)),
        **_flatten_range(raw, "radii"),
        **_flatten_range(raw, "loadings"),
        "loadings_pct": _optional_list(raw, "loadings_pct", float),
        "candidates": raw.get("candidates") or [],
        "nodes": int(raw["nodes"]),
        "max_years": float(raw["max_years"]),
    }


def waste_source_label(cfg: dict[str, Any]) -> str | None:
    """The waste source path, relative to the working directory if inside it."""
    source = cfg.get("waste_source_path")
    if source and Path(source).is_relative_to(Path.cwd()):
        return str(Path(source).relative_to(Path.cwd()))
    return source
