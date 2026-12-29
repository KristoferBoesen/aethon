"""
Active cooling technologies, each a worst-case pair of HTC and ambient.

The two travel together because convective flux is ``h·(T_surface − T_ambient)``:
a cooler hall and a higher HTC buy the same margin.

.. warning::
   These are literature-typical ranges for orientation, **not** vendor data.
   Replace them with your facility's figures in the ``cooling_archetypes`` block
   of ``solver_config.yaml``.
"""

from typing import Any

BUILTIN_ARCHETYPES: dict[str, dict[str, Any]] = {
    "NaturalAir": {
        "h": 5.0,
        "ambient_C": 40.0,
        "description": "Unforced air in a passive vault; no cooling plant.",
    },
    "ForcedAir": {
        "h": 25.0,
        "ambient_C": 40.0,
        "description": "Fan-driven air over the canister surface.",
    },
    "WaterPool": {
        "h": 750.0,
        "ambient_C": 40.0,
        "description": "Full immersion in a cooled water pool.",
    },
}

_REQUIRED_KEYS = ("h", "ambient_C")


def resolve_archetypes(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Every cooling technology defined for this run.

    A ``cooling_archetypes`` block replaces the built-in library outright; the
    two are not merged.
    """
    defined = cfg.get("cooling_archetypes") or BUILTIN_ARCHETYPES

    library = {}
    for name, spec in defined.items():
        missing = [key for key in _REQUIRED_KEYS if key not in (spec or {})]
        if missing:
            raise ValueError(
                f"Cooling archetype '{name}' is missing required "
                f"key(s): {', '.join(missing)}. Each archetype needs "
                "'h' [W/(m2.K)] and 'ambient_C' [degC]."
            )
        library[name] = {"description": "User-defined cooling technology.", **spec}
    return library


def select_archetypes(
    cfg: dict[str, Any], names: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    The library narrowed to *names*, in the order requested.

    Falls back to the config's ``archetypes`` list, then to everything defined.
    """
    library = resolve_archetypes(cfg)

    source = "--archetype"
    if not names:
        names = cfg.get("archetype_names")
        source = "the config's 'archetypes' list"
    if not names:
        return library

    unknown = [n for n in names if n not in library]
    if unknown:
        raise ValueError(
            f"Unknown cooling archetype(s) in {source}: "
            f"{', '.join(unknown)}. Available: {', '.join(library)}"
        )
    return {n: library[n] for n in names}
