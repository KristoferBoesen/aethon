"""
Mass of an isotope inventory, computed from its own atom counts.

Mass number stands in for atomic mass, which is accurate to about 0.1 %.  The
result is the whole waste mass only if the inventory lists every nuclide,
stable ones included.
"""

import re

import pandas as pd

_AVOGADRO = 6.02214076e23


def mass_number(nuclide: str) -> int:
    """Mass number in a name such as ``Cs137`` or ``Ag110_m1``, or 0 if none."""
    match = re.search(r"\d+", nuclide)
    return int(match.group()) if match else 0


def inventory_mass_kg(inventory_df: pd.DataFrame) -> tuple[float, list[str]]:
    """
    Total mass [kg], and the names that had no mass number and so add nothing.

    Nuclides missing from the decay chain still count: they are still mass.
    """
    names = inventory_df["Isotope"].astype(str)
    numbers = pd.Series(
        [mass_number(name) for name in names], index=names.index, dtype=int,
    )
    grams = (inventory_df["Atoms"] / _AVOGADRO * numbers).sum()
    return float(grams) / 1000.0, sorted(names[numbers == 0].unique())
