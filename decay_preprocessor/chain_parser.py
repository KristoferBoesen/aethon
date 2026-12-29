"""
Parser for OpenMC-format decay chain XML files.

Two layouts are supported.  ``<depletion_chain>`` stores the total decay energy
on each nuclide::

    <nuclide name="H3" half_life="388789600.0" decay_energy="5690.0">
      <decay type="beta-" target="He3" branching_ratio="1.0"/>
    </nuclide>

The older ``<chain>`` stores it on each decay mode::

    <nuclide name="Co60" half_life="1.6625e+08">
      <decay type="beta-" target="Ni60" branching_ratio="1.0" energy="96624.64"/>
    </nuclide>

Half-lives are in seconds and energies in eV.  Stable nuclides have no
``half_life``.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def parse_chain(
    chain_path: str | Path,
) -> tuple[dict[str, int], np.ndarray, np.ndarray, sp.csc_matrix]:
    """
    Read a chain file and build its Bateman transmutation matrix.

    Returns ``(nuc_to_idx, decay_constants, q_values, matrix_A)``: the matrix
    index of each nuclide, its decay constant [1/s], its mean energy per decay
    [eV], and the matrix, where entry (j, i) is the rate at which i produces j.
    """
    nuclides = ET.parse(chain_path).getroot().findall("nuclide")
    nuc_to_idx = {el.attrib["name"]: i for i, el in enumerate(nuclides)}
    N = len(nuclides)

    decay_constants = np.zeros(N)
    q_values = np.zeros(N)
    data, rows, cols = [], [], []

    for i, el in enumerate(nuclides):
        half_life = float(el.attrib.get("half_life", 0.0))
        if half_life <= 0.0:
            continue

        lam = math.log(2) / half_life
        decay_constants[i] = lam
        data.append(-lam)
        rows.append(i)
        cols.append(i)

        q_from_modes = 0.0
        for mode in el.findall("decay"):
            branching = float(mode.attrib.get("branching_ratio", 1.0))
            q_from_modes += float(mode.attrib.get("energy", 0.0)) * branching

            daughter = nuc_to_idx.get(mode.attrib.get("target"))
            if daughter is not None:
                data.append(lam * branching)
                rows.append(daughter)
                cols.append(i)

        q_values[i] = float(el.attrib.get("decay_energy", q_from_modes))

    matrix_A = sp.csc_matrix((data, (rows, cols)), shape=(N, N))
    return nuc_to_idx, decay_constants, q_values, matrix_A
