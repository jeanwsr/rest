"""Geometry-only symmetry query embedded by the opt-in RRS pair implementation.

This helper does not change the legacy spglib_wrapper.py or infer symmetry of
the SCF matrices. Run with the Python environment supplying numpy and spglib.
"""
import json
import sys

import numpy as np
import spglib


def operations(data):
    lattice = np.asarray(data["lattice"], dtype=float)
    positions = np.asarray(data["positions"], dtype=float)
    numbers = np.asarray(data["numbers"], dtype=int)
    dimension = int(data["periodic_dim"])
    tolerance = float(data["tolerance"])
    fractional = positions @ np.linalg.inv(lattice)
    cell = (lattice, fractional % 1.0, numbers)
    found = spglib.get_symmetry(cell, symprec=tolerance)
    if found is None:
        raise ValueError("spglib could not determine the primitive-cell symmetry")
    result = []
    for rotation, translation in zip(found["rotations"], found["translations"]):
        if (np.any(rotation[dimension:, :dimension])
                or np.any(rotation[:dimension, dimension:])):
            continue
        # A common shift normal to the periodic subspace cancels for a pair.
        # Atom-dependent shifts along a fictitious periodic axis do not.
        shifts = []
        for atom, position in enumerate(fractional):
            delta = position @ rotation.T + translation - fractional
            rounded = np.rint(delta)
            matches = np.flatnonzero(
                (numbers == numbers[atom])
                & (np.linalg.norm((delta - rounded) @ lattice, axis=1) <= tolerance))
            if len(matches) != 1:
                raise ValueError("A symmetry operation does not uniquely map the AO centers")
            shifts.append(rounded[matches[0]])
        shifts = np.asarray(shifts)
        if np.any(shifts[:, dimension:] != shifts[0, dimension:]):
            continue
        result.append({"rotation": rotation.tolist(), "translation": translation.tolist()})
    if not result:
        raise ValueError("No symmetry operations preserve the periodic subspace")
    response = {"operations": result, "spglib_version": spglib.__version__}
    if data.get("cell_layers") is not None:
        # Imported in the same embedded Python program; spglib still supplies
        # the actual crystal group, not the higher Bravais-lattice holohedry.
        response["cell_region"] = build_cell_layer_region(
            lattice, dimension, data["cell_layers"], tolerance)
    return response


if __name__ == "__main__":
    try:
        print(json.dumps(operations(json.load(sys.stdin)), allow_nan=False))
    except Exception as error:
        print(f"RRS pair symmetry: {error}", file=sys.stderr)
        raise SystemExit(1)
