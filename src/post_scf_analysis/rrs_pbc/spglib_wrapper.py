import sys
import numpy as np
import json
import spglib

def main():
    if len(sys.argv) != 2:
        print("Usage: python spglib_wrapper.py '<json_string>'", file=sys.stderr)
        sys.exit(1)

    input_json = sys.argv[1]
    data = json.loads(input_json)

    lattice = data["lattice"]
    positions = data["positions"]
    tmp = positions @ np.linalg.inv(lattice)
    frac_positions = tmp - np.floor(tmp)
    numbers = data["numbers"]
    mesh = data["mesh"]
    gamma_center = data["gamma_center"]
    cell = (lattice, frac_positions, numbers)

    if gamma_center:
        shift = [0,0,0]
    else:
        shift = [0 if some == 1 else 1 for some in mesh]

    mapping, grid = spglib.get_ir_reciprocal_mesh(mesh, cell, is_shift=shift)
    symmetry = spglib.get_spacegroup(cell)
    ir_idx, counts = np.unique(mapping,return_counts=True)
    ir_grid = (grid[ir_idx] + 0.5*np.array(shift)) / np.array(mesh)
    grid = (grid + 0.5*np.array(shift)) / np.array(mesh)

    output = {
            "symmetry": symmetry,
            "grid": grid.tolist(),
            "mapping": mapping.tolist(),
            "ir_grid": ir_grid.tolist(),
            "counts": counts.tolist()
    }
    print(json.dumps(output))

if __name__ == "__main__":
    main()
