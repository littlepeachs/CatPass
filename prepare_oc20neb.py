"""Extract mapped reactant and product coordinates from the final OC20NEB band."""

import argparse
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io.trajectory import Trajectory


def endpoints(path):
    with Trajectory(str(path)) as tr:
        if len(tr) < 10 or len(tr) % 10:
            raise ValueError(path)
        a, b = tr[-10], tr[-1]
    if (
        not np.array_equal(a.numbers, b.numbers)
        or not np.allclose(a.cell, b.cell)
        or not np.array_equal(a.get_tags(), b.get_tags())
    ):
        raise ValueError(path)
    movable = np.ones(len(a), bool)
    for constraint in a.constraints:
        if type(constraint).__name__ != "FixAtoms":
            raise ValueError("Expected FixAtoms")
        movable[constraint.get_indices()] = False
    delta = find_mic(b.positions - a.positions, a.cell, a.pbc)[0]
    if movable.all() or np.max(np.abs(delta[~movable])) >= 1e-4:
        raise ValueError(path)
    delta[~movable] = 0.0
    return dict(
        path_uid=path.name,
        atomic_numbers=a.numbers,
        tags=a.get_tags(),
        cell=a.cell.array,
        pbc=a.pbc,
        movable_mask=movable,
        reactant_positions=a.positions,
        product_positions=a.positions + delta,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Parent of desorptions, dissociations and transfers")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.source.glob("*s/*.traj"))
    if not paths or len({p.name for p in paths}) != len(paths):
        parser.error("Expected trajectories with unique names in the reaction directories")
    args.output.mkdir(parents=True, exist_ok=False)
    for i, path in enumerate(paths):
        np.savez_compressed(args.output / (path.name + ".npz"), sample_index=i, **endpoints(path))
    print(f"Prepared {len(paths)} endpoint pairs")
