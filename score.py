"""Score predictions against a user-provided CSV of reference barriers."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.geometry import find_mic


def metrics(errors, rmsd):
    e = np.abs(errors)
    if not len(e) or not np.isfinite(e).all() or not np.isfinite(rmsd).all():
        raise ValueError("Missing or nonfinite data")
    result = {
        "n": len(e),
        "mae_eV": float(np.mean(e)),
        "medae_eV": float(np.median(e)),
        "within_0.2_pct": float(100 * np.mean(e <= 0.2)),
    }
    if len(rmsd):
        result["mean_ads_rmsd_A"] = float(np.mean(rmsd))
    return result


def score(table, directory, inputs=None, references=None):
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {r["path_uid"]: r for r in rows}
    if not rows or len(lookup) != len(rows):
        raise ValueError("Expected unique path_uid values in a nonempty CSV")
    meta = json.loads((directory / "complete.json").read_text())
    files = sorted(directory.glob("*.npz"))
    if len(files) != meta["count"] or not files:
        raise ValueError("Incomplete prediction directory")
    if references and not inputs:
        raise ValueError("Reference positions require --inputs for atom tags and cell")
    seen = set()
    errors, rmsd = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as x:
            uid = str(x["path_uid"])
            xyz = x["positions"]
            barrier = float(x["barrier_eV"])
            energy = float(x["energy_eV"])
        if uid in seen or uid not in lookup:
            raise ValueError(f"Duplicate or unmatched prediction: {uid}")
        seen.add(uid)
        if not np.isfinite(xyz).all() or not np.isfinite([barrier, energy]).all():
            raise ValueError(path.name)
        row = lookup[uid]
        if row.get("status", "scored") != "scored":
            continue
        ref = float(row["reference_eV"])
        errors.append(barrier - ref)
        if inputs:
            with np.load(inputs / path.name, allow_pickle=False) as a:
                fixed = ~a["movable_mask"].astype(bool)
                if uid != str(a.get("path_uid", path.stem)) or not np.array_equal(
                    xyz[fixed], a["reactant_positions"][fixed]
                ):
                    raise ValueError(path.name)
                if (
                    "reference_energies_eV" in a
                    and abs(energy - a["reference_energies_eV"][0] - barrier) > 1e-8
                ):
                    raise ValueError("Inconsistent barrier")
                if references:
                    with np.load(references / path.name, allow_pickle=False) as t:
                        if uid != str(t.get("path_uid", path.stem)):
                            raise ValueError("Reference mismatch")
                        mask = ~fixed & (a["tags"] == 2)
                        distances = find_mic((xyz - t["positions"])[mask], a["cell"], a["pbc"])[1]
                        rmsd.append(float(np.sqrt(np.mean(distances**2))))
    return metrics(errors, rmsd) if errors else {"n": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="CSV with path_uid, reference_eV and optional status")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--inputs", type=Path, help="Original input NPZ directory")
    parser.add_argument("--references", type=Path, help="Reference NPZ directory for adsorbate RMSD")
    args = parser.parse_args()
    print(json.dumps(score(args.table, args.predictions, args.inputs, args.references), indent=2))
