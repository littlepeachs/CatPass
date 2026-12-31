"""Predict one candidate per input using a frozen model."""

import argparse
import json
import os
from pathlib import Path

for key, value in dict(
    DP_BACKEND="pt",
    DP_AMP_INFER="0",
    DP_COMPILE_INFER="0",
    DP_TRITON_INFER="0",
    DP_TF32_INFER="0",
    OMP_NUM_THREADS="2",
    DP_INTRA_OP_PARALLELISM_THREADS="2",
    DP_INTER_OP_PARALLELISM_THREADS="1",
).items():
    os.environ[key] = value
import numpy as np
import torch

from catpass.inference import MODELS, load, predict
from catpass.physics import LivePhysics


def endpoint(path):
    with np.load(path, allow_pickle=False) as f:
        keys = (
            "atomic_numbers",
            "tags",
            "movable_mask",
            "cell",
            "pbc",
            "reactant_positions",
            "product_positions",
        )
        row = {k: f[k] for k in keys}
        ep = f["reference_energies_eV"].reshape(-1) if "reference_energies_eV" in f else None
        row["sample_index"] = int(f["sample_index"]) if "sample_index" in f else 0
        if ep is not None and len(ep) != 2:
            raise ValueError("expected endpoint energies [R,P]")
        row["path_uid"] = str(f["path_uid"]) if "path_uid" in f else path.stem
        row["reference_energies_eV"] = None if ep is None else (float(ep[0]), None, float(ep[-1]))
    n = len(row["atomic_numbers"])
    for k, shape in zip(keys, [(n,), (n,), (n,), (3, 3), (3,), (n, 3), (n, 3)]):
        if row[k].shape != shape or not np.isfinite(row[k]).all():
            raise ValueError((path, k))
    if (ep is not None and not np.isfinite(ep).all()) or n < 2 or not row["movable_mask"].any():
        raise ValueError(path)
    if any(not np.isin(row[k], (0, 1)).all() for k in ("movable_mask", "pbc")):
        raise ValueError(f"{path} requires binary masks")
    if not np.isin(row["atomic_numbers"], np.arange(1, 119)).all():
        raise ValueError(f"{path} has invalid atomic numbers")
    if not np.isin(row["tags"], (0, 1, 2)).all() or not (row["tags"] == 2).any():
        raise ValueError(f"{path} requires surface tags and an adsorbate")
    if np.linalg.matrix_rank(row["cell"]) != 3:
        raise ValueError(f"{path} has a singular cell")
    row["movable_mask"] = row["movable_mask"].astype(bool)
    row["pbc"] = row["pbc"].astype(bool)
    if not row["pbc"].all() or row["movable_mask"].all():
        raise ValueError("Full periodic cell and fixed slab atoms required")
    if np.any((row["tags"] == 2) & ~row["movable_mask"]):
        raise ValueError("Adsorbates must be movable")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, default="Unified")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Expected positive sizes")
    files = sorted(args.inputs.glob("*.npz"))[: args.limit]
    if not files:
        parser.error("No NPZ inputs found")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load(args.model, device=device)
    phys = LivePhysics()
    items = sorted([(p, endpoint(p)) for p in files], key=lambda pr: len(pr[1]["tags"]))
    for start in range(0, len(items), args.batch_size):
        batch = items[start : start + args.batch_size]
        outputs = predict(args.model, [r for p, r in batch], model, phys)
        for (p, r), (x, e, b) in zip(batch, outputs, strict=True):
            fixed = ~r["movable_mask"]
            if not np.isfinite(x).all() or not np.isfinite([e, b]).all():
                raise FloatingPointError(p.name)
            if not np.array_equal(x[fixed], r["reactant_positions"][fixed]):
                raise ValueError("Fixed atoms moved")
            np.savez_compressed(
                args.output / p.name, path_uid=r["path_uid"], positions=x, energy_eV=e, barrier_eV=b
            )
        print(f"{args.model} {start + len(batch)}/{len(items)}", flush=True)
    (args.output / "complete.json").write_text(json.dumps(dict(model=args.model, count=len(files))))


if __name__ == "__main__":
    main()
