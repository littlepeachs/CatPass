"""Build synthetic H2 dissociation endpoints on Pt(111) and optionally run inference."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from ase.build import fcc111

ROOT = Path(__file__).resolve().parent
HUB = "littlepeachs/CatPass"
ROUTES = {
    "Unified": ("unified", "unified_refiner"),
    "Cascade": ("cascade", "cascade_second", "cascade_refiner"),
    "Fast": ("fast", "fast_refiner"),
    "MolGEN-PBC": ("molgen_pbc",),
}


def download_missing(model):
    files = [f"weights/{name}.pt" for name in (*ROUTES[model], "DPA4-Beta")]
    missing = [name for name in files if not (ROOT / name).is_file()]
    if not missing:
        return
    if not shutil.which("hf"):
        raise SystemExit("Install huggingface_hub to download the weights.")
    print(f"Downloading {len(missing)} files from {HUB}…", flush=True)
    result = subprocess.run(
        ["hf", "download", HUB, *missing, "--local-dir", "."],
        cwd=ROOT,
        env={**os.environ, "HF_ENDPOINT": "https://huggingface.co"},
    )
    if result.returncode or not all((ROOT / name).is_file() for name in files):
        raise SystemExit(f"Could not download the weights from {HUB}. Check your connection and retry.")


def make_input(directory):
    """Construct idealized, unrelaxed endpoints without any benchmark files."""
    slab = fcc111("Pt", size=(3, 3, 4), a=3.92, vacuum=10.0, periodic=True)
    layers = slab.get_tags()
    top = slab.positions[layers == 1]
    center = (top[4] + top[5]) / 2
    axis = (top[5] - top[4]) / np.linalg.norm(top[5] - top[4])
    molecule = center + [0, 0, 2.5] + np.array([[-0.37], [0.37]]) * axis
    adsorbed = top[[4, 5]] + [0, 0, 1.6]
    tags = np.r_[(layers == 1).astype(int), 2, 2]
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        directory / "h2_pt.npz",
        path_uid="synthetic_h2_pt",
        atomic_numbers=np.r_[slab.numbers, 1, 1],
        tags=tags,
        movable_mask=tags != 0,
        cell=slab.cell.array,
        pbc=slab.pbc,
        reactant_positions=np.vstack([slab.positions, molecule]),
        product_positions=np.vstack([slab.positions, adsorbed]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true", help="Download missing weights and predict")
    parser.add_argument("--model", choices=ROUTES, default="Unified")
    args = parser.parse_args()
    run = ROOT / datetime.now().strftime("run-demo-%Y%m%d-%H%M%S-%f")
    inputs, output = run / "inputs", run / "predictions"
    make_input(inputs)
    print(f"Synthetic H2 on Pt(111) | {inputs.relative_to(ROOT)}/h2_pt.npz", flush=True)
    print("Unrelaxed geometry for testing only. No reference barrier.", flush=True)
    if not args.predict:
        print(f"Run python demo.py --predict --model {args.model} to run inference.")
        return
    download_missing(args.model)
    subprocess.run(
        [sys.executable, "predict.py", str(inputs), str(output), "--model", args.model],
        cwd=ROOT,
        check=True,
    )
    with np.load(output / "h2_pt.npz", allow_pickle=False) as result:
        print(f"{args.model} | raw barrier = {float(result['barrier_eV']):.4f} eV")
    print(f"Saved prediction to {output.relative_to(ROOT)}/h2_pt.npz")


if __name__ == "__main__":
    main()
