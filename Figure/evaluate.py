"""Recompute Figure 6 from per-site barriers in eV."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

NETWORKS = {"C1": [1, 5, 6, 8, 4, 2], "NH3": [51, 50, 46], "C2": [33, 30, 21, 18]}


def evaluate(path):
    sites = defaultdict(lambda: defaultdict(list))
    names = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            t, m = r["template"], r["material"]
            pair = [float(r[k]) for k in ("reference_eV", "unified_eV")]
            if not np.isfinite(pair).all():
                raise ValueError((t, m))
            sites[t][m].append(pair)
            names[t] = r["reaction"]
    # Each method selects its own lowest-barrier site at each step.
    best = {t: {m: np.min(values, axis=0) for m, values in by_m.items()} for t, by_m in sites.items()}
    if not best:
        raise ValueError("No site records supplied")
    panels = {}
    for t, by_m in sorted(best.items()):
        if len(by_m) < 50:
            continue
        ref, pred = [sorted(by_m, key=lambda m: (by_m[m][j], m)) for j in (0, 1)]
        panels[t] = dict(
            reaction=names[t],
            materials=len(ref),
            reference=ref[:3],
            unified=pred[:3],
            overlap=len(set(ref[:3]) & set(pred[:3])),
            rho=float(spearmanr(*np.array(list(by_m.values())).T).statistic),
        )
    networks = {}
    profiles = []
    for name, steps in NETWORKS.items():
        templates = [f"dissociation_{s:02}" for s in steps]
        if not all(t in best for t in templates):
            continue
        materials = sorted(set.intersection(*(set(best[t]) for t in templates)))
        if len(materials) < 2:
            continue
        barriers = np.array([[best[t][m] for t in templates] for m in materials])
        peak = barriers.argmax(axis=1)
        maxima = barriers.max(axis=1)
        networks[name] = dict(
            templates=templates,
            materials=len(materials),
            rho=float(spearmanr(*maxima.T).statistic),
            peak_hits=int((peak[:, 0] == peak[:, 1]).sum()),
            step_medae_eV=float(np.median(np.abs(barriers[:, :, 0] - barriers[:, :, 1]))),
        )
        for m, values in zip(materials, barriers):
            for i, (t, (ref, pred)) in enumerate(zip(templates, values), 1):
                profiles.append(
                    dict(
                        network=name,
                        material=m,
                        step=i,
                        template=t,
                        reaction=names[t],
                        reference_eV=ref,
                        unified_eV=pred,
                    )
                )
    summary = dict(
        templates=len(panels),
        top3_hits=sum(p["overlap"] for p in panels.values()),
        slots=len(panels) * 3,
        exact_order=sum(p["reference"] == p["unified"] for p in panels.values()),
        networks=networks,
    )
    return summary, panels, profiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=Path, help="CSV of site barriers supplied by the user")
    args = parser.parse_args()
    summary, _, _ = evaluate(args.sites)
    print(json.dumps(summary, indent=2))
