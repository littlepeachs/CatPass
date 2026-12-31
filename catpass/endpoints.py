from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from ase.geometry import minkowski_reduce

from . import midpoint as mid
from . import probe as prop
from .sampling import unpack_dense_to_full_coords as unpack


def groups(rows, ids):
    sizes = defaultdict(list)
    for i in ids:
        sizes[len(rows[i]["z"])].append(i)
    for n, idx in sizes.items():
        bs = max(1, 1600 // n)
        for j in range(0, len(idx), bs):
            yield idx[j : j + bs]


def initialize(raw):
    rows = []
    for rec in raw:
        r = {
            k: np.asarray(rec[k])
            for k in (
                "atomic_numbers",
                "tags",
                "movable_mask",
                "cell",
                "pbc",
                "reactant_positions",
                "product_positions",
            )
        }
        r.update(
            path_uid=rec["path_uid"],
            z=r["atomic_numbers"],
            mov=r["movable_mask"].astype(bool),
            e_r=float(rec["reference_energies_eV"][0]),
            e_p=float(rec["reference_energies_eV"][2]),
        )
        r["seed_positions"] = (r["reactant_positions"] + r["product_positions"]) * 0.5
        r["red"] = np.asarray(minkowski_reduce(r["cell"], r["pbc"])[0])
        r["dmin"] = mid.compute_dmin_mid_one(r)
        rows.append(r)
    return rows


def physics(dp, types, rows, is_q):
    poskey = "q" if is_q else "seed_positions"
    valid = [i for i, r in enumerate(rows) if r["dmin"] >= 0.45]
    for r in rows:
        r["ok"] = False
        r["moved"] = False
        r["eval_pos"] = r[poskey]

    def evaluate(ids):
        for idx in groups(rows, ids):
            rr = [rows[i] for i in idx]
            pp = [r["eval_pos"] for r in rr]
            energy, force = prop._eval_energy_force_q(dp, types, rr, pp)
            if is_q:
                desc = prop._eval_rp_desc_q(dp, types, rr, pp)
            for j, r in enumerate(rr):
                ok, de, f, _ = prop._validate_eval(energy[j], force[j], r["e_r"], r["e_p"], len(r["z"]))
                r.update(ok=ok, de=de, force=f)
                if is_q and ok:
                    r["hq"] = desc[j][r["mov"]].astype(np.float16)

    evaluate(valid)
    retry = []
    for i, r in enumerate(rows):
        r["rescue"] = not r["ok"]
        if r["ok"]:
            continue
        if is_q:
            pos, trig, _, dm = prop.compute_safe_probe_from_q(
                r["q"],
                r["reactant_positions"],
                r["product_positions"],
                r["z"],
                r["mov"],
                r["tags"],
                r["cell"],
                r["pbc"],
            )
        else:
            pos, trig, _, dm, _ = mid.compute_safe_probe_one(r)
        r.update(moved=bool(trig), eval_pos=pos)
        if trig and dm >= 0.45:
            retry.append(i)
    evaluate(retry)
    for r in rows:
        if not r["ok"]:
            r.update(de=0.0, force=np.zeros_like(r[poskey], dtype=np.float32))
            if is_q:
                r.update(hq=np.zeros((r["mov"].sum(), 64), np.float16), eval_pos=r["q"], moved=False)
    return sum(r["rescue"] for r in rows), sum(not r["ok"] for r in rows)


def columns(rows):
    cat = lambda k: np.concatenate([r[k] for r in rows])
    arr = lambda k: np.asarray([r[k] for r in rows])
    source = cat("seed_positions")
    mov = cat("mov")
    reactant = cat("reactant_positions")
    source[~mov] = reactant[~mov]
    return SimpleNamespace(
        uids=[r["path_uid"] for r in rows],
        atom_ptr=np.cumsum([0] + [len(r["z"]) for r in rows]),
        mov_ptr=np.cumsum([0] + [r["mov"].sum() for r in rows]),
        atomic_numbers=cat("z"),
        movable=mov,
        tags=cat("tags"),
        pbc=arr("pbc"),
        cell=arr("cell"),
        reduced_cell=arr("red"),
        source=source,
        reactant=reactant,
        product=cat("product_positions"),
        probe_positions=cat("eval_pos").astype(np.float32),
        f_probe=cat("force"),
        h_r=cat("hr"),
        h_p=cat("hp"),
        dE_rxn=arr("e_p") - arr("e_r"),
        dE_probe=arr("de"),
        probe_valid=arr("ok"),
        probe_moved=arr("moved"),
        rescue_requested=arr("rescue"),
    )


def restore(act, batch, rows):
    results = []
    for i, r in enumerate(rows):
        xyz = unpack(act, batch, i).numpy().astype(np.float64)
        fixed = ~r["mov"]
        xyz[fixed] = r["reactant_positions"][fixed]
        if not np.isfinite(xyz).all():
            raise ValueError("nonfinite coordinates")
        results.append(xyz)
    return results
