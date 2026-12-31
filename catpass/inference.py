"""Endpoint-only inference and DPA4 single-point scoring."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import endpoints, flow, geometry, molgen, physics, probe, refiner, sampling

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
MODELS = ("Unified", "Cascade", "Fast", "MolGEN-PBC")


def load(kind, device="cuda"):
    def frozen(module, name):
        state = torch.load(WEIGHTS / (name + ".pt"), map_location="cpu", weights_only=True)
        module.load_state_dict(state, strict=True)
        return module.eval().requires_grad_(False).to(device)

    if kind == "Unified":
        net = frozen(flow.SharedFlow(), "unified")
        return net, net, frozen(refiner.Head(256), "unified_refiner")
    if kind == "Cascade":
        return (
            frozen(flow.make_coord3d_v8c_model(enable_l2=True), "cascade"),
            frozen(flow.make_coord3d_v9a_model(), "cascade_second"),
            frozen(refiner.Head(), "cascade_refiner"),
        )
    if kind == "Fast":
        return frozen(refiner.FastDraft(), "fast"), None, frozen(refiner.WideRefine(), "fast_refiner")
    if kind == "MolGEN-PBC":
        return frozen(molgen.MolGEN(), "molgen_pbc"), None, None
    raise ValueError(kind)


def generate(kind, raw, model, phys):
    m, g, head = model
    if kind == "MolGEN-PBC":
        return molgen.predict(m, raw)
    device = next(m.parameters()).device
    dp, types = phys.dp, phys.types
    rows = endpoints.initialize(raw)
    ids = np.arange(len(rows))
    for ix in endpoints.groups(rows, ids):
        for i, (hr, hp) in zip(
            ix, endpoints.mid.eval_rp_desc_safe(dp, types, [rows[i] for i in ix]), strict=True
        ):
            r = rows[i]
            r.update(hr=hr[r["mov"]].astype("f2"), hp=hp[r["mov"]].astype("f2"))
    endpoints.physics(dp, types, rows, False)
    ds = endpoints.columns(rows)
    b = geometry.collate_coord3d_v8c_dense_batch(ds, ids, device=device)
    if kind == "Fast":
        with torch.no_grad():
            q, ctx, h, v = m.rollout(b)
            q, feat, _ = refiner.live_features(ds, ids, b, q, phys)
            y = head(b, q, ctx, h, v, feat)
            y = torch.where(refiner.danger(b, y)[:, None, None], q, y)
    else:
        with torch.no_grad():
            q = sampling.sample_active_v8c_nfe5(m, b, use_static_cache=True)
        if kind == "Cascade":
            xyz = endpoints.restore(q.cpu(), b, rows)
            for r, x in zip(rows, xyz):
                r["q"] = x
                r["dmin"] = probe._dmin_worker((0, x, r["cell"], r["pbc"]))[1]
            endpoints.physics(dp, types, rows, True)
            sc = SimpleNamespace(
                compact=ds,
                q_positions=np.concatenate(xyz).astype("f4"),
                q_eval_positions=np.concatenate([r["eval_pos"] for r in rows]).astype("f4"),
                f_q=np.concatenate([r["force"] for r in rows]),
                h_q=np.concatenate([r["hq"] for r in rows]),
                dE_q=[r["de"] for r in rows],
                q_valid=[r["ok"] for r in rows],
                q_moved=[r["moved"] for r in rows],
            )
            b = geometry.collate_coord3d_v9a_dense_batch(sc, ids, device=device)
        else:
            ep = np.array([[r["e_r"], r["e_p"]] for r in rows])
            b = physics.condition(b, q, phys.evaluate(ds, ids, q, ep))
        with torch.no_grad():
            x = sampling.sample_active_v9a_nfe5(g, b, use_static_cache=True)
        y = x
        if head is not None:
            xyz = endpoints.restore(x.cpu(), b, rows)
            c = {k: np.zeros((*x.shape[:2], d), "f4") for k, d in [("f0", 3), ("h0", 64), ("x0", 3)]}
            for i, r in enumerate(rows):
                r.update(
                    A=xyz[i],
                    fixed=~r["mov"],
                    R=r["reactant_positions"],
                    P=r["product_positions"],
                    rescue_attempted=False,
                )
                r["dmin0"] = physics.distance(r, r["A"])
                if r["dmin0"] < 0.45:
                    physics.rescue(r)
            for ix in endpoints.groups(rows, ids):
                physics.physics(dp, types, [rows[i] for i in ix])
            for i, r in enumerate(rows):
                if not r["phys_valid"]:
                    r["A"] = (
                        r["eval_pos"]
                        if kind == "Cascade"
                        else ds.probe_positions[slice(*ds.atom_ptr[i : i + 2])].astype(float)
                    )
                    r["dmin0"] = physics.distance(r, r["A"])
                    physics.physics(dp, types, [r])
                if not r["phys_valid"]:
                    raise FloatingPointError("DPA4 failed after contact rescue")
                for k in c:
                    c[k][i, : r["mov"].sum()] = r[k]
            c = {k: torch.as_tensor(a, device=device) for k, a in c.items()}
            with torch.no_grad():
                y = head(b, c)
    coords = endpoints.restore(y.cpu(), b, rows)
    return coords


def predict(kind, raw, model, phys):
    rows = [dict(r, z=r["atomic_numbers"]) for r in raw]

    def evaluate(coords, indices):
        e = np.empty(len(rows))
        for ix in endpoints.groups(rows, indices):
            e[ix], _ = probe._eval_energy_force_q(
                phys.dp, phys.types, [rows[i] for i in ix], [coords[i] for i in ix]
            )
        return e

    missing = [i for i, r in enumerate(rows) if r["reference_energies_eV"] is None]
    if missing:
        er, ep = [
            evaluate([r[k] for r in rows], missing) for k in ("reactant_positions", "product_positions")
        ]
        for i in missing:
            rows[i]["reference_energies_eV"] = (er[i], None, ep[i])
    coords = generate(kind, rows, model, phys)
    energy = evaluate(coords, range(len(rows)))
    return [
        (x, e, e - r["reference_energies_eV"][0]) for x, e, r in zip(coords, energy, rows, strict=True)
    ]
