from pathlib import Path

import numpy as np
import torch

from .probe import (
    _dmin_worker,
    _eval_energy_force_q,
    _eval_rp_desc_q,
    _validate_eval,
    compute_safe_probe_from_q,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "weights/DPA4-Beta.pt"
MODEL_HEAD = "OC20M"


class Physics:
    """Frozen DPA4. Only sees species, cell, movable mask and coordinates. Never receives GT energies."""

    def __init__(self):
        from deepmd.infer import DeepPot

        self.dp = DeepPot(str(MODEL_PATH), head=MODEL_HEAD, auto_batch_size=False)
        self.types = {sym: i for i, sym in enumerate(self.dp.get_type_map())}

    @torch.enable_grad()
    def __call__(self, ds, ids, y, features=False):
        coords = y.detach().cpu().numpy()
        rows = {}
        for j, i in enumerate(ids):
            a, z = ds.atom_ptr[i : i + 2]
            mov = ds.movable[a:z].astype(bool)
            xyz = ds.reactant[a:z].astype(float)
            xyz[mov] = coords[j, : mov.sum()]
            rows.setdefault(z - a, []).append(
                dict(
                    z=ds.atomic_numbers[a:z],
                    cell=ds.cell[i],
                    mov=mov,
                    xyz=xyz,
                    j=j,
                    path_uid=ds.uids[i],
                )
            )
        energy = np.empty(len(ids), float)
        forces = np.zeros(coords.shape, float)
        if features:
            desc = np.zeros((*coords.shape[:2], 64), "f4")
            valid = np.zeros(len(ids), "f4")
        for n, group in rows.items():
            size = max(1, 640 // n)
            for k in range(0, len(group), size):
                g = group[k : k + size]
                pos = [r["xyz"] for r in g]
                es, fs = _eval_energy_force_q(self.dp, self.types, g, pos)
                if features:
                    hs = _eval_rp_desc_q(self.dp, self.types, g, pos)
                for l, (r, e, f) in enumerate(zip(g, es, fs, strict=True)):
                    j, m = r["j"], r["mov"]
                    energy[j] = e
                    if features:
                        if (
                            not np.isfinite(e)
                            or not np.isfinite(f).all()
                            or np.linalg.norm(f.astype(float), axis=-1).max() >= 1e4
                        ):
                            continue
                        desc[j, : m.sum()] = hs[l][m, :64]
                        valid[j] = 1
                    forces[j, : m.sum()] = f[m]

        def tensor(x):
            return torch.as_tensor(x, device=y.device)

        if features:
            if not np.isfinite(desc).all():
                raise ValueError("invalid descriptor")
            return tensor(forces.astype("f4")), tensor(desc), tensor(valid)
        if not np.isfinite(energy).all() or not np.isfinite(forces).all():
            raise ValueError(f"invalid energy/forces for {ids}")
        return tensor(energy), tensor(forces)


class LivePhysics(Physics):
    @torch.enable_grad()
    def evaluate(self, ds, ids, x, ep, features=True):
        # Freeze DPA4. No reference TS or energies participate in the rollout.
        coords = x.detach().cpu().numpy()
        by = {}
        for j, i in enumerate(ids):
            a, z = ds.atom_ptr[i : i + 2]
            mov = ds.movable[a:z].astype(bool)
            xyz = ds.reactant[a:z].astype(float)
            xyz[mov] = coords[j, : mov.sum()]
            by.setdefault(z - a, []).append(
                dict(
                    z=ds.atomic_numbers[a:z],
                    cell=ds.cell[i],
                    mov=mov,
                    xyz=xyz,
                    j=j,
                    path_uid=ds.uids[i],
                )
            )
        E = np.empty(len(ids))
        F = np.zeros_like(coords)
        H = np.zeros((*coords.shape[:2], 64), "f4")
        valid = np.zeros(len(ids), "f4")
        de = np.zeros(len(ids), "f4")
        for n, rows in by.items():
            cap = max(1, 1200 // n)
            for k in range(0, len(rows), cap):
                g = rows[k : k + cap]
                es, fs = _eval_energy_force_q(self.dp, self.types, g, [r["xyz"] for r in g])
                safe = []
                for r, e, f in zip(g, es, fs, strict=True):
                    j, m = r["j"], r["mov"]
                    E[j] = e
                    ok, delta, ff, _ = _validate_eval(e, f, *ep[ids[j]], n)
                    if ok:
                        F[j, : m.sum()] = ff[m]
                        de[j] = delta
                        valid[j] = 1
                        safe.append(r)
                if features and safe:
                    hs = _eval_rp_desc_q(self.dp, self.types, safe, [r["xyz"] for r in safe])
                    for r, h in zip(safe, hs, strict=True):
                        j, m = r["j"], r["mov"]
                        H[j, : m.sum()] = h[m, :64]
        assert all(np.isfinite(t).all() for t in (E, F, H, de))
        return tuple(torch.as_tensor(t, device=x.device) for t in (E, F, H, valid, de))


def condition(b, q, phys):
    e, f, h, valid, de = phys
    assert not q.requires_grad and "act_q" not in b
    return dict(
        b,
        act_q=q,
        act_q_eval=q,
        act_f_q=f,
        act_h_q=h,
        q_valid=valid,
        q_moved=torch.zeros_like(valid),
        dE_q=de,
    )


def distance(r, x):
    return _dmin_worker((0, x, r["cell"], r["pbc"]))[1]


def rescue(r):
    r["rescue_attempted"] = True
    x, moved, _, dm = compute_safe_probe_from_q(
        r["A"], r["R"], r["P"], r["z"], ~r["fixed"], r["tags"], r["cell"], r["pbc"]
    )
    assert np.array_equal(x[r["fixed"]], r["R"][r["fixed"]])
    r.update(A=x, rescued=moved, dmin0=dm)


def physics(dp, types, group):
    pos = [r["A"] for r in group]
    try:
        es, fs = _eval_energy_force_q(dp, types, group, pos)
        hs = _eval_rp_desc_q(dp, types, group, pos)
    except Exception as exc:
        if len(group) > 1:
            mid = len(group) // 2
            physics(dp, types, group[:mid])
            physics(dp, types, group[mid:])
            return
        print("feature error", group[0]["path_uid"], repr(exc)[:300])
        es, fs, hs = [np.nan], [None], [None]
    for r, e, f, h in zip(group, es, fs, hs, strict=True):
        m = ~r["fixed"]
        finite = bool(np.isfinite(e) and np.isfinite(f).all() and np.isfinite(h).all())
        good = finite and np.linalg.norm(f, axis=1).max() < 1.0e4 and r["dmin0"] >= 0.45
        if not good and not r["rescue_attempted"]:
            rescue(r)
            physics(dp, types, [r])
            continue
        if not finite:
            e, f, h = 0.0, np.zeros_like(r["A"]), np.zeros((len(m), 64))
        r.update(
            e0=float(e),
            f0=f[m],
            h0=h[m, :64],
            fm0=float(np.linalg.norm(f[m], axis=1).max()),
            x0=r["A"][m],
            phys_valid=bool(good),
        )
