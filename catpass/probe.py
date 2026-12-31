import math

import numpy as np
import torch
from ase.data import chemical_symbols, covalent_radii
from ase.geometry import minkowski_reduce

DMIN_PROBE_CUTOFF_A = 0.45
MAX_PROBE_FORCE_NORM = 1e4
MIN_PROBE_REL_ENERGY_EV = -20.0
MAX_ATOMS_PER_BATCH = 1600

# Identical SafeProbe deterministic hyper-parameters
SAFEPROBE_COV_SCALE = 0.68
SAFEPROBE_EP_SCALE = 0.90
SAFEPROBE_MIN_FLOOR_A = 0.60
SAFEPROBE_STEPS = 30
SAFEPROBE_STEP_CAP_A = 0.12
SAFEPROBE_LR = 0.025
SAFEPROBE_LAM_REP = 25.0
SAFEPROBE_LAM_PAIR = 0.4
SAFEPROBE_LAM_TRUST_ADS = 0.15
SAFEPROBE_LAM_TRUST_SURF = 2.0


def _exact_mic_all_pairs(
    pos: np.ndarray, red: np.ndarray, inv_red: np.ndarray, pbc: np.ndarray, shifts: np.ndarray
):
    n = len(pos)
    diff = pos[:, None, :] - pos[None, :, :]
    frac = diff @ inv_red
    frac -= np.floor(frac) * pbc
    imgs = (frac @ red)[:, :, None, :] + shifts[None, None, :, :]
    d2 = np.einsum("...k,...k->...", imgs, imgs)
    idx = np.argmin(d2, axis=-1)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    vec = imgs[ii, jj, idx]
    dist = np.sqrt(np.maximum(d2[ii, jj, idx], 0.0))
    return vec, dist


def _mic_pairs(
    pos: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    red: np.ndarray,
    inv_red: np.ndarray,
    pbc: np.ndarray,
    shifts: np.ndarray,
):
    delta = pos[ii] - pos[jj]
    frac = delta @ inv_red
    frac -= np.floor(frac) * pbc
    imgs = (frac @ red)[:, None, :] + shifts[None, :, :]
    sq = np.einsum("...k,...k->...", imgs, imgs)
    idx = np.argmin(sq, axis=1)
    vec = imgs[np.arange(len(ii)), idx]
    dist = np.sqrt(np.maximum(sq[np.arange(len(ii)), idx], 0.0))
    return vec, dist


def _oriented_normal(r_pos, p_pos, movable, tags, cell, red, inv_red, pbc, shifts):
    fix_idx = np.where(~movable)[0]
    ads_idx = np.where(tags == 2)[0]
    mid = 0.5 * (r_pos + p_pos)
    fix_ref = mid[fix_idx]
    diff = mid[ads_idx][:, None, :] - fix_ref[None, :, :]
    frac = diff @ inv_red
    frac -= np.floor(frac) * pbc
    imgs = (frac @ red)[:, :, None, :] + shifts[None, None, :, :]
    d2 = np.einsum("...k,...k->...", imgs, imgs)
    idx = np.argmin(d2, axis=-1)
    ii, jj = np.meshgrid(np.arange(len(ads_idx)), np.arange(len(fix_idx)), indexing="ij")
    rel = imgs[ii, jj, idx]
    n0 = np.cross(cell[0], cell[1])
    n0 /= max(float(np.linalg.norm(n0)), 1e-12)
    if float(np.mean(rel @ n0)) < 0.0:
        n0 = -n0
    return n0


def compute_safe_probe_from_q(
    q_init: np.ndarray,
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    z: np.ndarray,
    movable: np.ndarray,
    tags: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
):
    """Deterministic 30-step IDPP-lite steric rescue centered at proposal q_init."""
    red, _ = minkowski_reduce(cell, pbc)
    red = np.asarray(red, dtype=np.float64)
    inv_red = np.linalg.inv(red)
    ax = [(-1, 0, 1) if p else (0,) for p in pbc]
    shifts = np.array([[a, b, c] for a in ax[0] for b in ax[1] for c in ax[2]], dtype=np.float64) @ red

    _, d_r = _exact_mic_all_pairs(r_pos, red, inv_red, pbc, shifts)
    _, d_p = _exact_mic_all_pairs(p_pos, red, inv_red, pbc, shifts)
    _, d_q0 = _exact_mic_all_pairs(q_init, red, inv_red, pbc, shifts)

    n = len(z)
    rcov = covalent_radii[z]
    d_cov = SAFEPROBE_COV_SCALE * (rcov[:, None] + rcov[None, :])
    d_ep_min = SAFEPROBE_EP_SCALE * np.minimum(d_r, d_p)
    d_safe = np.maximum(SAFEPROBE_MIN_FLOOR_A, np.minimum(d_cov, d_ep_min))
    np.fill_diagonal(d_safe, 0.0)
    mob_pair = movable[:, None] | movable[None, :]
    d_safe = np.where(mob_pair, d_safe, 0.0)

    iu = np.triu_indices(n, 1)
    dmin_q0 = float(d_q0[iu].min())
    viol = d_safe[iu] - d_q0[iu]
    is_ads = tags == 2
    if float(np.max(viol)) <= 0.0:
        return q_init.astype(np.float64), False, dmin_q0, dmin_q0

    d_mid_target = 0.5 * (d_r + d_p)
    local_mask = mob_pair & ((d_r < 4.5) | (d_p < 4.5))
    np.fill_diagonal(local_mask, False)
    w_pair = np.where(local_mask, 1.0 / np.maximum(d_mid_target**4, 0.25), 0.0)

    n_hat = _oriented_normal(r_pos, p_pos, movable, tags, cell, red, inv_red, pbc, shifts)
    lam_trust = np.where(is_ads, SAFEPROBE_LAM_TRUST_ADS, SAFEPROBE_LAM_TRUST_SURF) * movable
    q = q_init.copy()

    for it in range(SAFEPROBE_STEPS):
        vec, dist = _exact_mic_all_pairs(q, red, inv_red, pbc, shifts)
        gap = np.maximum(0.0, d_safe - dist)
        if it > 0 and float(np.max(gap[iu])) < 1e-3:
            break
        safe_dist = np.maximum(dist, 1e-8)
        u = vec / safe_dist[:, :, None]
        coinc = (dist < 1e-4) & (d_safe > 0.0)
        if np.any(coinc):
            ci, cj = np.where(coinc)
            for a, b in zip(ci, cj):
                sgn = (
                    1.0
                    if (
                        tags[a] > tags[b]
                        or (tags[a] == tags[b] and (z[a] > z[b] or (z[a] == z[b] and a > b)))
                    )
                    else -1.0
                )
                u[a, b] = sgn * n_hat

        f_rep = SAFEPROBE_LAM_REP * np.sum(gap[:, :, None] * u, axis=1)
        f_pair = -SAFEPROBE_LAM_PAIR * np.sum((w_pair * (dist - d_mid_target))[:, :, None] * u, axis=1)
        f_trust = -lam_trust[:, None] * (q - q_init)
        force = (f_rep + f_pair + f_trust) * movable[:, None]
        step = SAFEPROBE_LR * force
        snorm = np.linalg.norm(step, axis=-1, keepdims=True)
        scale = np.minimum(1.0, SAFEPROBE_STEP_CAP_A / np.maximum(snorm, 1e-12))
        q = q + step * scale

    q[~movable] = r_pos[~movable]
    _, d_q1 = _exact_mic_all_pairs(q, red, inv_red, pbc, shifts)
    return q.astype(np.float64), True, dmin_q0, float(d_q1[iu].min())


def _eval_rp_desc_q(dp, typemap, rows_grp, pos_grp):
    if not rows_grp:
        return []
    b = len(rows_grp)
    coords = np.stack([np.asarray(p, dtype=np.float64).reshape(-1) for p in pos_grp], axis=0)
    cells = np.stack([np.asarray(r["cell"], dtype=np.float64).reshape(9) for r in rows_grp], axis=0)
    atypes = np.stack([[typemap[chemical_symbols[int(z)]] for z in r["z"]] for r in rows_grp], axis=0)
    try:
        desc = dp.eval_descriptor(coords, cells, atypes, mixed_type=True)
        desc = np.asarray(desc).reshape(b, len(rows_grp[0]["z"]), -1)
        if not np.isfinite(desc).all():
            raise FloatingPointError("Non-finite DPA4 descriptor in Q eval")
        return [desc[i] for i in range(b)]
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if b == 1:
            raise
        out = []
        for r, p in zip(rows_grp, pos_grp):
            at1 = np.array([typemap[chemical_symbols[int(z)]] for z in r["z"]])
            d1 = np.asarray(
                dp.eval_descriptor(
                    np.asarray(p, dtype=np.float64).reshape(1, -1),
                    np.asarray(r["cell"], dtype=np.float64).reshape(1, 9),
                    at1,
                )
            )
            if not np.isfinite(d1).all():
                raise FloatingPointError(f"Non-finite DPA4 descriptor on {r['path_uid']}")
            out.append(d1[0])
        return out


def _eval_energy_force_q(dp, typemap, rows_grp, pos_grp):
    if not rows_grp:
        return [], []
    b = len(rows_grp)
    coords = np.stack([np.asarray(p, dtype=np.float64).reshape(-1) for p in pos_grp], axis=0)
    cells = np.stack([np.asarray(r["cell"], dtype=np.float64).reshape(9) for r in rows_grp], axis=0)
    atypes = np.stack([[typemap[chemical_symbols[int(z)]] for z in r["z"]] for r in rows_grp], axis=0)
    try:
        e_p, f_p, _ = dp.eval(coords, cells, atypes, mixed_type=True)
        e_p = np.asarray(e_p, dtype=np.float64).reshape(b)
        f_p = np.asarray(f_p, dtype=np.float64).reshape(b, -1, 3)
        return [float(e_p[i]) for i in range(b)], [f_p[i] for i in range(b)]
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if b == 1:
            raise
        es, fs = [], []
        for r, p in zip(rows_grp, pos_grp):
            at1 = np.array([typemap[chemical_symbols[int(z)]] for z in r["z"]])
            e1, f1, _ = dp.eval(
                np.asarray(p, dtype=np.float64).reshape(1, -1),
                np.asarray(r["cell"], dtype=np.float64).reshape(1, 9),
                at1,
            )
            es.append(float(np.asarray(e1).reshape(-1)[0]))
            fs.append(np.asarray(f1, dtype=np.float64).reshape(-1, 3))
        return es, fs


def _validate_eval(e_val: float, f_arr: np.ndarray, e_r: float, e_p: float, n_atoms: int):
    if not (math.isfinite(e_val) and np.isfinite(f_arr).all()):
        return False, 0.0, np.zeros((n_atoms, 3), dtype=np.float32), "nonfinite"
    if float(np.linalg.norm(f_arr, axis=-1).max()) > MAX_PROBE_FORCE_NORM:
        return False, 0.0, np.zeros((n_atoms, 3), dtype=np.float32), "force_gt_1e4"
    if e_val < min(e_r, e_p) + MIN_PROBE_REL_ENERGY_EV:
        return False, 0.0, np.zeros((n_atoms, 3), dtype=np.float32), "energy_hole"
    de_c = float(e_val - 0.5 * (e_r + e_p))
    f_c = f_arr.astype(np.float32)
    if not (math.isfinite(de_c) and np.isfinite(f_c).all()):
        return False, 0.0, np.zeros((n_atoms, 3), dtype=np.float32), "nonfinite"
    return True, de_c, f_c, "none"


def _dmin_worker(item):
    j, q_pos, cell, pbc = item
    red, _ = minkowski_reduce(cell, pbc)
    red = np.asarray(red, dtype=np.float64)
    inv_red = np.linalg.inv(red)
    ax = [(-1, 0, 1) if p else (0,) for p in pbc]
    shifts = np.array([[a, b, c] for a in ax[0] for b in ax[1] for c in ax[2]], dtype=np.float64) @ red
    _, dq = _exact_mic_all_pairs(q_pos, red, inv_red, pbc, shifts)
    iu = np.triu_indices(len(q_pos), 1)
    return j, float(dq[iu].min())
