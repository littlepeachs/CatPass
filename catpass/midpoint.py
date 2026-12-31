import numpy as np
import torch
from ase.data import chemical_symbols, covalent_radii
from ase.geometry import minkowski_reduce

DMIN_PROBE_CUTOFF_A = 0.45
MAX_PROBE_FORCE_NORM = 1e4
MIN_PROBE_REL_ENERGY_EV = -20.0
MAX_ATOMS_PER_BATCH = 1600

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
    base = frac @ red
    imgs = base[:, :, None, :] + shifts[None, None, :, :]
    d2 = np.einsum("...k,...k->...", imgs, imgs)
    idx = np.argmin(d2, axis=-1)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    vec = imgs[ii, jj, idx]
    dist = np.sqrt(np.maximum(d2[ii, jj, idx], 0.0))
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


def compute_dmin_mid_one(rec: dict) -> float:
    s_pos = np.asarray(rec["seed_positions"], dtype=np.float64).reshape(-1, 3)
    cell = np.asarray(rec["cell"], dtype=np.float64).reshape(3, 3)
    pbc = np.asarray(rec["pbc"], dtype=bool).reshape(3)
    red, _ = minkowski_reduce(cell, pbc)
    inv_red = np.linalg.inv(red)
    ax = [(-1, 0, 1) if p else (0,) for p in pbc]
    shifts = np.array([[a, b, c] for a in ax[0] for b in ax[1] for c in ax[2]], dtype=np.float64) @ red
    _, d_s = _exact_mic_all_pairs(s_pos, red, inv_red, pbc, shifts)
    iu = np.triu_indices(len(s_pos), 1)
    return float(d_s[iu].min())


def compute_safe_probe_one(rec: dict):
    """Deterministically push colliding movable atom pairs in linear midpoint outside safe steric radii."""
    r_pos = np.asarray(rec["reactant_positions"], dtype=np.float64).reshape(-1, 3)
    p_pos = np.asarray(rec["product_positions"], dtype=np.float64).reshape(-1, 3)
    s_pos = np.asarray(rec["seed_positions"], dtype=np.float64).reshape(-1, 3)
    z = np.asarray(rec["atomic_numbers"], dtype=np.int64).reshape(-1)
    movable = np.asarray(rec["movable_mask"], dtype=bool).reshape(-1)
    tags = np.asarray(rec["tags"], dtype=np.int64).reshape(-1)
    cell = np.asarray(rec["cell"], dtype=np.float64).reshape(3, 3)
    pbc = np.asarray(rec["pbc"], dtype=bool).reshape(3)

    red, _ = minkowski_reduce(cell, pbc)
    inv_red = np.linalg.inv(red)
    ax = [(-1, 0, 1) if p else (0,) for p in pbc]
    shifts = np.array([[a, b, c] for a in ax[0] for b in ax[1] for c in ax[2]], dtype=np.float64) @ red

    _, d_r = _exact_mic_all_pairs(r_pos, red, inv_red, pbc, shifts)
    _, d_p = _exact_mic_all_pairs(p_pos, red, inv_red, pbc, shifts)
    _, d_s = _exact_mic_all_pairs(s_pos, red, inv_red, pbc, shifts)

    n = len(z)
    rcov = covalent_radii[z]
    d_cov = SAFEPROBE_COV_SCALE * (rcov[:, None] + rcov[None, :])
    d_ep_min = SAFEPROBE_EP_SCALE * np.minimum(d_r, d_p)
    d_safe = np.maximum(SAFEPROBE_MIN_FLOOR_A, np.minimum(d_cov, d_ep_min))
    np.fill_diagonal(d_safe, 0.0)
    mob_pair = movable[:, None] | movable[None, :]
    d_safe = np.where(mob_pair, d_safe, 0.0)

    iu = np.triu_indices(n, 1)
    dmin_mid = float(d_s[iu].min())
    viol = d_safe[iu] - d_s[iu]
    is_ads = tags == 2
    if float(np.max(viol)) <= 0.0:
        return s_pos.astype(np.float32), False, dmin_mid, dmin_mid, 0.0

    d_mid_target = 0.5 * (d_r + d_p)
    local_mask = mob_pair & ((d_r < 4.5) | (d_p < 4.5))
    np.fill_diagonal(local_mask, False)
    w_pair = np.where(local_mask, 1.0 / np.maximum(d_mid_target**4, 0.25), 0.0)

    n_hat = _oriented_normal(r_pos, p_pos, movable, tags, cell, red, inv_red, pbc, shifts)
    lam_trust = np.where(is_ads, SAFEPROBE_LAM_TRUST_ADS, SAFEPROBE_LAM_TRUST_SURF) * movable
    q = s_pos.copy()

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
        f_trust = -lam_trust[:, None] * (q - s_pos)
        force = (f_rep + f_pair + f_trust) * movable[:, None]
        step = SAFEPROBE_LR * force
        snorm = np.linalg.norm(step, axis=-1, keepdims=True)
        scale = np.minimum(1.0, SAFEPROBE_STEP_CAP_A / np.maximum(snorm, 1e-12))
        q = q + step * scale

    q[~movable] = s_pos[~movable]
    _, d_q = _exact_mic_all_pairs(q, red, inv_red, pbc, shifts)
    dmin_probe = float(d_q[iu].min())
    shift_ads = float(np.sqrt(np.mean(np.sum((q[is_ads] - s_pos[is_ads]) ** 2, axis=-1))))
    return q.astype(np.float32), True, dmin_mid, dmin_probe, shift_ads


def eval_rp_desc_safe(dp, typemap, rows_grp):
    if not rows_grp:
        return []
    b = len(rows_grp)
    n_atoms = len(rows_grp[0]["atomic_numbers"])
    coords = np.stack(
        [
            np.asarray(e[k], dtype=np.float64).reshape(-1)
            for e in rows_grp
            for k in ("reactant_positions", "product_positions")
        ],
        axis=0,
    )
    cells = np.stack(
        [np.asarray(e["cell"], dtype=np.float64).reshape(9) for e in rows_grp for _ in range(2)],
        axis=0,
    )
    atypes = np.stack(
        [
            [typemap[chemical_symbols[int(z)]] for z in e["atomic_numbers"]]
            for e in rows_grp
            for _ in range(2)
        ],
        axis=0,
    )
    try:
        desc = dp.eval_descriptor(coords, cells, atypes, mixed_type=True)
        desc = np.asarray(desc).reshape(b, 2, n_atoms, -1)
        if not np.isfinite(desc).all():
            raise FloatingPointError("Non-finite DPA4 descriptor in batched eval")
        return [(desc[i, 0], desc[i, 1]) for i in range(b)]
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if b == 1:
            raise
        out = []
        for e in rows_grp:
            at1 = np.array([typemap[chemical_symbols[int(z)]] for z in e["atomic_numbers"]])
            c1 = np.stack(
                [
                    np.asarray(e[k], dtype=np.float64).reshape(-1)
                    for k in ("reactant_positions", "product_positions")
                ],
                axis=0,
            )
            bx1 = np.repeat(np.asarray(e["cell"], dtype=np.float64).reshape(1, 9), 2, axis=0)
            d1 = np.asarray(dp.eval_descriptor(c1, bx1, at1))
            if not np.isfinite(d1).all():
                raise FloatingPointError(f"Non-finite DPA4 descriptor on {e['path_uid']}")
            out.append((d1[0], d1[1]))
        return out
