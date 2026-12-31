"""Pure-PyTorch FP32 full-PBC Soft-MIC geometry, orthonormal STF rank-2 ops, SmoothRadial, and dense padded collator for Coord3D-v8C."""

import math
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT6 = 1.0 / math.sqrt(6.0)
SQRT2 = math.sqrt(2.0)
SQRT_2_3 = math.sqrt(2.0 / 3.0)

ACT_BUCKETS = (16, 20, 24, 28, 32, 40, 48)
FIX_BUCKETS = (48, 64, 72, 80, 88)


def _make_shifts_int(radius: int) -> torch.Tensor:
    rng = range(-int(radius), int(radius) + 1)
    return torch.tensor(list(product(rng, repeat=3)), dtype=torch.float32)


def minkowski_reduce_cell_batch(
    cell: torch.Tensor, pbc: torch.Tensor, max_iters: int = 8
) -> torch.Tensor:
    """Branchless vectorized 3D Gauss-Lagrange lattice reduction (zero host sync on CUDA)."""
    basis = cell.detach().to(dtype=torch.float64).clone()
    full_pbc = pbc.detach().all(dim=-1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]
    orig = basis.clone()
    for _ in range(max_iters):
        norms = (basis * basis).sum(dim=-1)  # [B, 3]
        order = torch.argsort(norms, dim=-1)
        basis = torch.gather(basis, 1, order.unsqueeze(-1).expand(-1, -1, 3))
        v0 = basis[:, 0, :]
        v1 = basis[:, 1, :]
        v2 = basis[:, 2, :]

        mu10 = torch.round(
            (v1 * v0).sum(dim=-1, keepdim=True) / (v0 * v0).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        )
        v1 = v1 - mu10 * v0

        mu20 = torch.round(
            (v2 * v0).sum(dim=-1, keepdim=True) / (v0 * v0).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        )
        v2 = v2 - mu20 * v0
        mu21 = torch.round(
            (v2 * v1).sum(dim=-1, keepdim=True) / (v1 * v1).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        )
        v2 = v2 - mu21 * v1
        basis = torch.stack((v0, v1, v2), dim=1)
    out = torch.where(full_pbc, basis, orig)
    return out.to(device=cell.device, dtype=torch.float32)


def centered_mic_displacement(
    diff: torch.Tensor,
    reduced_cell: torch.Tensor,
    reduced_inv: torch.Tensor,
    pbc: torch.Tensor,
    shift_radius: int = 1,
) -> torch.Tensor:
    """Exact minimum-image displacement vector for arbitrary leading dims [B, ..., 3] in FP32."""
    orig_shape = diff.shape
    b = orig_shape[0]
    flat = diff.reshape(b, -1, 3).float()
    frac = torch.bmm(flat, reduced_inv.float())
    pbc_f = pbc[:, None, :].to(frac.dtype)
    frac = frac - torch.round(frac) * pbc_f
    centered = torch.bmm(frac, reduced_cell.float())

    shifts_int = _make_shifts_int(shift_radius).to(device=diff.device, dtype=torch.float32)
    shifts = torch.einsum("sc,bcd->bsd", shifts_int, reduced_cell.float())  # [B, S, 3]
    cand = centered[:, :, None, :] + shifts[:, None, :, :]  # [B, M, S, 3]
    d2 = (cand * cand).sum(dim=-1)
    idx = torch.argmin(d2, dim=-1, keepdim=True)
    nearest = torch.gather(cand, 2, idx.unsqueeze(-1).expand(-1, -1, -1, 3)).squeeze(2)
    return nearest.reshape(orig_shape)


def vec_outer_stf5(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Map v ⊗ u -> symmetric traceless rank-2 tensor in orthonormal 5-component basis [..., 5]."""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    z0 = (vx * ux - vy * uy) * INV_SQRT2
    z1 = (2.0 * vz * uz - vx * ux - vy * uy) * INV_SQRT6
    z2 = (vx * uy + vy * ux) * INV_SQRT2
    z3 = (vx * uz + vz * ux) * INV_SQRT2
    z4 = (vy * uz + vz * uy) * INV_SQRT2
    return torch.stack((z0, z1, z2, z3, z4), dim=-1)


def stf5_to_mat3x3(z: torch.Tensor) -> torch.Tensor:
    """Convert orthonormal 5-component STF vector [..., 5] to symmetric traceless 3x3 matrix [..., 3, 3]."""
    z0, z1, z2, z3, z4 = z[..., 0], z[..., 1], z[..., 2], z[..., 3], z[..., 4]
    a00 = z0 * INV_SQRT2 - z1 * INV_SQRT6
    a11 = -z0 * INV_SQRT2 - z1 * INV_SQRT6
    a22 = z1 * SQRT_2_3
    a01 = z2 * INV_SQRT2
    a02 = z3 * INV_SQRT2
    a12 = z4 * INV_SQRT2
    row0 = torch.stack((a00, a01, a02), dim=-1)
    row1 = torch.stack((a01, a11, a12), dim=-1)
    row2 = torch.stack((a02, a12, a22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def mat3x3_to_stf5(a: torch.Tensor) -> torch.Tensor:
    """Project arbitrary 3x3 matrix [..., 3, 3] onto orthonormal 5-component STF basis [..., 5]."""
    sym = 0.5 * (a + a.transpose(-1, -2))
    tr3 = (sym[..., 0, 0] + sym[..., 1, 1] + sym[..., 2, 2]) / 3.0
    s00 = sym[..., 0, 0] - tr3
    s11 = sym[..., 1, 1] - tr3
    s22 = sym[..., 2, 2] - tr3
    z0 = (s00 - s11) * INV_SQRT2
    z1 = (2.0 * s22 - s00 - s11) * INV_SQRT6
    z2 = sym[..., 0, 1] * SQRT2
    z3 = sym[..., 0, 2] * SQRT2
    z4 = sym[..., 1, 2] * SQRT2
    return torch.stack((z0, z1, z2, z3, z4), dim=-1)


def stf5_contract_vec(z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Compute matrix-vector contraction A @ u directly in the 5-component STF basis."""
    z0, z1, z2, z3, z4 = z[..., 0], z[..., 1], z[..., 2], z[..., 3], z[..., 4]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    yx = (z0 * INV_SQRT2 - z1 * INV_SQRT6) * ux + (z2 * INV_SQRT2) * uy + (z3 * INV_SQRT2) * uz
    yy = (z2 * INV_SQRT2) * ux + (-z0 * INV_SQRT2 - z1 * INV_SQRT6) * uy + (z4 * INV_SQRT2) * uz
    yz = (z3 * INV_SQRT2) * ux + (z4 * INV_SQRT2) * uy + (z1 * SQRT_2_3) * uz
    return torch.stack((yx, yy, yz), dim=-1)


def stf5_inner(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Exact Frobenius inner product A1 : A2 in orthonormal 5-component basis."""
    return (z1 * z2).sum(dim=-1)


def _soft_mic_core(
    diff: torch.Tensor,
    reduced_cell: torch.Tensor,
    reduced_inv: torch.Tensor,
    pbc: torch.Tensor,
    shifts_int: torch.Tensor,
    eps: float = 0.10,
    tau_g: float = 0.10,
    compute_stf: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Centered full-PBC Soft-MIC over pairs shape [B, M, 3]. Returns (d_bar [B,M], U [B,M,3], T [B,M,5]|None)."""
    b, m, _ = diff.shape
    diff_f = diff.float()
    red_f = reduced_cell.float()
    inv_f = reduced_inv.float()
    frac = torch.bmm(diff_f, inv_f)
    frac = frac - torch.round(frac) * pbc[:, None, :].to(frac.dtype)
    centered = torch.bmm(frac, red_f)  # [B, M, 3]

    shifts = torch.einsum(
        "sc,bcd->bsd", shifts_int.to(diff_f.device, torch.float32), red_f
    )  # [B, S, 3]
    r_s = centered[:, :, None, :] + shifts[:, None, :, :]  # [B, M, S, 3]
    d2_s = (r_s * r_s).sum(dim=-1)  # [B, M, S]
    d_s = d2_s.clamp_min(1e-18).sqrt()
    d_min = d_s.min(dim=-1, keepdim=True).values
    w_s = torch.softmax(-(d_s - d_min) / float(tau_g), dim=-1)  # [B, M, S]

    denom_s = torch.sqrt(d2_s + float(eps) * float(eps)).unsqueeze(-1)
    u_s = r_s / denom_s  # [B, M, S, 3]
    d_bar = (w_s * d_s).sum(dim=-1)  # [B, M]
    u_bar = torch.sum(w_s.unsqueeze(-1) * u_s, dim=-2)  # [B, M, 3]

    t_bar = None
    if compute_stf:
        t_s = vec_outer_stf5(u_s, u_s)  # [B, M, S, 5]
        t_bar = torch.sum(w_s.unsqueeze(-1) * t_s, dim=-2)  # [B, M, 5]
    return d_bar, u_bar, t_bar


def centered_soft_mic_pairs(
    pos: torch.Tensor,
    reduced_cell: torch.Tensor,
    reduced_inv: torch.Tensor,
    pbc: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 0.10,
    tau_g: float = 0.10,
    shift_radius: int = 1,
    compute_stf: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Centered unordered-pair Soft-MIC on [B, N, 3] positions.
    Computes strictly on upper triangle i < j and mirrors:
      U[:, j, i] = -U[:, i, j], d_bar[:, j, i] = d_bar[:, i, j], T[:, j, i] = T[:, i, j].
    """
    b, n, _ = pos.shape
    dev = pos.device
    if n <= 1:
        d_bar = pos.new_zeros((b, n, n), dtype=torch.float32)
        u_bar = pos.new_zeros((b, n, n, 3), dtype=torch.float32)
        t_bar = pos.new_zeros((b, n, n, 5), dtype=torch.float32) if compute_stf else None
        return d_bar, u_bar, t_bar

    tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=dev)
    diff_tri = pos[:, tri_i, :] - pos[:, tri_j, :]  # [B, M, 3]
    shifts_int = _make_shifts_int(shift_radius).to(dev)
    d_tri, u_tri, t_tri = _soft_mic_core(
        diff_tri,
        reduced_cell,
        reduced_inv,
        pbc,
        shifts_int,
        eps=eps,
        tau_g=tau_g,
        compute_stf=compute_stf,
    )

    d_bar = pos.new_zeros((b, n, n), dtype=torch.float32)
    u_bar = pos.new_zeros((b, n, n, 3), dtype=torch.float32)
    d_bar[:, tri_i, tri_j] = d_tri
    d_bar[:, tri_j, tri_i] = d_tri
    u_bar[:, tri_i, tri_j, :] = u_tri
    u_bar[:, tri_j, tri_i, :] = -u_tri

    t_bar = None
    if compute_stf:
        t_bar = pos.new_zeros((b, n, n, 5), dtype=torch.float32)
        t_bar[:, tri_i, tri_j, :] = t_tri
        t_bar[:, tri_j, tri_i, :] = t_tri

    if mask is not None:
        pair_mask = mask[:, :, None] & mask[:, None, :]
        eye = torch.eye(n, device=dev, dtype=torch.bool)[None, :, :]
        pair_mask = pair_mask & (~eye)
        d_bar = d_bar * pair_mask.float()
        u_bar = u_bar * pair_mask.unsqueeze(-1).float()
        if t_bar is not None:
            t_bar = t_bar * pair_mask.unsqueeze(-1).float()

    return d_bar, u_bar, t_bar


def centered_soft_mic_bipartite(
    pos_src: torch.Tensor,
    pos_dst: torch.Tensor,
    reduced_cell: torch.Tensor,
    reduced_inv: torch.Tensor,
    pbc: torch.Tensor,
    src_mask: torch.Tensor | None = None,
    dst_mask: torch.Tensor | None = None,
    eps: float = 0.10,
    tau_g: float = 0.10,
    shift_radius: int = 1,
    compute_stf: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Centered full-PBC Soft-MIC between pos_src [B, N, 3] and pos_dst [B, F, 3]."""
    b, n, _ = pos_src.shape
    f = pos_dst.shape[1]
    dev = pos_src.device
    diff = (pos_src[:, :, None, :] - pos_dst[:, None, :, :]).reshape(b, n * f, 3)
    shifts_int = _make_shifts_int(shift_radius).to(dev)
    d_flat, u_flat, t_flat = _soft_mic_core(
        diff, reduced_cell, reduced_inv, pbc, shifts_int, eps=eps, tau_g=tau_g, compute_stf=compute_stf
    )
    d_bar = d_flat.reshape(b, n, f)
    u_bar = u_flat.reshape(b, n, f, 3)
    t_bar = t_flat.reshape(b, n, f, 5) if t_flat is not None else None

    if src_mask is not None and dst_mask is not None:
        bmask = src_mask[:, :, None] & dst_mask[:, None, :]
        d_bar = d_bar * bmask.float()
        u_bar = u_bar * bmask.unsqueeze(-1).float()
        if t_bar is not None:
            t_bar = t_bar * bmask.unsqueeze(-1).float()
    return d_bar, u_bar, t_bar


class SmoothRadialRBF(nn.Module):
    """Smooth cosine-cutoff + 32 frozen uniform Gaussian RBF basis in FP32."""

    def __init__(self, cutoff_A: float, num_rbf: int = 32):
        super().__init__()
        self.cutoff_A = float(cutoff_A)
        self.num_rbf = int(num_rbf)
        centers = torch.linspace(0.0, self.cutoff_A, self.num_rbf, dtype=torch.float32)
        sigma = float(self.cutoff_A) / float(max(1, self.num_rbf - 1))
        self.register_buffer("centers", centers)
        self.register_buffer("inv_two_sigma2", torch.tensor(0.5 / (sigma * sigma), dtype=torch.float32))

    def envelope(self, d: torch.Tensor) -> torch.Tensor:
        d_f = d.float()
        inside = d_f < self.cutoff_A
        arg = d_f.clamp(0.0, self.cutoff_A) * (math.pi / self.cutoff_A)
        env = 0.5 * (1.0 + torch.cos(arg))
        return torch.where(inside, env, torch.zeros_like(env))

    def forward(self, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (phi [..., num_rbf], env [...]) both in FP32."""
        d_f = d.float()
        env = self.envelope(d_f)
        diff = d_f.unsqueeze(-1) - self.centers
        rbf = env.unsqueeze(-1) * torch.exp(-(diff * diff) * self.inv_two_sigma2)
        return rbf, env


def compute_intrinsic_surface_normal(
    u_m_anc: torch.Tensor,
    d_m_anc: torch.Tensor,
    act_is_ads: torch.Tensor,
    act_mask: torch.Tensor,
    fix_mask: torch.Tensor,
    cutoff_A: float = 12.0,
) -> torch.Tensor:
    """
    Intrinsic O(3)-polar & lattice-basis-invariant outward surface normal [B, 3].
    Uses weighted adsorbate-to-fixed midpoint Soft-MIC vectors (falls back to all active atoms if no adsorbate).
    """
    bmask_ads = (act_is_ads & act_mask)[:, :, None] & fix_mask[:, None, :]
    has_ads = bmask_ads.any(dim=(1, 2), keepdim=True)
    bmask_all = act_mask[:, :, None] & fix_mask[:, None, :]
    bmask = torch.where(has_ads, bmask_ads, bmask_all)

    d_f = d_m_anc.float().clamp(0.0, cutoff_A)
    inside = (d_m_anc.float() < cutoff_A) & bmask
    env = torch.where(
        inside, 0.5 * (1.0 + torch.cos(d_f * (math.pi / cutoff_A))), torch.zeros_like(d_f)
    )
    n_raw = torch.sum(env.unsqueeze(-1) * u_m_anc.float(), dim=(1, 2))  # [B, 3]
    denom = torch.sqrt((n_raw * n_raw).sum(dim=-1, keepdim=True) + 1e-8)
    return n_raw / denom


def compute_anchor_site_geometry_v8c(
    act_r: torch.Tensor,
    act_p: torch.Tensor,
    fix_pos: torch.Tensor,
    reduced_cell: torch.Tensor,
    reduced_inv: torch.Tensor,
    pbc: torch.Tensor,
    n_surf: torch.Tensor,
    act_mask: torch.Tensor,
    fix_mask: torch.Tensor,
    shift_radius: int = 1,
) -> torch.Tensor:
    """
    Pure-PyTorch FP32 lattice-basis-invariant anchor site geometry [B, N, F, 5] aligned with sym_anchor.
    Note: swapped R<->P gives [f1, f0, f3, f2, -f4] identically.
    """
    bmask = act_mask[:, :, None] & fix_mask[:, None, :]

    r_mid_act = 0.5 * (act_r.float() + act_p.float())
    diff_center = r_mid_act[:, :, None, :] - fix_pos.float()[:, None, :, :]
    relative = centered_mic_displacement(
        diff_center, reduced_cell, reduced_inv, pbc, shift_radius=shift_radius
    )
    direction = centered_mic_displacement(
        act_p.float() - act_r.float(), reduced_cell, reduced_inv, pbc, shift_radius=shift_radius
    )

    left = relative - 0.5 * direction[:, :, None, :]
    right = relative + 0.5 * direction[:, :, None, :]
    nrm = n_surf[:, None, None, :]  # [B, 1, 1, 3]

    h_left = (left * nrm).sum(dim=-1)
    h_right = (right * nrm).sum(dim=-1)
    lat_left = left - h_left.unsqueeze(-1) * nrm
    lat_right = right - h_right.unsqueeze(-1) * nrm
    lat_center = 0.5 * (lat_left + lat_right)
    lat_move = lat_right - lat_left

    lat_l_norm = (lat_left * lat_left).sum(dim=-1).clamp_min(1e-16).sqrt()
    lat_r_norm = (lat_right * lat_right).sum(dim=-1).clamp_min(1e-16).sqrt()
    lat_c_norm = (lat_center * lat_center).sum(dim=-1).clamp_min(1e-16).sqrt()
    lat_m_norm = (lat_move * lat_move).sum(dim=-1).clamp_min(1e-16).sqrt()

    denom = (lat_c_norm * lat_m_norm).clamp_min(1e-8)
    cosine = ((lat_center * lat_move).sum(dim=-1) / denom).clamp(-1.0, 1.0)
    # Zero cosine cleanly when lateral movement is near-zero so padding/sign flips stay clean
    cosine = torch.where((lat_c_norm * lat_m_norm) > 1e-8, cosine, torch.zeros_like(cosine))

    feat = torch.stack(
        (
            torch.tanh(h_left / 4.0),
            torch.tanh(h_right / 4.0),
            torch.tanh(lat_l_norm / 4.0),
            torch.tanh(lat_r_norm / 4.0),
            cosine,
        ),
        dim=-1,
    )
    return feat * bmask.unsqueeze(-1).to(feat.dtype)


def sym_anchor_swap_site_geom(site_rp: torch.Tensor) -> torch.Tensor:
    """Apply exact R<->P swap transformation to 5-dim site geometry tensor [..., 5]."""
    return torch.stack(
        (site_rp[..., 1], site_rp[..., 0], site_rp[..., 3], site_rp[..., 2], -site_rp[..., 4]),
        dim=-1,
    )


def safe_masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over arbitrary boolean mask; zero output & finite grads even when an entire row is masked."""
    has_any = mask.any(dim=dim, keepdim=True)
    # Build safe mask with fallback index 0 along softmax dim when a query row has zero valid keys
    idx0 = torch.zeros((), device=mask.device, dtype=torch.long)
    fallback = torch.zeros_like(mask).index_fill_(dim, idx0, True)
    safe_mask = mask | ((~has_any) & fallback)
    masked_logits = logits.float().masked_fill(~safe_mask, -1e9)
    probs = torch.softmax(masked_logits, dim=dim)
    return probs * mask.to(probs.dtype)


def _select_bucket(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return int(val)


def collate_coord3d_v8c_dense_batch(
    dataset: SimpleNamespace,
    indices: list[int] | np.ndarray,
    device: str | torch.device = "cpu",
    use_buckets: bool = True,
    force_n_bucket: int | None = None,
    force_f_bucket: int | None = None,
) -> dict:
    """
    Collate variable-size periodic reactions from SimpleNamespace into padded dense tensors:
      active: [B, N, ...], fixed: [B, F, ...].
    """
    idx_list = [int(x) for x in indices]
    b = len(idx_list)
    if b == 0:
        raise ValueError("Empty index list in collate_coord3d_v8c_dense_batch")

    n_act_list = []
    n_fix_list = []
    n_atoms_list = []
    per_path = []

    for idx in idx_list:
        a0, a1 = int(dataset.atom_ptr[idx]), int(dataset.atom_ptr[idx + 1])
        m0, m1 = int(dataset.mov_ptr[idx]), int(dataset.mov_ptr[idx + 1])
        n_atoms = a1 - a0
        mov_np = np.asarray(dataset.movable[a0:a1], dtype=bool)
        mov_idx = np.flatnonzero(mov_np)
        fix_idx = np.flatnonzero(~mov_np)
        n_act = len(mov_idx)
        n_fix = len(fix_idx)
        if n_act != (m1 - m0):
            raise ValueError(f"Active atom count mismatch on path {idx}: {n_act} vs {m1 - m0}")
        n_act_list.append(n_act)
        n_fix_list.append(n_fix)
        n_atoms_list.append(n_atoms)
        per_path.append((idx, a0, a1, m0, m1, mov_idx, fix_idx))

    max_n = max(n_act_list)
    max_f = max(n_fix_list)
    if force_n_bucket is not None:
        if force_n_bucket < max_n:
            raise ValueError(f"force_n_bucket={force_n_bucket} < max_n={max_n}")
        n_pad = int(force_n_bucket)
    elif use_buckets:
        n_pad = _select_bucket(max_n, ACT_BUCKETS)
    else:
        n_pad = max_n

    if force_f_bucket is not None:
        if force_f_bucket < max_f:
            raise ValueError(f"force_f_bucket={force_f_bucket} < max_f={max_f}")
        f_pad = int(force_f_bucket)
    elif use_buckets:
        f_pad = _select_bucket(max_f, FIX_BUCKETS)
    else:
        f_pad = max_f

    act_z = torch.zeros((b, n_pad), dtype=torch.long)
    act_tags = torch.zeros((b, n_pad), dtype=torch.long)
    act_mask = torch.zeros((b, n_pad), dtype=torch.bool)
    act_is_ads = torch.zeros((b, n_pad), dtype=torch.bool)
    act_is_surf = torch.zeros((b, n_pad), dtype=torch.bool)
    act_r = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_p = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_m = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_probe = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_f_probe = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_h_r = torch.zeros((b, n_pad, 64), dtype=torch.float32)
    act_h_p = torch.zeros((b, n_pad, 64), dtype=torch.float32)

    fix_z = torch.zeros((b, f_pad), dtype=torch.long)
    fix_mask = torch.zeros((b, f_pad), dtype=torch.bool)
    fix_pos = torch.zeros((b, f_pad, 3), dtype=torch.float32)

    cell = torch.zeros((b, 3, 3), dtype=torch.float32)
    reduced_cell = torch.zeros((b, 3, 3), dtype=torch.float32)
    pbc = torch.zeros((b, 3), dtype=torch.bool)

    dE_rxn = torch.zeros((b,), dtype=torch.float32)
    dE_probe = torch.zeros((b,), dtype=torch.float32)
    probe_valid = torch.zeros((b,), dtype=torch.float32)
    probe_moved = torch.zeros((b,), dtype=torch.float32)
    rescue_requested = torch.zeros((b,), dtype=torch.float32)

    act_orig_idx = []
    fix_orig_idx = []
    fix_ref_positions = []
    path_uids = []

    for g_idx, (idx, a0, a1, m0, m1, mov_idx, fix_idx) in enumerate(per_path):
        na = len(mov_idx)
        nf = len(fix_idx)
        path_uids.append(dataset.uids[idx])
        act_orig_idx.append(torch.from_numpy(mov_idx.astype(np.int64)))
        fix_orig_idx.append(torch.from_numpy(fix_idx.astype(np.int64)))

        z_all = np.asarray(dataset.atomic_numbers[a0:a1], dtype=np.int64)
        tags_all = np.asarray(dataset.tags[a0:a1], dtype=np.int64)
        r_all = np.asarray(dataset.reactant[a0:a1], dtype=np.float64)
        p_all = np.asarray(dataset.product[a0:a1], dtype=np.float64)
        s_all = np.asarray(dataset.source[a0:a1], dtype=np.float64)
        pr_all = np.asarray(dataset.probe_positions[a0:a1], dtype=np.float64)
        fp_all = np.asarray(dataset.f_probe[a0:a1], dtype=np.float32)

        act_z[g_idx, :na] = torch.from_numpy(z_all[mov_idx])
        t_act = torch.from_numpy(tags_all[mov_idx])
        act_tags[g_idx, :na] = t_act
        act_mask[g_idx, :na] = True
        act_is_ads[g_idx, :na] = t_act == 2
        act_is_surf[g_idx, :na] = t_act != 2

        act_r[g_idx, :na] = torch.tensor(r_all[mov_idx], dtype=torch.float32)
        act_p[g_idx, :na] = torch.tensor(p_all[mov_idx], dtype=torch.float32)
        act_m[g_idx, :na] = torch.tensor(s_all[mov_idx], dtype=torch.float32)
        act_probe[g_idx, :na] = torch.tensor(pr_all[mov_idx], dtype=torch.float32)
        act_f_probe[g_idx, :na] = torch.from_numpy(fp_all[mov_idx].copy())
        act_h_r[g_idx, :na] = torch.tensor(np.asarray(dataset.h_r[m0:m1], dtype=np.float32))
        act_h_p[g_idx, :na] = torch.tensor(np.asarray(dataset.h_p[m0:m1], dtype=np.float32))

        fix_z[g_idx, :nf] = torch.from_numpy(z_all[fix_idx])
        fix_mask[g_idx, :nf] = True
        f_ref = torch.tensor(r_all[fix_idx], dtype=torch.float32)
        fix_pos[g_idx, :nf] = f_ref
        fix_ref_positions.append(f_ref)

        cell[g_idx] = torch.tensor(np.asarray(dataset.cell[idx], dtype=np.float64), dtype=torch.float32)
        reduced_cell[g_idx] = torch.tensor(
            np.asarray(dataset.reduced_cell[idx], dtype=np.float64), dtype=torch.float32
        )
        pbc[g_idx] = torch.from_numpy(np.asarray(dataset.pbc[idx], dtype=bool).copy())

        dE_rxn[g_idx] = float(dataset.dE_rxn[idx])
        dE_probe[g_idx] = float(dataset.dE_probe[idx])
        probe_valid[g_idx] = float(bool(dataset.probe_valid[idx]))
        probe_moved[g_idx] = float(bool(dataset.probe_moved[idx]))
        rescue_requested[g_idx] = float(bool(dataset.rescue_requested[idx]))

    # Canonical Gauss-Lagrange reduction on reduced_cell ensures exact basis-change invariance
    reduced_cell = minkowski_reduce_cell_batch(reduced_cell, pbc)
    reduced_inv = torch.linalg.inv(reduced_cell.double()).float()

    batch = {
        "n_graphs": b,
        "n_pad": n_pad,
        "f_pad": f_pad,
        "act_z": act_z.to(device),
        "act_tags": act_tags.to(device),
        "act_mask": act_mask.to(device),
        "act_is_ads": act_is_ads.to(device),
        "act_is_surf": act_is_surf.to(device),
        "act_r": act_r.to(device),
        "act_p": act_p.to(device),
        "act_m": act_m.to(device),
        "act_probe": act_probe.to(device),
        "act_f_probe": act_f_probe.to(device),
        "act_h_r": act_h_r.to(device),
        "act_h_p": act_h_p.to(device),
        "fix_z": fix_z.to(device),
        "fix_mask": fix_mask.to(device),
        "fix_pos": fix_pos.to(device),
        "cell": cell.to(device),
        "reduced_cell": reduced_cell.to(device),
        "reduced_inv": reduced_inv.to(device),
        "pbc": pbc.to(device),
        "dE_rxn": dE_rxn.to(device),
        "dE_probe": dE_probe.to(device),
        "probe_valid": probe_valid.to(device),
        "probe_moved": probe_moved.to(device),
        "rescue_requested": rescue_requested.to(device),
        "n_act_list": n_act_list,
        "n_fix_list": n_fix_list,
        "n_atoms_list": n_atoms_list,
        "act_orig_idx": act_orig_idx,
        "fix_orig_idx": fix_orig_idx,
        "fix_ref_positions": fix_ref_positions,
        "path_uids": path_uids,
    }

    return batch


def collate_coord3d_v9a_dense_batch(
    dataset: SimpleNamespace,
    indices: list[int] | np.ndarray,
    device: str | torch.device = "cpu",
    use_buckets: bool = True,
    force_n_bucket: int | None = None,
    force_f_bucket: int | None = None,
) -> dict:
    """Collate dense v8C batch (preserving act_m) + aligned dense Q and DPA4(Q) fields."""
    idx_list = [int(x) for x in indices]
    batch = collate_coord3d_v8c_dense_batch(
        dataset.compact,
        idx_list,
        device="cpu",
        use_buckets=use_buckets,
        force_n_bucket=force_n_bucket,
        force_f_bucket=force_f_bucket,
    )
    b = len(idx_list)
    n_pad = int(batch["n_pad"])

    act_q = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_q_eval = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    act_h_q = torch.zeros((b, n_pad, 64), dtype=torch.float32)
    act_f_q = torch.zeros((b, n_pad, 3), dtype=torch.float32)
    dE_q = torch.zeros((b,), dtype=torch.float32)
    q_valid = torch.zeros((b,), dtype=torch.float32)
    q_moved = torch.zeros((b,), dtype=torch.float32)

    for g_idx, ds_idx in enumerate(idx_list):
        a0, a1 = int(dataset.compact.atom_ptr[ds_idx]), int(dataset.compact.atom_ptr[ds_idx + 1])
        m0, m1 = int(dataset.compact.mov_ptr[ds_idx]), int(dataset.compact.mov_ptr[ds_idx + 1])
        mov_orig = batch["act_orig_idx"][g_idx].numpy()
        na = len(mov_orig)
        if na != (m1 - m0):
            raise ValueError(f"Movable atom mismatch on {ds_idx}: {na} vs {m1 - m0}")

        qv_i = bool(dataset.q_valid[ds_idx])
        q_valid[g_idx] = 1.0 if qv_i else 0.0
        q_moved[g_idx] = 1.0 if bool(dataset.q_moved[ds_idx]) else 0.0
        dE_q[g_idx] = float(dataset.dE_q[ds_idx]) if qv_i else 0.0

        qp_all = np.asarray(dataset.q_positions[a0:a1], dtype=np.float32)
        qep_all = np.asarray(dataset.q_eval_positions[a0:a1], dtype=np.float32)
        fq_all = np.asarray(dataset.f_q[a0:a1], dtype=np.float32)
        hq_mov = np.asarray(dataset.h_q[m0:m1], dtype=np.float32)

        act_q[g_idx, :na] = torch.from_numpy(qp_all[mov_orig])
        act_q_eval[g_idx, :na] = torch.from_numpy(qep_all[mov_orig])
        if qv_i:
            act_f_q[g_idx, :na] = torch.from_numpy(fq_all[mov_orig])
            act_h_q[g_idx, :na] = torch.from_numpy(hq_mov)

    batch["act_q"] = act_q
    batch["act_q_eval"] = act_q_eval
    batch["act_h_q"] = act_h_q
    batch["act_f_q"] = act_f_q
    batch["dE_q"] = dE_q
    batch["q_valid"] = q_valid
    batch["q_moved"] = q_moved

    target_dev = torch.device(device)
    if target_dev.type != "cpu":
        for k, v in list(batch.items()):
            if torch.is_tensor(v):
                batch[k] = v.to(target_dev, non_blocking=True)
    return batch
