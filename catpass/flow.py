"""Periodic equivariant networks for the CatPass generator and second pass."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from .geometry import (
    SmoothRadialRBF,
    centered_mic_displacement,
    centered_soft_mic_bipartite,
    centered_soft_mic_pairs,
    compute_anchor_site_geometry_v8c,
    compute_intrinsic_surface_normal,
    minkowski_reduce_cell_batch,
    safe_masked_softmax,
    stf5_contract_vec,
    stf5_inner,
    sym_anchor_swap_site_geom,
    vec_outer_stf5,
)

_ANC_PR_PERM = (0, 2, 1, 3, 5, 4)


def _zero_linear(module: nn.Linear) -> nn.Linear:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def _linear_bf16(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return F.linear(
        x.to(torch.bfloat16),
        layer.weight.to(torch.bfloat16),
        None if layer.bias is None else layer.bias.to(torch.bfloat16),
    ).float()


def _mlp_2layer(
    x: torch.Tensor,
    l1: nn.Linear,
    l2: nn.Linear,
    bf16: bool = False,
) -> torch.Tensor:
    if bf16:
        h = F.silu(_linear_bf16(l1, x))
        return _linear_bf16(l2, h)
    h = F.silu(l1(x))
    return l2(h)


def _apply_lin(layer: nn.Linear, x: torch.Tensor, bf16: bool = False) -> torch.Tensor:
    return _linear_bf16(layer, x) if bf16 else layer(x)


def rms_norm_vector(v: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Invariant per-atom RMS normalization across C_v polar vector channels [B, N, C_v, 3]."""
    sq = (v.float() * v.float()).sum(dim=-1)  # [B, N, C_v]
    denom = torch.sqrt(sq.mean(dim=-1, keepdim=True) + eps).unsqueeze(-1)
    out = v.float() / denom
    return out * mask.unsqueeze(-1).unsqueeze(-1).to(out.dtype)


def rms_norm_stf5(z: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Invariant per-atom Frobenius RMS normalization across C_T orthonormal 5-dim STF channels [B, N, C_T, 5]."""
    sq = (z.float() * z.float()).sum(dim=-1)  # [B, N, C_T]
    denom = torch.sqrt(sq.mean(dim=-1, keepdim=True) + eps).unsqueeze(-1)
    out = z.float() / denom
    return out * mask.unsqueeze(-1).unsqueeze(-1).to(out.dtype)


class FourierTimeEmbedding(nn.Module):
    """64-dim Fourier time encoding -> shared 64->256->64 SiLU MLP."""

    def __init__(self, freq_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        half = freq_dim // 2
        freqs = 2.0 * math.pi * (2.0 ** (torch.arange(half, dtype=torch.float32) / 8.0))
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, freq_dim),
            nn.SiLU(),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.float().unsqueeze(-1) * self.freqs
        emb = torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)
        return self.mlp(emb)


class FixedSlabBlock(nn.Module):
    """Local 6 Å periodic attention block over fixed substrate atoms (d=128, 4x32 heads, FFN 256)."""

    def __init__(self, dim: int = 128, heads: int = 4, ffn_dim: int = 256, num_rbf: int = 32):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.bias_proj = nn.Linear(num_rbf, heads, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, dim)

    def forward(
        self,
        h: torch.Tensor,
        rbf_ff: torch.Tensor,
        env_ff: torch.Tensor,
        fix_mask: torch.Tensor,
        pair_mask_ff: torch.Tensor,
        bf16: bool = False,
    ) -> torch.Tensor:
        b, f, _ = h.shape
        x = self.norm1(h.float())
        qkv = _apply_lin(self.qkv, x, bf16).reshape(b, f, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # [B, F, H, D]
        logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) / math.sqrt(self.head_dim)
        # Apply smooth 6 Å radial bias + cutoff gate (keep self-attention at i==j as well as <6 Å neighbors)
        bias = self.bias_proj(rbf_ff.float()).permute(0, 3, 1, 2)  # [B, H, F, F]
        eye = torch.eye(f, device=h.device, dtype=torch.bool)[None, :, :]
        valid_nbr = pair_mask_ff & ((env_ff > 0.0) | eye)
        attn = safe_masked_softmax(logits + bias, valid_nbr[:, None, :, :], dim=-1)
        out = torch.einsum("bhij,bjhd->bihd", attn, v.float()).reshape(b, f, self.dim)
        h = h + _apply_lin(self.proj, out, bf16) * fix_mask.unsqueeze(-1).float()

        y = self.norm2(h.float())
        h = h + _mlp_2layer(y, self.ffn1, self.ffn2, bf16=bf16) * fix_mask.unsqueeze(-1).float()
        return h


class StaticEndpointBlock(nn.Module):
    """Shared-weight 12 Å periodic Transformer block for R and P endpoint encoding (d=256, 4x64 heads, FFN 512)."""

    def __init__(self, dim: int = 256, heads: int = 4, ffn_dim: int = 512, num_rbf: int = 32):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.bias_proj = nn.Linear(num_rbf, heads, bias=False)
        self.rad_edge_proj = nn.Linear(num_rbf, dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, dim)

    def forward(
        self,
        h: torch.Tensor,
        rbf: torch.Tensor,
        env: torch.Tensor,
        act_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        bf16: bool = False,
    ) -> torch.Tensor:
        b, n, _ = h.shape
        x = self.norm1(h.float())
        qkv = _apply_lin(self.qkv, x, bf16).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) / math.sqrt(self.head_dim)
        bias = self.bias_proj(rbf.float()).permute(0, 3, 1, 2)
        eye = torch.eye(n, device=h.device, dtype=torch.bool)[None, :, :]
        valid_self_or_nbr = (pair_mask | (act_mask[:, :, None] & eye)) & act_mask[:, None, :]
        attn = safe_masked_softmax(logits + bias, valid_self_or_nbr[:, None, :, :], dim=-1)
        out = torch.einsum("bhij,bjhd->bihd", attn, v.float()).reshape(b, n, self.dim)
        # Unnormalized SmoothRadial coordination signal
        edge_w = (
            self.rad_edge_proj(rbf.float())
            * env.unsqueeze(-1).float()
            * pair_mask.unsqueeze(-1).float()
        )
        rad_msg = (1.0 / math.sqrt(20.0)) * torch.einsum("bijd,bjd->bid", edge_w, x)
        h = h + _apply_lin(self.proj, out + rad_msg, bf16) * act_mask.unsqueeze(-1).float()

        y = self.norm2(h.float())
        h = h + _mlp_2layer(y, self.ffn1, self.ffn2, bf16=bf16) * act_mask.unsqueeze(-1).float()
        return h


class DynamicFlowDiTBlockv8C(nn.Module):
    """One hybrid equivariant PBC Pair-Biased Flow-DiT block (with optional L2 rank-2 track)."""

    def __init__(
        self,
        d_model: int = 256,
        heads: int = 4,
        d_pair: int = 64,
        c_v: int = 32,
        c_t: int = 16,
        ffn_dim: int = 1024,
        num_rbf: int = 32,
        fixed_dim: int = 128,
        has_cross: bool = False,
        enable_l2: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.d_pair = d_pair
        self.c_v = c_v
        self.c_t = c_t if enable_l2 else 0
        self.has_cross = bool(has_cross)
        self.enable_l2 = bool(enable_l2)

        # AdaLN-Zero time modulation (common: self-attn 3*D, ffn 3*D, vec_gate C_v, optional cross 3*D)
        n_mod = 6 * d_model + c_v + (3 * d_model if has_cross else 0)
        self.time_mod = _zero_linear(nn.Linear(64, n_mod))

        # 1. Pair update: [LN(P), W_h(H_i), W_h(H_j), I_ij (3*C_v)]
        self.pair_norm = nn.LayerNorm(d_pair)
        self.pair_node_proj = nn.Linear(d_model, 32, bias=False)
        self.pair_mlp1 = nn.Linear(d_pair + 64 + 3 * c_v, 128)
        self.pair_mlp2 = _zero_linear(nn.Linear(128, d_pair))

        # 2. Active self-attention + SmoothRadial coordination pathway
        self.norm_sa = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_pair_bias = nn.Linear(d_pair, heads, bias=False)
        self.sa_rbf_bias = nn.Linear(num_rbf, heads, bias=False)
        self.sa_rad_pair = nn.Linear(d_pair, 64, bias=False)
        self.sa_rad_node = nn.Linear(d_model, 64, bias=False)
        self.sa_rad_out = nn.Linear(64, d_model, bias=False)
        self.sa_out = nn.Linear(d_model, d_model)

        # 3. Persistent polar vector update (C_v=32, 8 channels per head)
        self.vec_edge_coeffs = nn.Linear(d_pair, 3 * c_v)
        self.vec_w1 = nn.Linear(c_v, c_v, bias=False)
        self.vec_w2 = nn.Linear(c_v, c_v, bias=False)
        self.vec_out_mix = nn.Linear(c_v, c_v, bias=False)

        # 5. Active -> fixed cross-attention at blocks 2, 4, 6, 8 (K_F, V_F provided by parent cross_kv_proj)
        if self.has_cross:
            self.norm_ca = nn.LayerNorm(d_model)
            self.ca_q = nn.Linear(d_model, d_model)
            # sym_anchor MLP: [d_r, d_p, d_t, d_probe, s_rp(5), probe_fp, probe_valid, t] (12) + rbf_t(32) + proj_h(64)
            self.ca_h_proj = nn.Linear(d_model, 64, bias=False)
            self.ca_f_proj = nn.Linear(fixed_dim, 64, bias=False)
            self.ca_site_proj = nn.Linear(5, 64, bias=False)
            self.ca_geom_proj = nn.Linear(6 + num_rbf + 2, 64)
            # Outputs: 4 bias heads + 2*(t,R,P) directional weights (6) + 2*(t,R,P) scalar gate (6)? Let's emit heads + 6 anchor dir weights
            self.ca_sym_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(64, heads + 6),
            )
            self.ca_out = nn.Linear(d_model, d_model)
            self.ca_vec_proj = _zero_linear(nn.Linear(2, c_v, bias=False))

        # 6. Invariant norm/contraction feedback into H
        self.vec_inv_v1 = nn.Linear(c_v, c_v, bias=False)
        self.vec_inv_v2 = nn.Linear(c_v, c_v, bias=False)
        self.inv_to_h = _zero_linear(nn.Linear(2 * c_v, d_model))

        # 7. AdaLN-Zero scalar FFN
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, d_model)

        # Exp 2 (L2Flow): isolated fork RNG so common layers stay bit-identical to MidFlow at step 0!
        if self.enable_l2:
            with torch.random.fork_rng(devices=[]):
                self.l2_time_mod = _zero_linear(nn.Linear(64, c_t))
                # Pair L2 invariants -> zero-init additive correction into pair hidden
                self.l2_pair_proj = _zero_linear(nn.Linear(3 * c_t, 128, bias=False))
                # Tensor update coefficients from LN(P_ij): a^Z, b^Z, c^Z (3*C_T) + Z->V coeffs d^Z, e^Z (2*C_v)
                self.l2_edge_coeffs = nn.Linear(d_pair, 3 * c_t + 2 * c_v)
                self.l2_wz = nn.Linear(c_t, c_t, bias=False)
                self.l2_wvz = nn.Linear(c_v, c_t, bias=False)
                self.l2_wzv = nn.Linear(c_t, c_v, bias=False)
                self.l2_wvt = nn.Linear(c_v, c_v, bias=False)
                self.l2_wtv = nn.Linear(c_v, c_v, bias=False)
                self.l2_z_to_v_out = _zero_linear(nn.Linear(c_v, c_v, bias=False))
                # Cross-attention L2 anchor tensor injection T_ia -> Z
                if self.has_cross:
                    self.l2_ca_sym_mlp = nn.Linear(64, 6)  # 2 roles * (t, R, P) tensor anchor coeffs
                    self.l2_ca_z_proj = _zero_linear(nn.Linear(2, c_t, bias=False))
                # Tensor invariant contractions feedback into H (zero-init!)
                self.l2_inv_z1 = nn.Linear(c_t, c_t, bias=False)
                self.l2_inv_z2 = nn.Linear(c_t, c_t, bias=False)
                self.l2_inv_to_h = _zero_linear(nn.Linear(2 * c_t, d_model, bias=False))

    def forward(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor | None,
        e_t: torch.Tensor,
        act_mask: torch.Tensor,
        act_is_ads: torch.Tensor,
        pair_mask: torch.Tensor,
        rbf_t: torch.Tensor,
        env_t: torch.Tensor,
        u_t: torch.Tensor,
        t_stf: torch.Tensor | None,
        static_ctx: dict,
        cross_cache: tuple[torch.Tensor, torch.Tensor] | None,
        t_scalar: torch.Tensor,
        bf16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b, n, _ = h.shape
        d = self.d_model
        act_f = act_mask.unsqueeze(-1).float()
        pair_f = pair_mask.unsqueeze(-1).float()

        mods = self.time_mod(e_t.float())  # [B, n_mod]
        off = 0
        b_sa, g_sa, a_sa = (
            mods[:, off : off + d],
            mods[:, off + d : off + 2 * d],
            mods[:, off + 2 * d : off + 3 * d],
        )
        off += 3 * d
        b_ffn, g_ffn, a_ffn = (
            mods[:, off : off + d],
            mods[:, off + d : off + 2 * d],
            mods[:, off + 2 * d : off + 3 * d],
        )
        off += 3 * d
        g_vec = mods[:, off : off + self.c_v]
        off += self.c_v
        if self.has_cross:
            b_ca, g_ca, a_ca = (
                mods[:, off : off + d],
                mods[:, off + d : off + 2 * d],
                mods[:, off + 2 * d : off + 3 * d],
            )
            off += 3 * d
        else:
            b_ca = g_ca = a_ca = None
        g_l2 = self.l2_time_mod(e_t.float()) if self.enable_l2 else None

        # 1. Pair update: I_ij = [V_i·V_j, V_i·U_ij, V_j·U_ij] (+ L2 invariants)
        p_ln = self.pair_norm(p.float())
        hp_node = _apply_lin(self.pair_node_proj, h.float(), bf16)  # [B, N, 32]
        vv_dot = torch.einsum("bicd,bjcd->bijc", v.float(), v.float())
        vi_u = torch.einsum("bicd,bijd->bijc", v.float(), u_t.float())
        vj_u = torch.einsum("bjcd,bijd->bijc", v.float(), u_t.float())
        hi_expand = hp_node[:, :, None, :].expand(-1, -1, n, -1)
        hj_expand = hp_node[:, None, :, :].expand(-1, n, -1, -1)
        pair_in = torch.cat((p_ln, hi_expand, hj_expand, vv_dot, vi_u, vj_u), dim=-1)
        pair_h = _apply_lin(self.pair_mlp1, pair_in, bf16)
        if self.enable_l2:
            zt_i = torch.einsum("bicm,bijm->bijc", z.float(), t_stf.float())
            zt_j = torch.einsum("bjcm,bijm->bijc", z.float(), t_stf.float())
            zz_dot = torch.einsum("bicm,bjcm->bijc", z.float(), z.float())
            pair_h = pair_h + self.l2_pair_proj(torch.cat((zt_i, zt_j, zz_dot), dim=-1))
        p = p + _apply_lin(self.pair_mlp2, F.silu(pair_h), bf16) * pair_f

        # Refresh post-update p_ln for attention & equivariant kernels
        p_ln_post = self.pair_norm(p.float())

        # 2. AdaLN-Zero Active Self-Attention + SmoothRadial coordination pathway
        h_sa = (1.0 + g_sa[:, None, :]) * self.norm_sa(h.float()) + b_sa[:, None, :]
        qkv = _apply_lin(self.sa_qkv, h_sa, bf16).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, val = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) / math.sqrt(self.head_dim)
        b_ij = self.sa_pair_bias(p_ln_post).permute(0, 3, 1, 2) + self.sa_rbf_bias(
            rbf_t.float()
        ).permute(0, 3, 1, 2)
        attn_probs = safe_masked_softmax(
            logits + b_ij, pair_mask[:, None, :, :], dim=-1
        )  # [B, H, N, N]
        sa_out = torch.einsum("bhij,bjhd->bihd", attn_probs, val.float()).reshape(b, n, d)

        rad_p = _apply_lin(self.sa_rad_pair, p_ln_post, bf16)  # [B, N, N, 64]
        rad_n = _apply_lin(self.sa_rad_node, h_sa, bf16)  # [B, N, 64]
        rad_gate = env_t.float() * pair_mask.float()
        m_rad = (1.0 / math.sqrt(20.0)) * torch.einsum("bij,bijd,bjd->bid", rad_gate, rad_p, rad_n)
        sa_total = _apply_lin(self.sa_out, sa_out, bf16) + _apply_lin(self.sa_rad_out, m_rad, bf16)
        h = h + a_sa[:, None, :] * sa_total * act_f

        # 3. Persistent polar vector update (C_v=32 grouped as 4 heads x 8 channels, attn_head * env)
        v_f = v.float()
        v_coeffs = _apply_lin(self.vec_edge_coeffs, p_ln_post, bf16)
        ca, cb, cc = torch.split(v_coeffs, self.c_v, dim=-1)  # [B, N, N, C_v]
        # Channel linear mixing (shared across x,y,z by acting on last dim of [B,N,3,C_v])
        w1_v = _apply_lin(self.vec_w1, v_f.transpose(-1, -2), bf16).transpose(-1, -2)  # [B, N, C_v, 3]
        w2_v = _apply_lin(self.vec_w2, v_f.transpose(-1, -2), bf16).transpose(-1, -2)

        # Group weights [B, N, N, C_v]: W_{h(c)}(i,j) * env_t(i,j) * pair_mask(i,j)
        ch_per_head = self.c_v // self.heads
        attn_ch = (
            attn_probs.permute(0, 2, 3, 1)
            .unsqueeze(-1)
            .expand(-1, -1, -1, -1, ch_per_head)
            .reshape(b, n, n, self.c_v)
        )
        w_edge_v = attn_ch * rad_gate.unsqueeze(-1)  # [B, N, N, C_v]

        wa_v = w_edge_v * ca
        wb_v = w_edge_v * cb
        wc_v = w_edge_v * cc
        term1_v = torch.einsum("bijc,bjcd->bicd", wa_v, w1_v)
        term2_v = torch.einsum("bijc,bijd->bicd", wb_v, u_t.float())
        proj_w2_u = torch.einsum("bjcd,bijd->bijc", w2_v, u_t.float())
        term3_v = torch.einsum("bijc,bijd->bicd", wc_v * proj_w2_u, u_t.float())
        dv = _apply_lin(
            self.vec_out_mix, (term1_v + term2_v + term3_v).transpose(-1, -2), bf16
        ).transpose(-1, -2)

        # 4. Exp 2 L2Flow Rank-2 tensor update & return to vectors
        if self.enable_l2:
            z_f = z.float()
            l2_coeffs = self.l2_edge_coeffs(p_ln_post)
            c_az, c_bz, c_cz, c_dz, c_ez = torch.split(
                l2_coeffs, [self.c_t, self.c_t, self.c_t, self.c_v, self.c_v], dim=-1
            )
            ch_t_per_head = self.c_t // self.heads
            attn_zt = (
                attn_probs.permute(0, 2, 3, 1)
                .unsqueeze(-1)
                .expand(-1, -1, -1, -1, ch_t_per_head)
                .reshape(b, n, n, self.c_t)
            )
            w_edge_z = attn_zt * rad_gate.unsqueeze(-1)  # [B, N, N, C_T]

            wz = self.l2_wz(z_f.transpose(-1, -2)).transpose(-1, -2)  # [B, N, C_T, 5]
            wvz = self.l2_wvz(v_f.transpose(-1, -2)).transpose(-1, -2)  # [B, N, C_T, 3]
            dz_t1 = torch.einsum("bijc,bjcm->bicm", w_edge_z * c_az, wz)
            dz_t2 = torch.einsum("bijc,bijm->bicm", w_edge_z * c_bz, t_stf.float())
            # Compute STF((W_VZ V_j) ⊗ U_ij) using broadcasting [B, 1, N, C_T, 3] x [B, N, N, 1, 3]
            stf_vu = vec_outer_stf5(
                wvz[:, None, :, :, :], u_t.float()[:, :, :, None, :]
            )  # [B, N, N, C_T, 5]
            dz_t3 = torch.einsum("bijc,bijcm->bicm", w_edge_z * c_cz, stf_vu)
            dz = dz_t1 + dz_t2 + dz_t3

            # Return path Z -> V:
            # m_ij^{Z->V} = d^Z * W_ZV(Z_j U_ij) + e^Z * W_TV(T_ij W_VT V_j)
            wzv_mat = self.l2_wzv(z_f.transpose(-1, -2)).transpose(-1, -2)  # [B, N, C_v, 5]
            zu_vec = stf5_contract_vec(
                wzv_mat[:, None, :, :, :], u_t.float()[:, :, :, None, :]
            )  # [B, N, N, C_v, 3]
            ret1 = torch.einsum("bijc,bijcd->bicd", w_edge_v * c_dz, zu_vec)

            wvt_v = self.l2_wvt(v_f.transpose(-1, -2)).transpose(-1, -2)  # [B, N, C_v, 3]
            tv_vec = stf5_contract_vec(
                t_stf.float()[:, :, :, None, :], wvt_v[:, None, :, :, :]
            )  # [B, N, N, C_v, 3]
            ret2_raw = torch.einsum("bijc,bijcd->bicd", w_edge_v * c_ez, tv_vec)
            ret2 = self.l2_wtv(ret2_raw.transpose(-1, -2)).transpose(-1, -2)
            dv = dv + self.l2_z_to_v_out((ret1 + ret2).transpose(-1, -2)).transpose(-1, -2)

        v = rms_norm_vector(v_f + g_vec[:, None, :, None] * dv, act_mask)
        if self.enable_l2:
            z = rms_norm_stf5(z_f + g_l2[:, None, :, None] * dz, act_mask)

        # 5. Active -> Fixed Cross-Attention at even blocks (1-indexed [2, 4, 6, 8])
        if self.has_cross:
            k_f, v_f_mem = cross_cache  # [B, F, H, D]
            fix_mask = static_ctx["fix_mask"]
            f_cnt = fix_mask.shape[1]
            anc_mask = act_mask[:, :, None] & fix_mask[:, None, :]

            h_ca = (1.0 + g_ca[:, None, :]) * self.norm_ca(h.float()) + b_ca[:, None, :]
            q_ca = _apply_lin(self.ca_q, h_ca, bf16).reshape(b, n, self.heads, self.head_dim)
            logits_ca = torch.einsum("bihd,bfhd->bhif", q_ca.float(), k_f.float()) / math.sqrt(
                self.head_dim
            )

            # Exact two-order sym_anchor MLP for anchor attention bias + directional anchor gates
            shared_node = (
                self.ca_h_proj(h_ca)[:, :, None, :] + self.ca_f_proj(static_ctx["h_f"])[:, None, :, :]
            )
            d_r_anc = static_ctx["d_r_anc"]
            d_p_anc = static_ctx["d_p_anc"]
            d_t_anc = static_ctx["d_t_anc"]
            d_pr_anc = static_ctx["d_probe_anc"]
            t_anc = t_scalar[:, None, None].expand(-1, n, f_cnt)
            roles_anc = act_is_ads.float()[:, :, None].expand(-1, -1, f_cnt)
            pr_valid = static_ctx["probe_valid"][:, None, None].expand(-1, n, f_cnt)
            pr_fp_anc = static_ctx["probe_fp_anc"]
            site_rp = static_ctx["site_geom_rp"]
            site_pr = sym_anchor_swap_site_geom(site_rp)

            base_t_rbf = static_ctx["rbf_t_anc"]
            g_rp = torch.cat(
                (
                    torch.stack(
                        (d_r_anc, d_p_anc, d_t_anc, d_pr_anc, t_anc, roles_anc, pr_fp_anc, pr_valid),
                        dim=-1,
                    ),
                    base_t_rbf,
                ),
                dim=-1,
            )
            g_pr = torch.cat(
                (
                    torch.stack(
                        (d_p_anc, d_r_anc, d_t_anc, d_pr_anc, t_anc, roles_anc, pr_fp_anc, pr_valid),
                        dim=-1,
                    ),
                    base_t_rbf,
                ),
                dim=-1,
            )
            hid_rp = shared_node + self.ca_site_proj(site_rp) + self.ca_geom_proj(g_rp)
            hid_pr = shared_node + self.ca_site_proj(site_pr) + self.ca_geom_proj(g_pr)
            out_rp = self.ca_sym_mlp(hid_rp)
            out_pr = self.ca_sym_mlp(hid_pr)
            b_ia = 0.5 * (out_rp[..., : self.heads] + out_pr[..., : self.heads])  # [B, N, F, H]
            anc_dir_rp = out_rp[..., self.heads :]
            anc_dir_pr = out_pr[..., self.heads :][..., _ANC_PR_PERM]
            anc_dir = 0.5 * (anc_dir_rp + anc_dir_pr)  # [B, N, F, 6]

            attn_ca = safe_masked_softmax(
                logits_ca + b_ia.permute(0, 3, 1, 2), anc_mask[:, None, :, :], dim=-1
            )
            ca_out = torch.einsum("bhif,bfhd->bihd", attn_ca, v_f_mem.float()).reshape(b, n, d)
            h = h + a_ca[:, None, :] * _apply_lin(self.ca_out, ca_out, bf16) * act_f

            # Directional anchor message into V
            anc_ads = act_is_ads[:, :, None, None].expand(-1, -1, f_cnt, 3)
            anc_w3 = torch.where(anc_ads, anc_dir[..., 3:6], anc_dir[..., 0:3]) * (
                static_ctx["env_t_anc"] * anc_mask.float()
            ).unsqueeze(-1)
            v_anc_t = torch.einsum("bif,bifd->bid", anc_w3[..., 0], static_ctx["u_t_anc"])
            v_anc_r = torch.einsum("bif,bifd->bid", anc_w3[..., 1], static_ctx["u_r_anc"])
            v_anc_p = torch.einsum("bif,bifd->bid", anc_w3[..., 2], static_ctx["u_p_anc"])
            # Inject symmetric (t, avg(r,p)) and anti-like? Wait: both v_anc_t and (v_anc_r + v_anc_p) are invariant to R<->P
            anc_vecs = torch.stack((v_anc_t, 0.5 * (v_anc_r + v_anc_p)), dim=-2)  # [B, N, 2, 3]
            dv_ca = self.ca_vec_proj(anc_vecs.transpose(-1, -2)).transpose(-1, -2)  # [B, N, C_v, 3]
            v = rms_norm_vector(v + g_vec[:, None, :, None] * dv_ca, act_mask)

            if self.enable_l2:
                z_rp = self.l2_ca_sym_mlp(F.silu(hid_rp))
                z_pr = self.l2_ca_sym_mlp(F.silu(hid_pr))[..., _ANC_PR_PERM]
                z_anc_dir = 0.5 * (z_rp + z_pr)
                z_w3 = torch.where(anc_ads, z_anc_dir[..., 3:6], z_anc_dir[..., 0:3]) * (
                    static_ctx["env_t_anc"] * anc_mask.float()
                ).unsqueeze(-1)
                z_anc_t = torch.einsum("bif,bifm->bim", z_w3[..., 0], static_ctx["t_t_anc"])
                z_anc_r = torch.einsum("bif,bifm->bim", z_w3[..., 1], static_ctx["t_r_anc"])
                z_anc_p = torch.einsum("bif,bifm->bim", z_w3[..., 2], static_ctx["t_p_anc"])
                anc_z_stack = torch.stack((z_anc_t, 0.5 * (z_anc_r + z_anc_p)), dim=-2)  # [B, N, 2, 5]
                dz_ca = self.l2_ca_z_proj(anc_z_stack.transpose(-1, -2)).transpose(-1, -2)
                z = rms_norm_stf5(z + g_l2[:, None, :, None] * dz_ca, act_mask)

        # 6. Invariant vector & tensor contractions feedback into H
        v_norm_s = torch.sqrt((v * v).sum(dim=-1) + 1e-8)  # [B, N, C_v]
        vv1 = _apply_lin(self.vec_inv_v1, v.transpose(-1, -2), bf16).transpose(-1, -2)
        vv2 = _apply_lin(self.vec_inv_v2, v.transpose(-1, -2), bf16).transpose(-1, -2)
        v_dot_s = (vv1 * vv2).sum(dim=-1)
        dh_inv = self.inv_to_h(torch.cat((v_norm_s, v_dot_s), dim=-1))
        if self.enable_l2:
            z_norm_s = torch.sqrt((z * z).sum(dim=-1) + 1e-8)
            zz1 = self.l2_inv_z1(z.transpose(-1, -2)).transpose(-1, -2)
            zz2 = self.l2_inv_z2(z.transpose(-1, -2)).transpose(-1, -2)
            z_dot_s = stf5_inner(zz1, zz2)
            dh_inv = dh_inv + self.l2_inv_to_h(torch.cat((z_norm_s, z_dot_s), dim=-1))
        h = h + dh_inv * act_f

        # 7. AdaLN-Zero scalar FFN
        h_ffn = (1.0 + g_ffn[:, None, :]) * self.norm_ffn(h.float()) + b_ffn[:, None, :]
        ffn_out = _mlp_2layer(h_ffn, self.ffn1, self.ffn2, bf16=bf16)
        h = h + a_ffn[:, None, :] * ffn_out * act_f

        return h, p, v, z


class EquivariantPBCFlowDiTv8C(nn.Module):
    """
    Hybrid E(3)-equivariant PBC Pair-Biased Flow-DiT for 3D Transition State Generation.
      - enable_l2=False: Coord3D-v8C-MidFlow (l_max=1 persistent polar vectors)
      - enable_l2=True : Coord3D-v8C-L2Flow (adds explicit l_max=2 symmetric-traceless rank-2 track)
    """

    def __init__(
        self,
        energy_scale_eV: float = 1.182003103467729,
        d_model: int = 256,
        heads: int = 4,
        d_pair: int = 64,
        c_v: int = 32,
        c_t: int = 16,
        ffn_dim: int = 1024,
        dynamic_blocks: int = 8,
        endpoint_blocks: int = 2,
        endpoint_ffn_dim: int = 512,
        fixed_blocks: int = 2,
        fixed_dim: int = 128,
        fixed_heads: int = 4,
        fixed_ffn_dim: int = 256,
        cross_blocks: tuple[int, ...] = (1, 3, 5, 7),
        num_rbf: int = 32,
        cutoff_A: float = 12.0,
        bulk_cutoff_A: float = 6.0,
        max_embedding: int = 119,
        eps: float = 0.10,
        tau_g: float = 0.10,
        force_scale_ads: float = 2.0,
        force_scale_surf: float = 0.20,
        enable_l2: bool = False,
        shift_radius: int = 1,
        precision_mode: str = "fp32",
    ):
        super().__init__()
        self.enable_l2 = bool(enable_l2)
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = self.d_model // self.heads
        self.d_pair = int(d_pair)
        self.c_v = int(c_v)
        self.c_t = int(c_t) if self.enable_l2 else 0
        self.dynamic_blocks = int(dynamic_blocks)
        self.cross_blocks = tuple(int(x) for x in cross_blocks)
        self.cutoff_A = float(cutoff_A)
        self.bulk_cutoff_A = float(bulk_cutoff_A)
        self.eps = float(eps)
        self.tau_g = float(tau_g)
        self.shift_radius = int(shift_radius)
        self.precision_mode = str(precision_mode)

        self.register_buffer(
            "mlip_energy_scale_eV", torch.tensor(float(energy_scale_eV), dtype=torch.float32)
        )
        self.register_buffer(
            "mlip_force_scale_ads", torch.tensor(float(force_scale_ads), dtype=torch.float32)
        )
        self.register_buffer(
            "mlip_force_scale_surf", torch.tensor(float(force_scale_surf), dtype=torch.float32)
        )

        self.rbf_main = SmoothRadialRBF(self.cutoff_A, num_rbf=num_rbf)
        self.rbf_bulk = SmoothRadialRBF(self.bulk_cutoff_A, num_rbf=num_rbf)

        # Shared element & role embeddings
        self.fixed_elem_emb = nn.Embedding(max_embedding, fixed_dim)
        self.fixed_encoder = nn.ModuleList(
            [
                FixedSlabBlock(dim=fixed_dim, heads=fixed_heads, ffn_dim=fixed_ffn_dim, num_rbf=num_rbf)
                for _ in range(fixed_blocks)
            ]
        )
        # Precomputed K_F, V_F projections for cross-attention blocks
        self.cross_kv_proj = nn.ModuleDict(
            {str(l_idx): nn.Linear(fixed_dim, 2 * d_model) for l_idx in self.cross_blocks}
        )

        self.act_elem_emb = nn.Embedding(max_embedding, d_model)
        self.role_emb = nn.Embedding(3, d_model)
        self.ep_desc_proj = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, d_model))
        self.ep_energy_proj = nn.Linear(1, d_model)
        self.endpoint_encoder = nn.ModuleList(
            [
                StaticEndpointBlock(dim=d_model, heads=heads, ffn_dim=endpoint_ffn_dim, num_rbf=num_rbf)
                for _ in range(endpoint_blocks)
            ]
        )
        self.ep_sym_fusion = nn.Linear(2 * d_model, d_model)

        # 6 Å anchor bulk context (BulkReg)
        self.bulk_elem_emb = nn.Embedding(max_embedding, d_model)
        self.bulk_rbf_proj = nn.Linear(num_rbf, d_model, bias=False)
        self.bulk_delta_rp_proj = _zero_linear(nn.Linear(d_model, d_model, bias=False))
        self.bulk_delta_t_proj = _zero_linear(nn.Linear(d_model, d_model, bias=False))
        self.bulk_combine_proj = nn.Linear(3 * d_model, d_model)

        # Time & node initialization
        self.time_emb = FourierTimeEmbedding(freq_dim=64, hidden_dim=d_model)
        self.node_time_proj = nn.Linear(64, d_model)
        # Dynamic & static node scalars: [probe_valid, probe_moved, rescue, dE_probe, log1p|F|, |x_t-M|, (x_t-M).n, r_norm, |r.n|] (9)
        self.node_dyn_proj = nn.Linear(9, d_model)
        # Symmetric (R,P) + (P,R) active-node bulk-normal geometry (3 each -> 6 -> average after nonlin)
        self.node_geom_ep_mlp = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, d_model))

        # Initial Pair MLP P^0: 4 RBFs (128) + 3 dots + 1 dd + 2 roles + 4 node_disp + 2 probe_fp + 3 flags + 2 ep_node = 128 + 15 + 64
        self.pair_ep_node_proj = nn.Linear(d_model, 32, bias=False)
        pair_in_dim = 4 * num_rbf + 15 + 2 * 32
        self.pair_init_mlp = nn.Sequential(
            nn.Linear(pair_in_dim, 128), nn.SiLU(), nn.Linear(128, d_pair)
        )

        # Initial Polar Vector V^0 generators (invariant coefficients -> C_v=32 vectors)
        # Coefficients for: r_disp (ep-ordered, C_v), x_disp (C_v), F_tilde (C_v), n_surf (C_v), anc_sym_ep (2*C_v)
        self.vec_init_ep_gate = nn.Linear(3 * d_model, c_v)
        self.vec_init_dyn_gate = nn.Linear(d_model, 2 * c_v)  # [x_disp, F_tilde]
        self.vec_init_anc_proj = nn.Linear(fixed_dim, c_v, bias=False)

        # Dynamic Flow-DiT blocks (l = 0..7)
        self.blocks = nn.ModuleList(
            [
                DynamicFlowDiTBlockv8C(
                    d_model=d_model,
                    heads=heads,
                    d_pair=d_pair,
                    c_v=c_v,
                    c_t=c_t,
                    ffn_dim=ffn_dim,
                    num_rbf=num_rbf,
                    fixed_dim=fixed_dim,
                    has_cross=(i in self.cross_blocks),
                    enable_l2=self.enable_l2,
                )
                for i in range(dynamic_blocks)
            ]
        )

        # Equivariant velocity readout head (zero-initialized output projections)
        self.vel_v_proj = _zero_linear(nn.Linear(c_v, 1, bias=False))
        self.vel_disp_mlp = nn.Sequential(
            nn.Linear(3 * d_model + 3, 128), nn.SiLU(), _zero_linear(nn.Linear(128, 2))
        )
        self.vel_force_mlp = nn.Sequential(
            nn.Linear(2 * d_model + 3, 128), nn.SiLU(), _zero_linear(nn.Linear(128, 2))
        )
        self.vel_anc_h_proj = nn.Linear(d_model, 64, bias=False)
        self.vel_anc_f_proj = nn.Linear(fixed_dim, 64, bias=False)
        self.vel_anc_site_proj = nn.Linear(5, 64, bias=False)
        self.vel_anc_geom_proj = nn.Linear(6 + num_rbf + 2, 64)
        self.vel_anc_out = nn.Sequential(nn.SiLU(), _zero_linear(nn.Linear(64, 6)))

        # L2Flow-only initialization & readout modules (under isolated RNG fork!)
        if self.enable_l2:
            with torch.random.fork_rng(devices=[]):
                self.l2_init_ep_gate = nn.Linear(3 * d_model, c_t)
                self.l2_init_dyn_gate = nn.Linear(d_model, 3 * c_t)  # [xx, FF, nn]
                self.l2_init_anc_proj = nn.Linear(fixed_dim, c_t, bias=False)
                self.l2_vel_v_sub = nn.Linear(c_v, c_t, bias=False)
                self.l2_vel_z_proj = _zero_linear(nn.Linear(c_t, 1, bias=False))

    def _use_bf16(self, x: torch.Tensor) -> bool:
        return self.precision_mode == "selective_bf16_fp32" and x.is_cuda

    def _compute_bulk_context(
        self, d_anc: torch.Tensor, fix_z: torch.Tensor, anc_mask: torch.Tensor, bf16: bool
    ) -> torch.Tensor:
        """6 Å Soft-MIC bulk context on active nodes [B, N, D] summing over fixed slab atoms."""
        rbf_b, env_b = self.rbf_bulk(d_anc)  # [B, N, F, 32], [B, N, F]
        w_f = _apply_lin(self.bulk_rbf_proj, rbf_b, bf16) * (env_b * anc_mask.float()).unsqueeze(
            -1
        )  # [B, N, F, D]
        f_emb = self.bulk_elem_emb(fix_z).float()  # [B, F, D]
        return torch.einsum("bifd,bfd->bid", w_f, f_emb)  # [B, N, D]

    def encode_static(self, batch: dict) -> dict:
        """
        Compute all static endpoint & fixed-slab geometric and neural encodings.
        """
        act_mask = batch["act_mask"]
        fix_mask = batch["fix_mask"]
        act_z = batch["act_z"]
        fix_z = batch["fix_z"]
        act_is_ads = batch["act_is_ads"]
        bf16 = self._use_bf16(batch["act_r"])

        # Branchless Gauss-Lagrange lattice reduction ensures basis-change equivariance
        pbc = batch["pbc"]
        red_cell = minkowski_reduce_cell_batch(batch["reduced_cell"], pbc)
        red_inv = torch.linalg.inv(red_cell.double()).float()

        b, n = act_z.shape
        f = fix_z.shape[1]
        pair_mask = (
            act_mask[:, :, None]
            & act_mask[:, None, :]
            & (~torch.eye(n, device=act_z.device, dtype=torch.bool)[None, :, :])
        )
        fix_pair_mask = (
            fix_mask[:, :, None]
            & fix_mask[:, None, :]
            & (~torch.eye(f, device=act_z.device, dtype=torch.bool)[None, :, :])
        )
        anc_mask = act_mask[:, :, None] & fix_mask[:, None, :]

        # 1. Fixed-slab static encoder (6 Å periodic local attention)
        d_ff, _, _ = centered_soft_mic_pairs(
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=False,
        )
        rbf_ff, env_ff = self.rbf_bulk(d_ff)
        h_f = self.fixed_elem_emb(fix_z).float() * fix_mask.unsqueeze(-1).float()
        for blk in self.fixed_encoder:
            h_f = blk(h_f, rbf_ff, env_ff, fix_mask, fix_pair_mask, bf16=bf16)

        cross_kv = {}
        for l_idx, proj in self.cross_kv_proj.items():
            kv = _apply_lin(proj, h_f, bf16).reshape(b, f, 2, self.heads, self.head_dim)
            cross_kv[int(l_idx)] = (kv[:, :, 0], kv[:, :, 1])

        # 2. Static Soft-MIC pair & anchor geometry for R, P, probe
        d_r_mob, u_r_mob, t_r_mob = centered_soft_mic_pairs(
            batch["act_r"],
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_p_mob, u_p_mob, t_p_mob = centered_soft_mic_pairs(
            batch["act_p"],
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_pr_mob, u_pr_mob, _ = centered_soft_mic_pairs(
            batch["act_probe"],
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=False,
        )

        d_r_anc, u_r_anc, t_r_anc = centered_soft_mic_bipartite(
            batch["act_r"],
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_p_anc, u_p_anc, t_p_anc = centered_soft_mic_bipartite(
            batch["act_p"],
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_pr_anc, u_pr_anc, _ = centered_soft_mic_bipartite(
            batch["act_probe"],
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=False,
        )
        d_m_anc, u_m_anc, _ = centered_soft_mic_bipartite(
            batch["act_m"],
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=False,
        )

        rbf_r_mob, _ = self.rbf_main(d_r_mob)
        rbf_p_mob, _ = self.rbf_main(d_p_mob)
        rbf_pr_mob, _ = self.rbf_main(d_pr_mob)

        # 3. Intrinsic periodic surface normal (O(3)-polar, basis-invariant, R<->P symmetric)
        n_surf = compute_intrinsic_surface_normal(
            u_m_anc, d_m_anc, act_is_ads, act_mask, fix_mask, cutoff_A=self.cutoff_A
        )

        # 4. Anchor site geometry + midpoint endpoint displacements (MIC-centered)
        site_geom_rp = compute_anchor_site_geometry_v8c(
            batch["act_r"],
            batch["act_p"],
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            n_surf,
            act_mask,
            fix_mask,
            shift_radius=self.shift_radius,
        )
        r_disp = (
            centered_mic_displacement(
                batch["act_r"] - batch["act_m"], red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_mask.unsqueeze(-1).float()
        )
        p_disp = (
            centered_mic_displacement(
                batch["act_p"] - batch["act_m"], red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_mask.unsqueeze(-1).float()
        )

        # 5. Normalized SafeProbe forces & force projections under Soft-MIC probe directions
        f_raw = batch["act_f_probe"].float() * act_mask.unsqueeze(-1).float()
        f_sq = (f_raw * f_raw).sum(dim=-1)
        f_norm = torch.sqrt(f_sq + 1e-16)
        s_f = torch.where(act_is_ads, self.mlip_force_scale_ads, self.mlip_force_scale_surf)
        p_valid = batch["probe_valid"].float()  # [B]
        f_tilde = (p_valid[:, None, None] * f_raw) / torch.sqrt(s_f * s_f + f_sq).unsqueeze(-1)
        f_tilde = f_tilde * act_mask.unsqueeze(-1).float()

        # Directional probe force projections on active-active & active-fixed pairs
        # proj = asinh((F_i . U_probe_ij) / 2.0) * probe_valid
        probe_fp_mob = (
            torch.arcsinh(torch.einsum("bid,bijd->bij", f_raw, u_pr_mob) * 0.5)
            * p_valid[:, None, None]
            * pair_mask.float()
        )
        probe_fp_mob_ji = (
            torch.arcsinh(torch.einsum("bjd,bijd->bij", f_raw, -u_pr_mob) * 0.5)
            * p_valid[:, None, None]
            * pair_mask.float()
        )
        probe_fp_anc = (
            torch.arcsinh(torch.einsum("bid,bifd->bif", f_raw, u_pr_anc) * 0.5)
            * p_valid[:, None, None]
            * anc_mask.float()
        )

        # 6. Shared-weight Static Endpoint Encoder on R & P
        role_id = torch.where(act_is_ads, torch.full_like(act_z, 2), torch.ones_like(act_z))
        base_node = (
            self.act_elem_emb(act_z).float() + self.role_emb(role_id).float()
        ) * act_mask.unsqueeze(-1).float()
        half_de = (0.5 * batch["dE_rxn"].float() / self.mlip_energy_scale_eV).unsqueeze(-1)  # [B, 1]
        e_enc_r = self.ep_energy_proj(-half_de)[:, None, :]
        e_enc_p = self.ep_energy_proj(half_de)[:, None, :]

        h_ep_r = (
            base_node + self.ep_desc_proj(batch["act_h_r"].float()) + e_enc_r
        ) * act_mask.unsqueeze(-1).float()
        h_ep_p = (
            base_node + self.ep_desc_proj(batch["act_h_p"].float()) + e_enc_p
        ) * act_mask.unsqueeze(-1).float()
        _, env_r_mob = self.rbf_main(d_r_mob)
        _, env_p_mob = self.rbf_main(d_p_mob)
        for blk in self.endpoint_encoder:
            h_ep_r = blk(h_ep_r, rbf_r_mob, env_r_mob, act_mask, pair_mask, bf16=bf16)
            h_ep_p = blk(h_ep_p, rbf_p_mob, env_p_mob, act_mask, pair_mask, bf16=bf16)
        e_sym = (
            _apply_lin(
                self.ep_sym_fusion,
                torch.cat((0.5 * (h_ep_r + h_ep_p), torch.abs(h_ep_r - h_ep_p)), dim=-1),
                bf16,
            )
            * act_mask.unsqueeze(-1).float()
        )

        # 7. Bulk anchor representations at R & P + R<->P symmetric node geom
        b_r = self._compute_bulk_context(d_r_anc, fix_z, anc_mask, bf16=bf16)
        b_p = self._compute_bulk_context(d_p_anc, fix_z, anc_mask, bf16=bf16)

        r_proj_n = (r_disp * n_surf[:, None, :]).sum(dim=-1)
        r_lat = r_disp - r_proj_n.unsqueeze(-1) * n_surf[:, None, :]
        ng_r = torch.stack(
            (
                torch.tanh(torch.sqrt((r_disp * r_disp).sum(dim=-1) + 1e-16) / 4.0),
                torch.tanh(r_proj_n / 4.0),
                torch.tanh(torch.sqrt((r_lat * r_lat).sum(dim=-1) + 1e-16) / 4.0),
            ),
            dim=-1,
        )
        p_proj_n = (p_disp * n_surf[:, None, :]).sum(dim=-1)
        p_lat = p_disp - p_proj_n.unsqueeze(-1) * n_surf[:, None, :]
        ng_p = torch.stack(
            (
                torch.tanh(torch.sqrt((p_disp * p_disp).sum(dim=-1) + 1e-16) / 4.0),
                torch.tanh(p_proj_n / 4.0),
                torch.tanh(torch.sqrt((p_lat * p_lat).sum(dim=-1) + 1e-16) / 4.0),
            ),
            dim=-1,
        )
        node_ep_geom_sym = (
            0.5
            * (self.node_geom_ep_mlp(ng_r) + self.node_geom_ep_mlp(ng_p))
            * act_mask.unsqueeze(-1).float()
        )

        return {
            "reduced_cell": red_cell,
            "reduced_inv": red_inv,
            "pbc": pbc,
            "act_mask": act_mask,
            "fix_mask": fix_mask,
            "act_is_ads": act_is_ads,
            "pair_mask": pair_mask,
            "anc_mask": anc_mask,
            "h_f": h_f,
            "cross_kv": cross_kv,
            "h_ep_r": h_ep_r,
            "h_ep_p": h_ep_p,
            "e_sym": e_sym,
            "b_r": b_r,
            "b_p": b_p,
            "d_r_mob": d_r_mob,
            "d_p_mob": d_p_mob,
            "d_pr_mob": d_pr_mob,
            "u_r_mob": u_r_mob,
            "u_p_mob": u_p_mob,
            "t_r_mob": t_r_mob,
            "t_p_mob": t_p_mob,
            "rbf_r_mob": rbf_r_mob,
            "rbf_p_mob": rbf_p_mob,
            "rbf_pr_mob": rbf_pr_mob,
            "d_r_anc": d_r_anc,
            "d_p_anc": d_p_anc,
            "d_probe_anc": d_pr_anc,
            "u_r_anc": u_r_anc,
            "u_p_anc": u_p_anc,
            "t_r_anc": t_r_anc,
            "t_p_anc": t_p_anc,
            "n_surf": n_surf,
            "site_geom_rp": site_geom_rp,
            "r_disp": r_disp,
            "p_disp": p_disp,
            "f_tilde": f_tilde,
            "f_norm_s": torch.arcsinh(f_norm / 2.0) * p_valid[:, None],
            "probe_valid": p_valid,
            "probe_moved": batch["probe_moved"].float(),
            "rescue_requested": batch["rescue_requested"].float(),
            "dE_probe_s": torch.arcsinh(batch["dE_probe"].float() / 5.0) * p_valid,
            "probe_fp_mob": probe_fp_mob,
            "probe_fp_mob_ji": probe_fp_mob_ji,
            "probe_fp_anc": probe_fp_anc,
            "node_ep_geom_sym": node_ep_geom_sym,
            "ng_r": ng_r,
            "ng_p": ng_p,
            "env_r_anc": self.rbf_main.envelope(d_r_anc),
            "env_p_anc": self.rbf_main.envelope(d_p_anc),
        }

    def forward(
        self,
        act_pos_t: torch.Tensor,
        time: torch.Tensor,
        batch: dict,
        static_ctx: dict | None = None,
    ) -> torch.Tensor:
        """Predict active-atom velocity [B, N, 3] in FP32."""
        if static_ctx is None:
            static_ctx = self.encode_static(batch)
        bf16 = self._use_bf16(act_pos_t)

        act_mask = static_ctx["act_mask"]
        fix_mask = static_ctx["fix_mask"]
        pair_mask = static_ctx["pair_mask"]
        anc_mask = static_ctx["anc_mask"]
        act_is_ads = static_ctx["act_is_ads"]
        red_cell = static_ctx["reduced_cell"]
        red_inv = static_ctx["reduced_inv"]
        pbc = static_ctx["pbc"]
        b, n, _ = act_pos_t.shape
        act_f = act_mask.unsqueeze(-1).float()
        pair_f = pair_mask.unsqueeze(-1).float()

        # 1. Dynamic geometry at X_t (strictly FP32)
        pos_f = act_pos_t.float() * act_f
        d_t_mob, u_t_mob, t_t_mob = centered_soft_mic_pairs(
            pos_f,
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_t_anc, u_t_anc, t_t_anc = centered_soft_mic_bipartite(
            pos_f,
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        rbf_t_mob, env_t_mob = self.rbf_main(d_t_mob)
        rbf_t_anc, env_t_anc = self.rbf_main(d_t_anc)

        # Update dynamic slice of local static_ctx view for cross-attention & readout
        dyn_ctx = dict(static_ctx)
        dyn_ctx["d_t_anc"] = d_t_anc
        dyn_ctx["u_t_anc"] = u_t_anc
        dyn_ctx["t_t_anc"] = t_t_anc
        dyn_ctx["rbf_t_anc"] = rbf_t_anc
        dyn_ctx["env_t_anc"] = env_t_anc

        # 2. Bulk context
        b_r, b_p = static_ctx["b_r"], static_ctx["b_p"]
        b_t = self._compute_bulk_context(d_t_anc, batch["fix_z"], anc_mask, bf16=bf16)
        b_bar = (b_r + b_p + b_t) / 3.0
        d_br = self.bulk_delta_rp_proj(b_r - b_bar)
        d_bp = self.bulk_delta_rp_proj(b_p - b_bar)
        d_bt = self.bulk_delta_t_proj(b_t - b_bar)
        bulk_sym = _apply_lin(
            self.bulk_combine_proj,
            torch.cat((b_bar, 0.5 * (d_br + d_bp) + d_bt, torch.abs(d_br - d_bp)), dim=-1),
            bf16,
        )

        # 3. X_t - M & initial H^0, P^0, V^0 (, Z^0)
        x_disp = (
            centered_mic_displacement(
                pos_f - batch["act_m"], red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_f
        )
        n_surf = static_ctx["n_surf"]
        x_norm = torch.sqrt((x_disp * x_disp).sum(dim=-1) + 1e-16)
        x_n = (x_disp * n_surf[:, None, :]).sum(dim=-1)
        dyn_scalars = torch.stack(
            (
                static_ctx["probe_valid"][:, None].expand(-1, n),
                static_ctx["probe_moved"][:, None].expand(-1, n),
                static_ctx["rescue_requested"][:, None].expand(-1, n),
                static_ctx["dE_probe_s"][:, None].expand(-1, n),
                static_ctx["f_norm_s"],
                torch.tanh(x_norm / 4.0),
                torch.tanh(x_n / 4.0),
                0.5 * (static_ctx["ng_r"][..., 0] + static_ctx["ng_p"][..., 0]),
                0.5 * (static_ctx["ng_r"][..., 1].abs() + static_ctx["ng_p"][..., 1].abs()),
            ),
            dim=-1,
        )
        e_t = self.time_emb(time.float())
        h = (
            static_ctx["e_sym"]
            + bulk_sym
            + static_ctx["node_ep_geom_sym"]
            + self.node_time_proj(e_t)[:, None, :]
            + self.node_dyn_proj(dyn_scalars)
        ) * act_f

        # Symmetrized Pair Initialization P^0
        u_r_mob, u_p_mob = static_ctx["u_r_mob"], static_ctx["u_p_mob"]
        c_rp_mob = (u_r_mob * u_p_mob).sum(dim=-1)
        c_rt_mob = (u_r_mob * u_t_mob).sum(dim=-1)
        c_pt_mob = (u_p_mob * u_t_mob).sum(dim=-1)
        dd_rp_mob = torch.tanh((static_ctx["d_p_mob"] - static_ctx["d_r_mob"]) / 4.0)
        roles_i = act_is_ads.float()[:, :, None].expand(-1, -1, n)
        roles_j = act_is_ads.float()[:, None, :].expand(-1, n, -1)
        pv_mob = static_ctx["probe_valid"][:, None, None].expand(-1, n, n)
        pm_mob = static_ctx["probe_moved"][:, None, None].expand(-1, n, n)
        res_mob = static_ctx["rescue_requested"][:, None, None].expand(-1, n, n)
        ni_r = static_ctx["ng_r"][..., 0][:, :, None].expand(-1, -1, n)
        nj_r = static_ctx["ng_r"][..., 0][:, None, :].expand(-1, n, -1)
        ni_p = static_ctx["ng_p"][..., 0][:, :, None].expand(-1, -1, n)
        nj_p = static_ctx["ng_p"][..., 0][:, None, :].expand(-1, n, -1)

        ep_i_r = self.pair_ep_node_proj(static_ctx["h_ep_r"])[:, :, None, :].expand(-1, -1, n, -1)
        ep_j_r = self.pair_ep_node_proj(static_ctx["h_ep_r"])[:, None, :, :].expand(-1, n, -1, -1)
        ep_i_p = self.pair_ep_node_proj(static_ctx["h_ep_p"])[:, :, None, :].expand(-1, -1, n, -1)
        ep_j_p = self.pair_ep_node_proj(static_ctx["h_ep_p"])[:, None, :, :].expand(-1, n, -1, -1)

        f_pair_rp = torch.cat(
            (
                static_ctx["rbf_r_mob"],
                static_ctx["rbf_p_mob"],
                rbf_t_mob,
                static_ctx["rbf_pr_mob"],
                torch.stack(
                    (
                        c_rp_mob,
                        c_rt_mob,
                        c_pt_mob,
                        dd_rp_mob,
                        roles_i,
                        roles_j,
                        ni_r,
                        nj_r,
                        ni_p,
                        nj_p,
                        static_ctx["probe_fp_mob"],
                        static_ctx["probe_fp_mob_ji"],
                        pv_mob,
                        pm_mob,
                        res_mob,
                    ),
                    dim=-1,
                ),
                ep_i_r,
                ep_j_p,
            ),
            dim=-1,
        )
        f_pair_pr = torch.cat(
            (
                static_ctx["rbf_p_mob"],
                static_ctx["rbf_r_mob"],
                rbf_t_mob,
                static_ctx["rbf_pr_mob"],
                torch.stack(
                    (
                        c_rp_mob,
                        c_pt_mob,
                        c_rt_mob,
                        -dd_rp_mob,
                        roles_i,
                        roles_j,
                        ni_p,
                        nj_p,
                        ni_r,
                        nj_r,
                        static_ctx["probe_fp_mob"],
                        static_ctx["probe_fp_mob_ji"],
                        pv_mob,
                        pm_mob,
                        res_mob,
                    ),
                    dim=-1,
                ),
                ep_i_p,
                ep_j_r,
            ),
            dim=-1,
        )
        p = (
            0.5
            * (
                _mlp_2layer(f_pair_rp, self.pair_init_mlp[0], self.pair_init_mlp[2], bf16=bf16)
                + _mlp_2layer(f_pair_pr, self.pair_init_mlp[0], self.pair_init_mlp[2], bf16=bf16)
            )
            * pair_f
        )

        # Initial Persistent Polar Vectors V^0 [B, N, C_v, 3]
        h_ep_r, h_ep_p = static_ctx["h_ep_r"], static_ctx["h_ep_p"]
        a_ep_r = self.vec_init_ep_gate(torch.cat((h, h_ep_r, h_ep_p), dim=-1))
        a_ep_p = self.vec_init_ep_gate(torch.cat((h, h_ep_p, h_ep_r), dim=-1))
        dyn_gates = self.vec_init_dyn_gate(h)
        g_xd, g_ft = torch.split(dyn_gates, self.c_v, dim=-1)

        # Static anchor summary (symmetric across R, P, t envelopes)
        n_fix_sqrt = torch.sqrt(fix_mask.float().sum(dim=-1).clamp_min(1.0))[:, None, None, None]
        anc_h = self.vec_init_anc_proj(static_ctx["h_f"])  # [B, F, C_v]
        w_at = env_t_anc * anc_mask.float()
        w_ar = static_ctx["env_r_anc"] * anc_mask.float()
        w_ap = static_ctx["env_p_anc"] * anc_mask.float()
        v_anc_init = (
            torch.einsum("bif,bfc,bifd->bicd", w_at, anc_h, u_t_anc)
            + 0.5 * torch.einsum("bif,bfc,bifd->bicd", w_ar, anc_h, static_ctx["u_r_anc"])
            + 0.5 * torch.einsum("bif,bfc,bifd->bicd", w_ap, anc_h, static_ctx["u_p_anc"])
        ) / n_fix_sqrt

        v = (
            a_ep_r.unsqueeze(-1) * static_ctx["r_disp"].unsqueeze(-2)
            + a_ep_p.unsqueeze(-1) * static_ctx["p_disp"].unsqueeze(-2)
            + g_xd.unsqueeze(-1) * x_disp.unsqueeze(-2)
            + g_ft.unsqueeze(-1) * static_ctx["f_tilde"].unsqueeze(-2)
            + v_anc_init
        )
        v = rms_norm_vector(v, act_mask)

        z = None
        if self.enable_l2:
            z_ep_r = self.l2_init_ep_gate(torch.cat((h, h_ep_r, h_ep_p), dim=-1))
            z_ep_p = self.l2_init_ep_gate(torch.cat((h, h_ep_p, h_ep_r), dim=-1))
            z_dg = self.l2_init_dyn_gate(h)
            zx, zf, zn = torch.split(z_dg, self.c_t, dim=-1)
            anc_hz = self.l2_init_anc_proj(static_ctx["h_f"])  # [B, F, C_T]
            z_anc_init = (
                torch.einsum("bif,bfc,bifm->bicm", w_at, anc_hz, t_t_anc)
                + 0.5 * torch.einsum("bif,bfc,bifm->bicm", w_ar, anc_hz, static_ctx["t_r_anc"])
                + 0.5 * torch.einsum("bif,bfc,bifm->bicm", w_ap, anc_hz, static_ctx["t_p_anc"])
            ) / n_fix_sqrt

            z_rr = vec_outer_stf5(static_ctx["r_disp"], static_ctx["r_disp"]).unsqueeze(-2)
            z_pp = vec_outer_stf5(static_ctx["p_disp"], static_ctx["p_disp"]).unsqueeze(-2)
            z_xx = vec_outer_stf5(x_disp, x_disp).unsqueeze(-2)
            z_ff = vec_outer_stf5(static_ctx["f_tilde"], static_ctx["f_tilde"]).unsqueeze(-2)
            z_nn = vec_outer_stf5(n_surf, n_surf)[:, None, None, :]
            z = (
                z_ep_r.unsqueeze(-1) * z_rr
                + z_ep_p.unsqueeze(-1) * z_pp
                + zx.unsqueeze(-1) * z_xx
                + zf.unsqueeze(-1) * z_ff
                + zn.unsqueeze(-1) * z_nn
                + z_anc_init
            )
            z = rms_norm_stf5(z, act_mask)

        # 4. Eight Dynamic Flow-DiT Blocks
        cross_kv = static_ctx["cross_kv"]
        for l_idx, blk in enumerate(self.blocks):
            h, p, v, z = blk(
                h=h,
                p=p,
                v=v,
                z=z,
                e_t=e_t,
                act_mask=act_mask,
                act_is_ads=act_is_ads,
                pair_mask=pair_mask,
                rbf_t=rbf_t_mob,
                env_t=env_t_mob,
                u_t=u_t_mob,
                t_stf=t_t_mob,
                static_ctx=dyn_ctx,
                cross_cache=cross_kv.get(l_idx),
                t_scalar=time.float(),
                bf16=bf16,
            )

        # 5. Equivariant Velocity Readout Head (strictly FP32)
        v_learned = self.vel_v_proj(v.transpose(-1, -2)).squeeze(-1)  # [B, N, 3]

        f_act_sc = torch.stack(
            (
                static_ctx["f_norm_s"],
                torch.arcsinh(
                    (static_ctx["f_tilde"] * (static_ctx["r_disp"] - static_ctx["p_disp"])).sum(dim=-1)
                    * 0.5
                ).abs(),
                static_ctx["probe_valid"][:, None].expand(-1, n),
            ),
            dim=-1,
        )
        disp_ar = self.vel_disp_mlp(torch.cat((h, h_ep_r, h_ep_p, f_act_sc), dim=-1))
        disp_ap = self.vel_disp_mlp(torch.cat((h, h_ep_p, h_ep_r, f_act_sc), dim=-1))
        ar = torch.where(act_is_ads, disp_ar[..., 1], disp_ar[..., 0]).unsqueeze(-1)
        ap = torch.where(act_is_ads, disp_ap[..., 1], disp_ap[..., 0]).unsqueeze(-1)
        v_disp = ar * static_ctx["r_disp"] + ap * static_ctx["p_disp"]

        fc = self.vel_force_mlp(torch.cat((h, static_ctx["e_sym"], f_act_sc), dim=-1))
        v_force = torch.where(act_is_ads, fc[..., 1], fc[..., 0]).unsqueeze(-1) * static_ctx["f_tilde"]

        # Symmetric anchor readout over fixed atoms
        f_cnt = fix_mask.shape[1]
        shared_vel_anc = (
            self.vel_anc_h_proj(h)[:, :, None, :]
            + self.vel_anc_f_proj(static_ctx["h_f"])[:, None, :, :]
        )
        t_anc = time.float()[:, None, None].expand(-1, n, f_cnt)
        roles_anc = act_is_ads.float()[:, :, None].expand(-1, -1, f_cnt)
        pv_anc = static_ctx["probe_valid"][:, None, None].expand(-1, n, f_cnt)
        site_rp = static_ctx["site_geom_rp"]
        site_pr = sym_anchor_swap_site_geom(site_rp)
        g_va_rp = torch.cat(
            (
                torch.stack(
                    (
                        static_ctx["d_r_anc"],
                        static_ctx["d_p_anc"],
                        d_t_anc,
                        static_ctx["d_probe_anc"],
                        t_anc,
                        roles_anc,
                        static_ctx["probe_fp_anc"],
                        pv_anc,
                    ),
                    dim=-1,
                ),
                rbf_t_anc,
            ),
            dim=-1,
        )
        g_va_pr = torch.cat(
            (
                torch.stack(
                    (
                        static_ctx["d_p_anc"],
                        static_ctx["d_r_anc"],
                        d_t_anc,
                        static_ctx["d_probe_anc"],
                        t_anc,
                        roles_anc,
                        static_ctx["probe_fp_anc"],
                        pv_anc,
                    ),
                    dim=-1,
                ),
                rbf_t_anc,
            ),
            dim=-1,
        )
        va_rp = self.vel_anc_out(
            shared_vel_anc + self.vel_anc_site_proj(site_rp) + self.vel_anc_geom_proj(g_va_rp)
        )
        va_pr = self.vel_anc_out(
            shared_vel_anc + self.vel_anc_site_proj(site_pr) + self.vel_anc_geom_proj(g_va_pr)
        )[..., _ANC_PR_PERM]
        va_sym = 0.5 * (va_rp + va_pr)
        va_3 = torch.where(
            act_is_ads[:, :, None, None].expand(-1, -1, f_cnt, 3), va_sym[..., 3:6], va_sym[..., 0:3]
        )
        anc_gate = (env_t_anc * anc_mask.float()).unsqueeze(-1)
        va_3 = va_3 * anc_gate
        denom_anc = anc_gate.squeeze(-1).sum(dim=-1, keepdim=True).clamp_min(1.0)
        v_anc_out = (
            torch.einsum("bif,bifd->bid", va_3[..., 0], u_t_anc)
            + torch.einsum("bif,bifd->bid", va_3[..., 1], static_ctx["u_r_anc"])
            + torch.einsum("bif,bifd->bid", va_3[..., 2], static_ctx["u_p_anc"])
        ) / denom_anc

        vel = v_learned + v_disp + v_force + v_anc_out
        if self.enable_l2:
            v_sub = self.l2_vel_v_sub(v.transpose(-1, -2)).transpose(-1, -2)  # [B, N, C_T, 3]
            zv_vec = stf5_contract_vec(z, v_sub)  # [B, N, C_T, 3]
            vel = vel + self.l2_vel_z_proj(zv_vec.transpose(-1, -2)).squeeze(-1)

        return vel * act_f


def make_coord3d_v8c_model(
    enable_l2: bool = False,
    device: str | torch.device = "cpu",
    energy_scale_eV: float = 1.182003103467729,
    precision_mode: str = "fp32",
    shift_radius: int = 1,
    seed: int | None = None,
    **kwargs,
) -> EquivariantPBCFlowDiTv8C:
    """Build MidFlow or L2Flow with identical shared initialization when seed is provided."""
    ctx = torch.random.fork_rng(devices=[]) if seed is not None else nullcontext()
    with ctx:
        if seed is not None:
            torch.manual_seed(int(seed))
        model = EquivariantPBCFlowDiTv8C(
            energy_scale_eV=float(energy_scale_eV),
            enable_l2=bool(enable_l2),
            precision_mode=str(precision_mode),
            shift_radius=int(shift_radius),
            **kwargs,
        )
    return model.to(device).float()


class EquivariantPBCFlowDiTv9ARes(EquivariantPBCFlowDiTv8C):
    """L2Flow residual refinement initialized from frozen NFE5 proposal Q + DPA4(Q)."""

    def __init__(
        self,
        energy_scale_eV: float = 1.182003103467729,
        enable_l2: bool = True,
        precision_mode: str = "fp32",
        shift_radius: int = 1,
        **kwargs,
    ):
        super().__init__(
            energy_scale_eV=float(energy_scale_eV),
            enable_l2=bool(enable_l2),
            precision_mode=str(precision_mode),
            shift_radius=int(shift_radius),
            **kwargs,
        )
        d = int(self.d_model)
        num_rbf = int(kwargs.get("num_rbf", 32))

        # Q geometry & DPA4(Q) conditioning modules
        # q_node_mlp: [h_q(64), q_m_geom(3), xq_norm(1), xq_n(1), q_valid(1), q_moved(1), dE_q_s(1), fq_norm_s(1), fq_qm_align(1)] = 74
        self.q_node_mlp = nn.Sequential(
            nn.Linear(74, 128),
            nn.SiLU(),
            nn.Linear(128, d),
        )
        self.q_bulk_proj = nn.Linear(2 * d, d)
        # q_pair_mlp: [rbf_q_mob(num_rbf), c_qt(1), c_qrp_sym(1), c_qrp_diff(1), q_fp_mob(1), q_fp_ji(1), q_valid(1), q_moved(1)] = num_rbf + 7
        self.q_pair_mlp = nn.Sequential(
            nn.Linear(num_rbf + 7, int(self.d_pair)),
            nn.SiLU(),
            nn.Linear(int(self.d_pair), int(self.d_pair)),
        )
        self.q_vec_gate = nn.Linear(d, 3 * int(self.c_v))
        if self.enable_l2:
            self.q_z_gate = nn.Linear(d, 3 * int(self.c_t))
        self.q_vel_force_mlp = nn.Sequential(
            nn.Linear(2 * d + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        self.q_vel_disp_mlp = nn.Sequential(
            nn.Linear(2 * d + 6, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )

    def encode_static(self, batch: dict) -> dict:
        ctx = super().encode_static(batch)
        act_mask = ctx["act_mask"]
        fix_mask = ctx["fix_mask"]
        pair_mask = ctx["pair_mask"]
        anc_mask = ctx["anc_mask"]
        act_is_ads = ctx["act_is_ads"]
        red_cell = ctx["reduced_cell"]
        red_inv = ctx["reduced_inv"]
        pbc = ctx["pbc"]
        bf16 = self._use_bf16(batch["act_r"])
        act_f = act_mask.unsqueeze(-1).float()
        n = act_mask.shape[1]

        act_q = batch["act_q"].float() * act_f
        act_q_eval = batch["act_q_eval"].float() * act_f
        q_m_disp = (
            centered_mic_displacement(
                act_q - batch["act_m"].float(), red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_f
        )

        d_q_mob, u_q_mob, _ = centered_soft_mic_pairs(
            act_q_eval,
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=False,
        )
        d_q_anc, u_q_anc, _ = centered_soft_mic_bipartite(
            act_q_eval,
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=False,
        )
        rbf_q_mob, _ = self.rbf_main(d_q_mob)
        b_q = self._compute_bulk_context(d_q_anc, batch["fix_z"], anc_mask, bf16=bf16)

        n_surf = ctx["n_surf"]
        qm_n = (q_m_disp * n_surf[:, None, :]).sum(dim=-1)
        qm_lat = q_m_disp - qm_n.unsqueeze(-1) * n_surf[:, None, :]
        q_m_geom = torch.stack(
            (
                torch.tanh(torch.sqrt((q_m_disp * q_m_disp).sum(dim=-1) + 1e-16) / 4.0),
                torch.tanh(qm_n / 4.0),
                torch.tanh(torch.sqrt((qm_lat * qm_lat).sum(dim=-1) + 1e-16) / 4.0),
            ),
            dim=-1,
        )

        fq_raw = batch["act_f_q"].float() * act_f
        fq_sq = (fq_raw * fq_raw).sum(dim=-1)
        fq_norm = torch.sqrt(fq_sq + 1e-16)
        s_f = torch.where(act_is_ads, self.mlip_force_scale_ads, self.mlip_force_scale_surf)
        qv = batch["q_valid"].float()  # [B]
        fq_tilde_raw = (
            (qv[:, None, None] * fq_raw) / torch.sqrt(s_f * s_f + fq_sq).unsqueeze(-1) * act_f
        )
        fq_norm_s_raw = torch.arcsinh(fq_norm / 2.0) * qv[:, None]
        dE_q_s_raw = torch.arcsinh(batch["dE_q"].float() / 5.0) * qv
        h_q_raw = batch["act_h_q"].float() * qv[:, None, None] * act_f

        q_fp_mob_raw = (
            torch.arcsinh(torch.einsum("bid,bijd->bij", fq_raw, u_q_mob) * 0.5)
            * qv[:, None, None]
            * pair_mask.float()
        )
        q_fp_mob_ji_raw = (
            torch.arcsinh(torch.einsum("bjd,bijd->bij", fq_raw, -u_q_mob) * 0.5)
            * qv[:, None, None]
            * pair_mask.float()
        )

        ctx.update(
            {
                "act_q": act_q,
                "q_m_disp": q_m_disp,
                "q_m_geom": q_m_geom,
                "u_q_mob": u_q_mob,
                "rbf_q_mob": rbf_q_mob,
                "b_q": b_q,
                "q_valid": qv,
                "q_moved": batch["q_moved"].float(),
                "h_q_raw": h_q_raw,
                "fq_tilde_raw": fq_tilde_raw,
                "fq_norm_s_raw": fq_norm_s_raw,
                "dE_q_s_raw": dE_q_s_raw,
                "q_fp_mob_raw": q_fp_mob_raw,
                "q_fp_mob_ji_raw": q_fp_mob_ji_raw,
                "q_sc_dim": n,
            }
        )
        return ctx

    def forward(
        self,
        act_pos_t: torch.Tensor,
        time: torch.Tensor,
        batch: dict,
        static_ctx: dict | None = None,
    ) -> torch.Tensor:
        if static_ctx is None:
            static_ctx = self.encode_static(batch)
        bf16 = self._use_bf16(act_pos_t)

        act_mask = static_ctx["act_mask"]
        fix_mask = static_ctx["fix_mask"]
        pair_mask = static_ctx["pair_mask"]
        anc_mask = static_ctx["anc_mask"]
        act_is_ads = static_ctx["act_is_ads"]
        red_cell = static_ctx["reduced_cell"]
        red_inv = static_ctx["reduced_inv"]
        pbc = static_ctx["pbc"]
        b, n, _ = act_pos_t.shape
        act_f = act_mask.unsqueeze(-1).float()
        pair_f = pair_mask.unsqueeze(-1).float()

        kq = act_pos_t.new_ones((b,), dtype=torch.float32)
        kq_n = kq[:, None]
        kq_nv = kq[:, None, None]

        qv_eff = static_ctx["q_valid"] * kq
        h_q_eff = static_ctx["h_q_raw"] * kq_nv
        fq_tilde_eff = static_ctx["fq_tilde_raw"] * kq_nv
        fq_norm_eff = static_ctx["fq_norm_s_raw"] * kq_n
        dE_q_eff = static_ctx["dE_q_s_raw"] * kq
        q_fp_mob = static_ctx["q_fp_mob_raw"] * kq_nv
        q_fp_mob_ji = static_ctx["q_fp_mob_ji_raw"] * kq_nv

        # 1. Dynamic geometry at X_t
        pos_f = act_pos_t.float() * act_f
        d_t_mob, u_t_mob, t_t_mob = centered_soft_mic_pairs(
            pos_f,
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_t_anc, u_t_anc, t_t_anc = centered_soft_mic_bipartite(
            pos_f,
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        rbf_t_mob, env_t_mob = self.rbf_main(d_t_mob)
        rbf_t_anc, env_t_anc = self.rbf_main(d_t_anc)

        dyn_ctx = dict(static_ctx)
        dyn_ctx["d_t_anc"] = d_t_anc
        dyn_ctx["u_t_anc"] = u_t_anc
        dyn_ctx["t_t_anc"] = t_t_anc
        dyn_ctx["rbf_t_anc"] = rbf_t_anc
        dyn_ctx["env_t_anc"] = env_t_anc

        # 2. BulkReg (preserving M/R/P + adding symmetric Q bulk delta)
        b_r, b_p, b_q = static_ctx["b_r"], static_ctx["b_p"], static_ctx["b_q"]
        b_t = self._compute_bulk_context(d_t_anc, batch["fix_z"], anc_mask, bf16=bf16)
        b_bar = (b_r + b_p + b_t) / 3.0
        d_br = self.bulk_delta_rp_proj(b_r - b_bar)
        d_bp = self.bulk_delta_rp_proj(b_p - b_bar)
        d_bt = self.bulk_delta_t_proj(b_t - b_bar)
        bulk_sym = _apply_lin(
            self.bulk_combine_proj,
            torch.cat((b_bar, 0.5 * (d_br + d_bp) + d_bt, torch.abs(d_br - d_bp)), dim=-1),
            bf16,
        )
        q_bulk_sym = self.q_bulk_proj(
            torch.cat((b_q - 0.5 * (b_r + b_p), torch.abs(b_r - b_p)), dim=-1)
        )

        # 3. X_t - M (v8C symmetry) & X_t - Q (residual) -> initial H^0, P^0, V^0, Z^0
        x_disp = (
            centered_mic_displacement(
                pos_f - batch["act_m"].float(), red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_f
        )
        x_q_disp = (
            centered_mic_displacement(
                pos_f - static_ctx["act_q"], red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_f
        )
        n_surf = static_ctx["n_surf"]
        x_norm = torch.sqrt((x_disp * x_disp).sum(dim=-1) + 1e-16)
        x_n = (x_disp * n_surf[:, None, :]).sum(dim=-1)
        dyn_scalars = torch.stack(
            (
                static_ctx["probe_valid"][:, None].expand(-1, n),
                static_ctx["probe_moved"][:, None].expand(-1, n),
                static_ctx["rescue_requested"][:, None].expand(-1, n),
                static_ctx["dE_probe_s"][:, None].expand(-1, n),
                static_ctx["f_norm_s"],
                torch.tanh(x_norm / 4.0),
                torch.tanh(x_n / 4.0),
                0.5 * (static_ctx["ng_r"][..., 0] + static_ctx["ng_p"][..., 0]),
                0.5 * (static_ctx["ng_r"][..., 1].abs() + static_ctx["ng_p"][..., 1].abs()),
            ),
            dim=-1,
        )
        xq_norm = torch.sqrt((x_q_disp * x_q_disp).sum(dim=-1) + 1e-16)
        xq_n = (x_q_disp * n_surf[:, None, :]).sum(dim=-1)
        fq_qm_align = torch.arcsinh((fq_tilde_eff * static_ctx["q_m_disp"]).sum(dim=-1) * 0.5)
        q_node_in = torch.cat(
            (
                h_q_eff,
                static_ctx["q_m_geom"],
                torch.stack(
                    (
                        torch.tanh(xq_norm / 4.0),
                        torch.tanh(xq_n / 4.0),
                        qv_eff[:, None].expand(-1, n),
                        static_ctx["q_moved"][:, None].expand(-1, n),
                        dE_q_eff[:, None].expand(-1, n),
                        fq_norm_eff,
                        fq_qm_align,
                    ),
                    dim=-1,
                ),
            ),
            dim=-1,
        )

        e_t = self.time_emb(time.float())
        h = (
            static_ctx["e_sym"]
            + bulk_sym
            + q_bulk_sym
            + static_ctx["node_ep_geom_sym"]
            + self.node_time_proj(e_t)[:, None, :]
            + self.node_dyn_proj(dyn_scalars)
            + self.q_node_mlp(q_node_in)
        ) * act_f

        # Symmetrized Pair Initialization P^0 + Q_eval physics pair injection
        u_r_mob, u_p_mob, u_q_mob = static_ctx["u_r_mob"], static_ctx["u_p_mob"], static_ctx["u_q_mob"]
        c_rp_mob = (u_r_mob * u_p_mob).sum(dim=-1)
        c_rt_mob = (u_r_mob * u_t_mob).sum(dim=-1)
        c_pt_mob = (u_p_mob * u_t_mob).sum(dim=-1)
        c_qt_mob = (u_q_mob * u_t_mob).sum(dim=-1)
        c_qr_mob = (u_q_mob * u_r_mob).sum(dim=-1)
        c_qp_mob = (u_q_mob * u_p_mob).sum(dim=-1)

        dd_rp_mob = torch.tanh((static_ctx["d_p_mob"] - static_ctx["d_r_mob"]) / 4.0)
        roles_i = act_is_ads.float()[:, :, None].expand(-1, -1, n)
        roles_j = act_is_ads.float()[:, None, :].expand(-1, n, -1)
        pv_mob = static_ctx["probe_valid"][:, None, None].expand(-1, n, n)
        pm_mob = static_ctx["probe_moved"][:, None, None].expand(-1, n, n)
        res_mob = static_ctx["rescue_requested"][:, None, None].expand(-1, n, n)
        ni_r = static_ctx["ng_r"][..., 0][:, :, None].expand(-1, -1, n)
        nj_r = static_ctx["ng_r"][..., 0][:, None, :].expand(-1, n, -1)
        ni_p = static_ctx["ng_p"][..., 0][:, :, None].expand(-1, -1, n)
        nj_p = static_ctx["ng_p"][..., 0][:, None, :].expand(-1, n, -1)

        ep_i_r = self.pair_ep_node_proj(static_ctx["h_ep_r"])[:, :, None, :].expand(-1, -1, n, -1)
        ep_j_r = self.pair_ep_node_proj(static_ctx["h_ep_r"])[:, None, :, :].expand(-1, n, -1, -1)
        ep_i_p = self.pair_ep_node_proj(static_ctx["h_ep_p"])[:, :, None, :].expand(-1, -1, n, -1)
        ep_j_p = self.pair_ep_node_proj(static_ctx["h_ep_p"])[:, None, :, :].expand(-1, n, -1, -1)

        f_pair_rp = torch.cat(
            (
                static_ctx["rbf_r_mob"],
                static_ctx["rbf_p_mob"],
                rbf_t_mob,
                static_ctx["rbf_pr_mob"],
                torch.stack(
                    (
                        c_rp_mob,
                        c_rt_mob,
                        c_pt_mob,
                        dd_rp_mob,
                        roles_i,
                        roles_j,
                        ni_r,
                        nj_r,
                        ni_p,
                        nj_p,
                        static_ctx["probe_fp_mob"],
                        static_ctx["probe_fp_mob_ji"],
                        pv_mob,
                        pm_mob,
                        res_mob,
                    ),
                    dim=-1,
                ),
                ep_i_r,
                ep_j_p,
            ),
            dim=-1,
        )
        f_pair_pr = torch.cat(
            (
                static_ctx["rbf_p_mob"],
                static_ctx["rbf_r_mob"],
                rbf_t_mob,
                static_ctx["rbf_pr_mob"],
                torch.stack(
                    (
                        c_rp_mob,
                        c_pt_mob,
                        c_rt_mob,
                        -dd_rp_mob,
                        roles_i,
                        roles_j,
                        ni_p,
                        nj_p,
                        ni_r,
                        nj_r,
                        static_ctx["probe_fp_mob"],
                        static_ctx["probe_fp_mob_ji"],
                        pv_mob,
                        pm_mob,
                        res_mob,
                    ),
                    dim=-1,
                ),
                ep_i_p,
                ep_j_r,
            ),
            dim=-1,
        )
        q_pair_in = torch.cat(
            (
                static_ctx["rbf_q_mob"],
                torch.stack(
                    (
                        c_qt_mob,
                        0.5 * (c_qr_mob + c_qp_mob),
                        torch.abs(c_qr_mob - c_qp_mob),
                        q_fp_mob,
                        q_fp_mob_ji,
                        qv_eff[:, None, None].expand(-1, n, n),
                        static_ctx["q_moved"][:, None, None].expand(-1, n, n),
                    ),
                    dim=-1,
                ),
            ),
            dim=-1,
        )
        p = (
            0.5
            * (
                _mlp_2layer_safe(self.pair_init_mlp, f_pair_rp, bf16=bf16)
                + _mlp_2layer_safe(self.pair_init_mlp, f_pair_pr, bf16=bf16)
            )
            + self.q_pair_mlp(q_pair_in)
        ) * pair_f

        # Initial Persistent Polar Vectors V^0 + Q & DPA4(Q) vectors
        h_ep_r, h_ep_p = static_ctx["h_ep_r"], static_ctx["h_ep_p"]
        a_ep_r = self.vec_init_ep_gate(torch.cat((h, h_ep_r, h_ep_p), dim=-1))
        a_ep_p = self.vec_init_ep_gate(torch.cat((h, h_ep_p, h_ep_r), dim=-1))
        dyn_gates = self.vec_init_dyn_gate(h)
        g_xd, g_ft = torch.split(dyn_gates, self.c_v, dim=-1)
        qg_m, qg_x, qg_f = torch.split(self.q_vec_gate(h), self.c_v, dim=-1)

        n_fix_sqrt = torch.sqrt(fix_mask.float().sum(dim=-1).clamp_min(1.0))[:, None, None, None]
        anc_h = self.vec_init_anc_proj(static_ctx["h_f"])
        w_at = env_t_anc * anc_mask.float()
        w_ar = static_ctx["env_r_anc"] * anc_mask.float()
        w_ap = static_ctx["env_p_anc"] * anc_mask.float()
        v_anc_init = (
            torch.einsum("bif,bfc,bifd->bicd", w_at, anc_h, u_t_anc)
            + 0.5 * torch.einsum("bif,bfc,bifd->bicd", w_ar, anc_h, static_ctx["u_r_anc"])
            + 0.5 * torch.einsum("bif,bfc,bifd->bicd", w_ap, anc_h, static_ctx["u_p_anc"])
        ) / n_fix_sqrt

        v = (
            a_ep_r.unsqueeze(-1) * static_ctx["r_disp"].unsqueeze(-2)
            + a_ep_p.unsqueeze(-1) * static_ctx["p_disp"].unsqueeze(-2)
            + g_xd.unsqueeze(-1) * x_disp.unsqueeze(-2)
            + g_ft.unsqueeze(-1) * static_ctx["f_tilde"].unsqueeze(-2)
            + qg_m.unsqueeze(-1) * static_ctx["q_m_disp"].unsqueeze(-2)
            + qg_x.unsqueeze(-1) * x_q_disp.unsqueeze(-2)
            + qg_f.unsqueeze(-1) * fq_tilde_eff.unsqueeze(-2)
            + v_anc_init
        )
        v = rms_norm_vector(v, act_mask)

        z = None
        if self.enable_l2:
            z_ep_r = self.l2_init_ep_gate(torch.cat((h, h_ep_r, h_ep_p), dim=-1))
            z_ep_p = self.l2_init_ep_gate(torch.cat((h, h_ep_p, h_ep_r), dim=-1))
            z_dg = self.l2_init_dyn_gate(h)
            zx, zf, zn = torch.split(z_dg, self.c_t, dim=-1)
            zqg_m, zqg_x, zqg_f = torch.split(self.q_z_gate(h), self.c_t, dim=-1)
            anc_hz = self.l2_init_anc_proj(static_ctx["h_f"])
            z_anc_init = (
                torch.einsum("bif,bfc,bifm->bicm", w_at, anc_hz, t_t_anc)
                + 0.5 * torch.einsum("bif,bfc,bifm->bicm", w_ar, anc_hz, static_ctx["t_r_anc"])
                + 0.5 * torch.einsum("bif,bfc,bifm->bicm", w_ap, anc_hz, static_ctx["t_p_anc"])
            ) / n_fix_sqrt

            z_rr = vec_outer_stf5(static_ctx["r_disp"], static_ctx["r_disp"]).unsqueeze(-2)
            z_pp = vec_outer_stf5(static_ctx["p_disp"], static_ctx["p_disp"]).unsqueeze(-2)
            z_xx = vec_outer_stf5(x_disp, x_disp).unsqueeze(-2)
            z_ff = vec_outer_stf5(static_ctx["f_tilde"], static_ctx["f_tilde"]).unsqueeze(-2)
            z_nn = vec_outer_stf5(n_surf, n_surf)[:, None, None, :]
            z_qm = vec_outer_stf5(static_ctx["q_m_disp"], static_ctx["q_m_disp"]).unsqueeze(-2)
            z_xq = vec_outer_stf5(x_q_disp, x_q_disp).unsqueeze(-2)
            z_fq = vec_outer_stf5(fq_tilde_eff, fq_tilde_eff).unsqueeze(-2)
            z = (
                z_ep_r.unsqueeze(-1) * z_rr
                + z_ep_p.unsqueeze(-1) * z_pp
                + zx.unsqueeze(-1) * z_xx
                + zf.unsqueeze(-1) * z_ff
                + zn.unsqueeze(-1) * z_nn
                + zqg_m.unsqueeze(-1) * z_qm
                + zqg_x.unsqueeze(-1) * z_xq
                + zqg_f.unsqueeze(-1) * z_fq
                + z_anc_init
            )
            z = rms_norm_stf5(z, act_mask)

        # 4. Eight Dynamic L2Flow Blocks
        cross_kv = static_ctx["cross_kv"]
        for l_idx, blk in enumerate(self.blocks):
            h, p, v, z = blk(
                h=h,
                p=p,
                v=v,
                z=z,
                e_t=e_t,
                act_mask=act_mask,
                act_is_ads=act_is_ads,
                pair_mask=pair_mask,
                rbf_t=rbf_t_mob,
                env_t=env_t_mob,
                u_t=u_t_mob,
                t_stf=t_t_mob,
                static_ctx=dyn_ctx,
                cross_cache=cross_kv.get(l_idx),
                t_scalar=time.float(),
                bf16=bf16,
            )

        # 5. Equivariant Velocity Readout Head + Q/DPA4(Q) residual skips
        v_learned = self.vel_v_proj(v.transpose(-1, -2)).squeeze(-1)

        f_act_sc = torch.stack(
            (
                static_ctx["f_norm_s"],
                torch.arcsinh(
                    (static_ctx["f_tilde"] * (static_ctx["r_disp"] - static_ctx["p_disp"])).sum(dim=-1)
                    * 0.5
                ).abs(),
                static_ctx["probe_valid"][:, None].expand(-1, n),
            ),
            dim=-1,
        )
        disp_ar = self.vel_disp_mlp(torch.cat((h, h_ep_r, h_ep_p, f_act_sc), dim=-1))
        disp_ap = self.vel_disp_mlp(torch.cat((h, h_ep_p, h_ep_r, f_act_sc), dim=-1))
        ar = torch.where(act_is_ads, disp_ar[..., 1], disp_ar[..., 0]).unsqueeze(-1)
        ap = torch.where(act_is_ads, disp_ap[..., 1], disp_ap[..., 0]).unsqueeze(-1)
        v_disp = ar * static_ctx["r_disp"] + ap * static_ctx["p_disp"]

        fc = self.vel_force_mlp(torch.cat((h, static_ctx["e_sym"], f_act_sc), dim=-1))
        v_force = torch.where(act_is_ads, fc[..., 1], fc[..., 0]).unsqueeze(-1) * static_ctx["f_tilde"]

        # DPA4(Q_eval) force traction + Q displacement residual readout
        fq_sc = torch.stack(
            (
                fq_norm_eff,
                torch.arcsinh(
                    (fq_tilde_eff * (static_ctx["r_disp"] - static_ctx["p_disp"])).sum(dim=-1) * 0.5
                ).abs(),
                qv_eff[:, None].expand(-1, n),
            ),
            dim=-1,
        )
        q_fc = self.q_vel_force_mlp(torch.cat((h, static_ctx["e_sym"], fq_sc), dim=-1))
        v_q_force = torch.where(act_is_ads, q_fc[..., 1], q_fc[..., 0]).unsqueeze(-1) * fq_tilde_eff
        q_dc = self.q_vel_disp_mlp(
            torch.cat((h, static_ctx["e_sym"], static_ctx["q_m_geom"], fq_sc), dim=-1)
        )
        aqm = torch.where(act_is_ads, q_dc[..., 1], q_dc[..., 0]).unsqueeze(-1)
        axq = torch.where(act_is_ads, q_dc[..., 3], q_dc[..., 2]).unsqueeze(-1)
        v_q_disp = aqm * static_ctx["q_m_disp"] + axq * x_q_disp

        # Symmetric anchor readout over fixed atoms (matching v8C exactly)

        f_cnt = fix_mask.shape[1]
        shared_vel_anc = (
            self.vel_anc_h_proj(h)[:, :, None, :]
            + self.vel_anc_f_proj(static_ctx["h_f"])[:, None, :, :]
        )
        t_anc = time.float()[:, None, None].expand(-1, n, f_cnt)
        roles_anc = act_is_ads.float()[:, :, None].expand(-1, -1, f_cnt)
        pv_anc = static_ctx["probe_valid"][:, None, None].expand(-1, n, f_cnt)
        site_rp = static_ctx["site_geom_rp"]
        site_pr = sym_anchor_swap_site_geom(site_rp)
        g_va_rp = torch.cat(
            (
                torch.stack(
                    (
                        static_ctx["d_r_anc"],
                        static_ctx["d_p_anc"],
                        d_t_anc,
                        static_ctx["d_probe_anc"],
                        t_anc,
                        roles_anc,
                        static_ctx["probe_fp_anc"],
                        pv_anc,
                    ),
                    dim=-1,
                ),
                rbf_t_anc,
            ),
            dim=-1,
        )
        g_va_pr = torch.cat(
            (
                torch.stack(
                    (
                        static_ctx["d_p_anc"],
                        static_ctx["d_r_anc"],
                        d_t_anc,
                        static_ctx["d_probe_anc"],
                        t_anc,
                        roles_anc,
                        static_ctx["probe_fp_anc"],
                        pv_anc,
                    ),
                    dim=-1,
                ),
                rbf_t_anc,
            ),
            dim=-1,
        )
        va_rp = self.vel_anc_out(
            shared_vel_anc + self.vel_anc_site_proj(site_rp) + self.vel_anc_geom_proj(g_va_rp)
        )
        va_pr = self.vel_anc_out(
            shared_vel_anc + self.vel_anc_site_proj(site_pr) + self.vel_anc_geom_proj(g_va_pr)
        )[..., _ANC_PR_PERM]
        va_sym = 0.5 * (va_rp + va_pr)
        va_3 = torch.where(
            act_is_ads[:, :, None, None].expand(-1, -1, f_cnt, 3), va_sym[..., 3:6], va_sym[..., 0:3]
        )
        anc_gate = (env_t_anc * anc_mask.float()).unsqueeze(-1)
        va_3 = va_3 * anc_gate
        denom_anc = anc_gate.squeeze(-1).sum(dim=-1, keepdim=True).clamp_min(1.0)
        v_anc_out = (
            torch.einsum("bif,bifd->bid", va_3[..., 0], u_t_anc)
            + torch.einsum("bif,bifd->bid", va_3[..., 1], static_ctx["u_r_anc"])
            + torch.einsum("bif,bifd->bid", va_3[..., 2], static_ctx["u_p_anc"])
        ) / denom_anc

        vel = v_learned + v_disp + v_force + v_q_force + v_q_disp + v_anc_out
        if self.enable_l2:
            v_sub = self.l2_vel_v_sub(v.transpose(-1, -2)).transpose(-1, -2)
            zv_vec = stf5_contract_vec(z, v_sub)
            vel = vel + self.l2_vel_z_proj(zv_vec.transpose(-1, -2)).squeeze(-1)

        return vel * act_f


def _mlp_2layer_safe(seq: nn.Sequential, x: torch.Tensor, bf16: bool) -> torch.Tensor:
    return _apply_lin(seq[2], torch.nn.functional.silu(_apply_lin(seq[0], x, bf16)), bf16)


def make_coord3d_v9a_model(
    enable_l2: bool = True,
    device: str | torch.device = "cpu",
    energy_scale_eV: float = 1.182003103467729,
    precision_mode: str = "fp32",
    shift_radius: int = 1,
    seed: int | None = None,
    **kwargs,
) -> EquivariantPBCFlowDiTv9ARes:
    ctx = torch.random.fork_rng(devices=[]) if seed is not None else nullcontext()
    with ctx:
        if seed is not None:
            torch.manual_seed(int(seed))
        model = EquivariantPBCFlowDiTv9ARes(
            energy_scale_eV=float(energy_scale_eV),
            enable_l2=bool(enable_l2),
            precision_mode=str(precision_mode),
            shift_radius=int(shift_radius),
            **kwargs,
        )
    return model.to(device).float()


class DynamicFlowDiTBlockv9B(DynamicFlowDiTBlockv8C):
    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

    def forward(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor | None,
        e_t: torch.Tensor,
        act_mask: torch.Tensor,
        act_is_ads: torch.Tensor,
        pair_mask: torch.Tensor,
        rbf_t: torch.Tensor,
        env_t: torch.Tensor,
        u_t: torch.Tensor,
        t_stf: torch.Tensor | None,
        static_ctx: dict,
        cross_cache: tuple[torch.Tensor, torch.Tensor] | None,
        t_scalar: torch.Tensor,
        bf16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b, n, _ = h.shape
        d = self.d_model
        act_f = act_mask.unsqueeze(-1).float()
        pair_f = pair_mask.unsqueeze(-1).float()

        mods = self.time_mod(e_t.float())
        off = 0
        b_sa, g_sa, a_sa = (
            mods[:, off : off + d],
            mods[:, off + d : off + 2 * d],
            mods[:, off + 2 * d : off + 3 * d],
        )
        off += 3 * d
        b_ffn, g_ffn, a_ffn = (
            mods[:, off : off + d],
            mods[:, off + d : off + 2 * d],
            mods[:, off + 2 * d : off + 3 * d],
        )
        off += 3 * d
        g_vec = mods[:, off : off + self.c_v]
        off += self.c_v
        if self.has_cross:
            b_ca, g_ca, a_ca = (
                mods[:, off : off + d],
                mods[:, off + d : off + 2 * d],
                mods[:, off + 2 * d : off + 3 * d],
            )
            off += 3 * d
        else:
            b_ca = g_ca = a_ca = None
        g_l2 = self.l2_time_mod(e_t.float()) if self.enable_l2 else None

        p_ln = self.pair_norm(p.float())
        hp_node = _apply_lin(self.pair_node_proj, h.float(), bf16)
        vv_dot = torch.einsum("bicd,bjcd->bijc", v.float(), v.float())
        vi_u = torch.einsum("bicd,bijd->bijc", v.float(), u_t.float())
        vj_u = torch.einsum("bjcd,bijd->bijc", v.float(), u_t.float())
        hi_expand = hp_node[:, :, None, :].expand(-1, -1, n, -1)
        hj_expand = hp_node[:, None, :, :].expand(-1, n, -1, -1)
        pair_in = torch.cat((p_ln, hi_expand, hj_expand, vv_dot, vi_u, vj_u), dim=-1)
        pair_h = _apply_lin(self.pair_mlp1, pair_in, bf16)
        if self.enable_l2:
            zt_i = torch.einsum("bicm,bijm->bijc", z.float(), t_stf.float())
            zt_j = torch.einsum("bjcm,bijm->bijc", z.float(), t_stf.float())
            zz_dot = torch.einsum("bicm,bjcm->bijc", z.float(), z.float())
            pair_h = pair_h + self.l2_pair_proj(torch.cat((zt_i, zt_j, zz_dot), dim=-1))
        pair_res = _apply_lin(self.pair_mlp2, F.silu(pair_h), bf16)
        p = p + pair_res * pair_f

        p_ln_post = self.pair_norm(p.float())

        h_sa = (1.0 + g_sa[:, None, :]) * self.norm_sa(h.float()) + b_sa[:, None, :]
        qkv = _apply_lin(self.sa_qkv, h_sa, bf16).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, val = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) / math.sqrt(self.head_dim)
        b_ij = self.sa_pair_bias(p_ln_post).permute(0, 3, 1, 2) + self.sa_rbf_bias(
            rbf_t.float()
        ).permute(0, 3, 1, 2)
        attn_probs = safe_masked_softmax(logits + b_ij, pair_mask[:, None, :, :], dim=-1)
        attn_probs_sa = attn_probs
        sa_out = torch.einsum("bhij,bjhd->bihd", attn_probs_sa, val.float()).reshape(b, n, d)

        rad_p = _apply_lin(self.sa_rad_pair, p_ln_post, bf16)
        rad_n = _apply_lin(self.sa_rad_node, h_sa, bf16)
        rad_gate = env_t.float() * pair_mask.float()
        m_rad = (1.0 / math.sqrt(20.0)) * torch.einsum("bij,bijd,bjd->bid", rad_gate, rad_p, rad_n)
        sa_total = _apply_lin(self.sa_out, sa_out, bf16) + _apply_lin(self.sa_rad_out, m_rad, bf16)
        h = h + a_sa[:, None, :] * sa_total * act_f

        # 3. Persistent polar vector update (uses un-dropped attn_probs & geometric directions)
        v_f = v.float()
        v_coeffs = _apply_lin(self.vec_edge_coeffs, p_ln_post, bf16)
        ca, cb, cc = torch.split(v_coeffs, self.c_v, dim=-1)
        w1_v = _apply_lin(self.vec_w1, v_f.transpose(-1, -2), bf16).transpose(-1, -2)
        w2_v = _apply_lin(self.vec_w2, v_f.transpose(-1, -2), bf16).transpose(-1, -2)

        ch_per_head = self.c_v // self.heads
        attn_ch = (
            attn_probs.permute(0, 2, 3, 1)
            .unsqueeze(-1)
            .expand(-1, -1, -1, -1, ch_per_head)
            .reshape(b, n, n, self.c_v)
        )
        w_edge_v = attn_ch * rad_gate.unsqueeze(-1)

        wa_v = w_edge_v * ca
        wb_v = w_edge_v * cb
        wc_v = w_edge_v * cc
        term1_v = torch.einsum("bijc,bjcd->bicd", wa_v, w1_v)
        term2_v = torch.einsum("bijc,bijd->bicd", wb_v, u_t.float())
        proj_w2_u = torch.einsum("bjcd,bijd->bijc", w2_v, u_t.float())
        term3_v = torch.einsum("bijc,bijd->bicd", wc_v * proj_w2_u, u_t.float())
        dv = _apply_lin(
            self.vec_out_mix, (term1_v + term2_v + term3_v).transpose(-1, -2), bf16
        ).transpose(-1, -2)

        # 4. L2Flow Rank-2 tensor update & return to vectors
        if self.enable_l2:
            z_f = z.float()
            l2_coeffs = self.l2_edge_coeffs(p_ln_post)
            c_az, c_bz, c_cz, c_dz, c_ez = torch.split(
                l2_coeffs, [self.c_t, self.c_t, self.c_t, self.c_v, self.c_v], dim=-1
            )
            ch_t_per_head = self.c_t // self.heads
            attn_zt = (
                attn_probs.permute(0, 2, 3, 1)
                .unsqueeze(-1)
                .expand(-1, -1, -1, -1, ch_t_per_head)
                .reshape(b, n, n, self.c_t)
            )
            w_edge_z = attn_zt * rad_gate.unsqueeze(-1)

            wz = self.l2_wz(z_f.transpose(-1, -2)).transpose(-1, -2)
            wvz = self.l2_wvz(v_f.transpose(-1, -2)).transpose(-1, -2)
            dz_t1 = torch.einsum("bijc,bjcm->bicm", w_edge_z * c_az, wz)
            dz_t2 = torch.einsum("bijc,bijm->bicm", w_edge_z * c_bz, t_stf.float())
            stf_vu = vec_outer_stf5(wvz[:, None, :, :, :], u_t.float()[:, :, :, None, :])
            dz_t3 = torch.einsum("bijc,bijcm->bicm", w_edge_z * c_cz, stf_vu)
            dz = dz_t1 + dz_t2 + dz_t3

            wzv_mat = self.l2_wzv(z_f.transpose(-1, -2)).transpose(-1, -2)
            zu_vec = stf5_contract_vec(wzv_mat[:, None, :, :, :], u_t.float()[:, :, :, None, :])
            ret1 = torch.einsum("bijc,bijcd->bicd", w_edge_v * c_dz, zu_vec)

            wvt_v = self.l2_wvt(v_f.transpose(-1, -2)).transpose(-1, -2)
            tv_vec = stf5_contract_vec(t_stf.float()[:, :, :, None, :], wvt_v[:, None, :, :, :])
            ret2_raw = torch.einsum("bijc,bijcd->bicd", w_edge_v * c_ez, tv_vec)
            ret2 = self.l2_wtv(ret2_raw.transpose(-1, -2)).transpose(-1, -2)
            dv = dv + self.l2_z_to_v_out((ret1 + ret2).transpose(-1, -2)).transpose(-1, -2)

        v = rms_norm_vector(v_f + g_vec[:, None, :, None] * dv, act_mask)
        if self.enable_l2:
            z = rms_norm_stf5(z_f + g_l2[:, None, :, None] * dz, act_mask)

        # 5. Active -> Fixed Cross-Attention at even blocks
        if self.has_cross:
            k_f, v_f_mem = cross_cache
            fix_mask = static_ctx["fix_mask"]
            f_cnt = fix_mask.shape[1]
            anc_mask = act_mask[:, :, None] & fix_mask[:, None, :]

            h_ca = (1.0 + g_ca[:, None, :]) * self.norm_ca(h.float()) + b_ca[:, None, :]
            q_ca = _apply_lin(self.ca_q, h_ca, bf16).reshape(b, n, self.heads, self.head_dim)
            logits_ca = torch.einsum("bihd,bfhd->bhif", q_ca.float(), k_f.float()) / math.sqrt(
                self.head_dim
            )

            shared_node = (
                self.ca_h_proj(h_ca)[:, :, None, :] + self.ca_f_proj(static_ctx["h_f"])[:, None, :, :]
            )
            d_r_anc = static_ctx["d_r_anc"]
            d_p_anc = static_ctx["d_p_anc"]
            d_t_anc = static_ctx["d_t_anc"]
            d_pr_anc = static_ctx["d_probe_anc"]
            t_anc = t_scalar[:, None, None].expand(-1, n, f_cnt)
            roles_anc = act_is_ads.float()[:, :, None].expand(-1, -1, f_cnt)
            pr_valid = static_ctx["probe_valid"][:, None, None].expand(-1, n, f_cnt)
            pr_fp_anc = static_ctx["probe_fp_anc"]
            site_rp = static_ctx["site_geom_rp"]
            site_pr = sym_anchor_swap_site_geom(site_rp)

            base_t_rbf = static_ctx["rbf_t_anc"]
            g_rp = torch.cat(
                (
                    torch.stack(
                        (d_r_anc, d_p_anc, d_t_anc, d_pr_anc, t_anc, roles_anc, pr_fp_anc, pr_valid),
                        dim=-1,
                    ),
                    base_t_rbf,
                ),
                dim=-1,
            )
            g_pr = torch.cat(
                (
                    torch.stack(
                        (d_p_anc, d_r_anc, d_t_anc, d_pr_anc, t_anc, roles_anc, pr_fp_anc, pr_valid),
                        dim=-1,
                    ),
                    base_t_rbf,
                ),
                dim=-1,
            )
            hid_rp = shared_node + self.ca_site_proj(site_rp) + self.ca_geom_proj(g_rp)
            hid_pr = shared_node + self.ca_site_proj(site_pr) + self.ca_geom_proj(g_pr)
            out_rp = self.ca_sym_mlp(hid_rp)
            out_pr = self.ca_sym_mlp(hid_pr)
            b_ia = 0.5 * (out_rp[..., : self.heads] + out_pr[..., : self.heads])
            anc_dir_rp = out_rp[..., self.heads :]
            anc_dir_pr = out_pr[..., self.heads :][..., _ANC_PR_PERM]
            anc_dir = 0.5 * (anc_dir_rp + anc_dir_pr)

            attn_ca = safe_masked_softmax(
                logits_ca + b_ia.permute(0, 3, 1, 2), anc_mask[:, None, :, :], dim=-1
            )
            ca_out = torch.einsum("bhif,bfhd->bihd", attn_ca, v_f_mem.float()).reshape(b, n, d)
            h = h + a_ca[:, None, :] * _apply_lin(self.ca_out, ca_out, bf16) * act_f

            anc_ads = act_is_ads[:, :, None, None].expand(-1, -1, f_cnt, 3)
            anc_w3 = torch.where(anc_ads, anc_dir[..., 3:6], anc_dir[..., 0:3]) * (
                static_ctx["env_t_anc"] * anc_mask.float()
            ).unsqueeze(-1)
            v_anc_t = torch.einsum("bif,bifd->bid", anc_w3[..., 0], static_ctx["u_t_anc"])
            v_anc_r = torch.einsum("bif,bifd->bid", anc_w3[..., 1], static_ctx["u_r_anc"])
            v_anc_p = torch.einsum("bif,bifd->bid", anc_w3[..., 2], static_ctx["u_p_anc"])
            anc_vecs = torch.stack((v_anc_t, 0.5 * (v_anc_r + v_anc_p)), dim=-2)
            dv_ca = self.ca_vec_proj(anc_vecs.transpose(-1, -2)).transpose(-1, -2)
            v = rms_norm_vector(v + g_vec[:, None, :, None] * dv_ca, act_mask)

            if self.enable_l2:
                z_rp = self.l2_ca_sym_mlp(F.silu(hid_rp))
                z_pr = self.l2_ca_sym_mlp(F.silu(hid_pr))[..., _ANC_PR_PERM]
                z_anc_dir = 0.5 * (z_rp + z_pr)
                z_w3 = torch.where(anc_ads, z_anc_dir[..., 3:6], z_anc_dir[..., 0:3]) * (
                    static_ctx["env_t_anc"] * anc_mask.float()
                ).unsqueeze(-1)
                z_anc_t = torch.einsum("bif,bifm->bim", z_w3[..., 0], static_ctx["t_t_anc"])
                z_anc_r = torch.einsum("bif,bifm->bim", z_w3[..., 1], static_ctx["t_r_anc"])
                z_anc_p = torch.einsum("bif,bifm->bim", z_w3[..., 2], static_ctx["t_p_anc"])
                anc_z_stack = torch.stack((z_anc_t, 0.5 * (z_anc_r + z_anc_p)), dim=-2)
                dz_ca = self.l2_ca_z_proj(anc_z_stack.transpose(-1, -2)).transpose(-1, -2)
                z = rms_norm_stf5(z + g_l2[:, None, :, None] * dz_ca, act_mask)

        # 6. Invariant contraction feedback into H
        v_norm_s = torch.sqrt((v * v).sum(dim=-1) + 1e-8)
        vv1 = _apply_lin(self.vec_inv_v1, v.transpose(-1, -2), bf16).transpose(-1, -2)
        vv2 = _apply_lin(self.vec_inv_v2, v.transpose(-1, -2), bf16).transpose(-1, -2)
        v_dot_s = (vv1 * vv2).sum(dim=-1)
        dh_inv = self.inv_to_h(torch.cat((v_norm_s, v_dot_s), dim=-1))
        if self.enable_l2:
            z_norm_s = torch.sqrt((z * z).sum(dim=-1) + 1e-8)
            zz1 = self.l2_inv_z1(z.transpose(-1, -2)).transpose(-1, -2)
            zz2 = self.l2_inv_z2(z.transpose(-1, -2)).transpose(-1, -2)
            z_dot_s = stf5_inner(zz1, zz2)
            dh_inv = dh_inv + self.l2_inv_to_h(torch.cat((z_norm_s, z_dot_s), dim=-1))
        h = h + dh_inv * act_f

        # 7. AdaLN-Zero scalar FFN
        h_ffn = (1.0 + g_ffn[:, None, :]) * self.norm_ffn(h.float()) + b_ffn[:, None, :]
        ffn_out = _mlp_2layer(h_ffn, self.ffn1, self.ffn2, bf16=bf16)
        h = h + a_ffn[:, None, :] * ffn_out * act_f

        return h, p, v, z


class EquivariantPBCFlowDiTv10PathDiT(EquivariantPBCFlowDiTv9ARes):
    def __init__(
        self,
        energy_scale_eV: float = 1.182003103467729,
        d_model: int = 384,
        heads: int = 6,
        d_pair: int = 96,
        c_v: int = 48,
        c_t: int = 24,
        ffn_dim: int = 1536,
        dynamic_blocks: int = 12,
        endpoint_blocks: int = 3,
        endpoint_ffn_dim: int = 768,
        fixed_blocks: int = 3,
        fixed_dim: int = 192,
        fixed_heads: int = 6,
        fixed_ffn_dim: int = 384,
        cross_blocks: tuple[int, ...] = (1, 3, 5, 7, 9, 11),
        enable_l2: bool = True,
        precision_mode: str = "fp32",
        shift_radius: int = 1,
        **kwargs,
    ):
        super().__init__(
            energy_scale_eV=float(energy_scale_eV),
            d_model=int(d_model),
            heads=int(heads),
            d_pair=int(d_pair),
            c_v=int(c_v),
            c_t=int(c_t),
            ffn_dim=int(ffn_dim),
            dynamic_blocks=int(dynamic_blocks),
            endpoint_blocks=int(endpoint_blocks),
            endpoint_ffn_dim=int(endpoint_ffn_dim),
            fixed_blocks=int(fixed_blocks),
            fixed_dim=int(fixed_dim),
            fixed_heads=int(fixed_heads),
            fixed_ffn_dim=int(fixed_ffn_dim),
            cross_blocks=tuple(int(x) for x in cross_blocks),
            enable_l2=bool(enable_l2),
            precision_mode=str(precision_mode),
            shift_radius=int(shift_radius),
            **kwargs,
        )
        for blk in self.blocks:
            blk.__class__ = DynamicFlowDiTBlockv9B

    def forward(
        self,
        act_pos_t: torch.Tensor,
        time: torch.Tensor,
        batch: dict,
        static_ctx: dict | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if static_ctx is None:
            static_ctx = self.encode_static(batch)
        bf16 = self._use_bf16(act_pos_t)

        act_mask = static_ctx["act_mask"]
        fix_mask = static_ctx["fix_mask"]
        pair_mask = static_ctx["pair_mask"]
        anc_mask = static_ctx["anc_mask"]
        act_is_ads = static_ctx["act_is_ads"]
        red_cell = static_ctx["reduced_cell"]
        red_inv = static_ctx["reduced_inv"]
        pbc = static_ctx["pbc"]
        b, n, _ = act_pos_t.shape
        act_f = act_mask.unsqueeze(-1).float()
        pair_f = pair_mask.unsqueeze(-1).float()

        kq = act_pos_t.new_ones((b,), dtype=torch.float32)
        kq_n = kq[:, None]
        kq_nv = kq[:, None, None]

        qv_eff = static_ctx["q_valid"] * kq
        h_q_eff = static_ctx["h_q_raw"] * kq_nv
        fq_tilde_eff = static_ctx["fq_tilde_raw"] * kq_nv
        fq_norm_eff = static_ctx["fq_norm_s_raw"] * kq_n
        dE_q_eff = static_ctx["dE_q_s_raw"] * kq
        q_fp_mob = static_ctx["q_fp_mob_raw"] * kq_nv
        q_fp_mob_ji = static_ctx["q_fp_mob_ji_raw"] * kq_nv

        # 1. Dynamic geometry at X_t
        pos_f = act_pos_t.float() * act_f
        d_t_mob, u_t_mob, t_t_mob = centered_soft_mic_pairs(
            pos_f,
            red_cell,
            red_inv,
            pbc,
            mask=act_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        d_t_anc, u_t_anc, t_t_anc = centered_soft_mic_bipartite(
            pos_f,
            batch["fix_pos"],
            red_cell,
            red_inv,
            pbc,
            src_mask=act_mask,
            dst_mask=fix_mask,
            eps=self.eps,
            tau_g=self.tau_g,
            shift_radius=self.shift_radius,
            compute_stf=self.enable_l2,
        )
        rbf_t_mob, env_t_mob = self.rbf_main(d_t_mob)
        rbf_t_anc, env_t_anc = self.rbf_main(d_t_anc)

        dyn_ctx = dict(static_ctx)
        dyn_ctx["d_t_anc"] = d_t_anc
        dyn_ctx["u_t_anc"] = u_t_anc
        dyn_ctx["t_t_anc"] = t_t_anc
        dyn_ctx["rbf_t_anc"] = rbf_t_anc
        dyn_ctx["env_t_anc"] = env_t_anc

        # 2. BulkReg (preserving M/R/P + adding symmetric Q bulk delta)
        b_r, b_p, b_q = static_ctx["b_r"], static_ctx["b_p"], static_ctx["b_q"]
        b_t = self._compute_bulk_context(d_t_anc, batch["fix_z"], anc_mask, bf16=bf16)
        b_bar = (b_r + b_p + b_t) / 3.0
        d_br = self.bulk_delta_rp_proj(b_r - b_bar)
        d_bp = self.bulk_delta_rp_proj(b_p - b_bar)
        d_bt = self.bulk_delta_t_proj(b_t - b_bar)
        bulk_sym = _apply_lin(
            self.bulk_combine_proj,
            torch.cat((b_bar, 0.5 * (d_br + d_bp) + d_bt, torch.abs(d_br - d_bp)), dim=-1),
            bf16,
        )
        q_bulk_sym = self.q_bulk_proj(
            torch.cat((b_q - 0.5 * (b_r + b_p), torch.abs(b_r - b_p)), dim=-1)
        )

        # 3. X_t - M (v8C symmetry) & X_t - Q (residual) -> initial H^0, P^0, V^0, Z^0
        x_disp = (
            centered_mic_displacement(
                pos_f - batch["act_m"].float(), red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_f
        )
        x_q_disp = (
            centered_mic_displacement(
                pos_f - static_ctx["act_q"], red_cell, red_inv, pbc, shift_radius=self.shift_radius
            )
            * act_f
        )
        n_surf = static_ctx["n_surf"]
        x_norm = torch.sqrt((x_disp * x_disp).sum(dim=-1) + 1e-16)
        x_n = (x_disp * n_surf[:, None, :]).sum(dim=-1)
        dyn_scalars = torch.stack(
            (
                static_ctx["probe_valid"][:, None].expand(-1, n),
                static_ctx["probe_moved"][:, None].expand(-1, n),
                static_ctx["rescue_requested"][:, None].expand(-1, n),
                static_ctx["dE_probe_s"][:, None].expand(-1, n),
                static_ctx["f_norm_s"],
                torch.tanh(x_norm / 4.0),
                torch.tanh(x_n / 4.0),
                0.5 * (static_ctx["ng_r"][..., 0] + static_ctx["ng_p"][..., 0]),
                0.5 * (static_ctx["ng_r"][..., 1].abs() + static_ctx["ng_p"][..., 1].abs()),
            ),
            dim=-1,
        )
        xq_norm = torch.sqrt((x_q_disp * x_q_disp).sum(dim=-1) + 1e-16)
        xq_n = (x_q_disp * n_surf[:, None, :]).sum(dim=-1)
        fq_qm_align = torch.arcsinh((fq_tilde_eff * static_ctx["q_m_disp"]).sum(dim=-1) * 0.5)
        q_node_in = torch.cat(
            (
                h_q_eff,
                static_ctx["q_m_geom"],
                torch.stack(
                    (
                        torch.tanh(xq_norm / 4.0),
                        torch.tanh(xq_n / 4.0),
                        qv_eff[:, None].expand(-1, n),
                        static_ctx["q_moved"][:, None].expand(-1, n),
                        dE_q_eff[:, None].expand(-1, n),
                        fq_norm_eff,
                        fq_qm_align,
                    ),
                    dim=-1,
                ),
            ),
            dim=-1,
        )

        e_t = self.time_emb(time.float())
        h = (
            static_ctx["e_sym"]
            + bulk_sym
            + q_bulk_sym
            + static_ctx["node_ep_geom_sym"]
            + self.node_time_proj(e_t)[:, None, :]
            + self.node_dyn_proj(dyn_scalars)
            + self.q_node_mlp(q_node_in)
        ) * act_f

        # Symmetrized Pair Initialization P^0 + Q_eval physics pair injection
        u_r_mob, u_p_mob, u_q_mob = static_ctx["u_r_mob"], static_ctx["u_p_mob"], static_ctx["u_q_mob"]
        c_rp_mob = (u_r_mob * u_p_mob).sum(dim=-1)
        c_rt_mob = (u_r_mob * u_t_mob).sum(dim=-1)
        c_pt_mob = (u_p_mob * u_t_mob).sum(dim=-1)
        c_qt_mob = (u_q_mob * u_t_mob).sum(dim=-1)
        c_qr_mob = (u_q_mob * u_r_mob).sum(dim=-1)
        c_qp_mob = (u_q_mob * u_p_mob).sum(dim=-1)

        dd_rp_mob = torch.tanh((static_ctx["d_p_mob"] - static_ctx["d_r_mob"]) / 4.0)
        roles_i = act_is_ads.float()[:, :, None].expand(-1, -1, n)
        roles_j = act_is_ads.float()[:, None, :].expand(-1, n, -1)
        pv_mob = static_ctx["probe_valid"][:, None, None].expand(-1, n, n)
        pm_mob = static_ctx["probe_moved"][:, None, None].expand(-1, n, n)
        res_mob = static_ctx["rescue_requested"][:, None, None].expand(-1, n, n)
        ni_r = static_ctx["ng_r"][..., 0][:, :, None].expand(-1, -1, n)
        nj_r = static_ctx["ng_r"][..., 0][:, None, :].expand(-1, n, -1)
        ni_p = static_ctx["ng_p"][..., 0][:, :, None].expand(-1, -1, n)
        nj_p = static_ctx["ng_p"][..., 0][:, None, :].expand(-1, n, -1)

        ep_i_r = self.pair_ep_node_proj(static_ctx["h_ep_r"])[:, :, None, :].expand(-1, -1, n, -1)
        ep_j_r = self.pair_ep_node_proj(static_ctx["h_ep_r"])[:, None, :, :].expand(-1, n, -1, -1)
        ep_i_p = self.pair_ep_node_proj(static_ctx["h_ep_p"])[:, :, None, :].expand(-1, -1, n, -1)
        ep_j_p = self.pair_ep_node_proj(static_ctx["h_ep_p"])[:, None, :, :].expand(-1, n, -1, -1)

        f_pair_rp = torch.cat(
            (
                static_ctx["rbf_r_mob"],
                static_ctx["rbf_p_mob"],
                rbf_t_mob,
                static_ctx["rbf_pr_mob"],
                torch.stack(
                    (
                        c_rp_mob,
                        c_rt_mob,
                        c_pt_mob,
                        dd_rp_mob,
                        roles_i,
                        roles_j,
                        ni_r,
                        nj_r,
                        ni_p,
                        nj_p,
                        static_ctx["probe_fp_mob"],
                        static_ctx["probe_fp_mob_ji"],
                        pv_mob,
                        pm_mob,
                        res_mob,
                    ),
                    dim=-1,
                ),
                ep_i_r,
                ep_j_p,
            ),
            dim=-1,
        )
        f_pair_pr = torch.cat(
            (
                static_ctx["rbf_p_mob"],
                static_ctx["rbf_r_mob"],
                rbf_t_mob,
                static_ctx["rbf_pr_mob"],
                torch.stack(
                    (
                        c_rp_mob,
                        c_pt_mob,
                        c_rt_mob,
                        -dd_rp_mob,
                        roles_i,
                        roles_j,
                        ni_p,
                        nj_p,
                        ni_r,
                        nj_r,
                        static_ctx["probe_fp_mob"],
                        static_ctx["probe_fp_mob_ji"],
                        pv_mob,
                        pm_mob,
                        res_mob,
                    ),
                    dim=-1,
                ),
                ep_i_p,
                ep_j_r,
            ),
            dim=-1,
        )
        q_pair_in = torch.cat(
            (
                static_ctx["rbf_q_mob"],
                torch.stack(
                    (
                        c_qt_mob,
                        0.5 * (c_qr_mob + c_qp_mob),
                        torch.abs(c_qr_mob - c_qp_mob),
                        q_fp_mob,
                        q_fp_mob_ji,
                        qv_eff[:, None, None].expand(-1, n, n),
                        static_ctx["q_moved"][:, None, None].expand(-1, n, n),
                    ),
                    dim=-1,
                ),
            ),
            dim=-1,
        )
        p = (
            0.5
            * (
                _mlp_2layer_safe(self.pair_init_mlp, f_pair_rp, bf16=bf16)
                + _mlp_2layer_safe(self.pair_init_mlp, f_pair_pr, bf16=bf16)
            )
            + self.q_pair_mlp(q_pair_in)
        ) * pair_f

        # Initial Persistent Polar Vectors V^0 + Q & DPA4(Q) vectors
        h_ep_r, h_ep_p = static_ctx["h_ep_r"], static_ctx["h_ep_p"]
        a_ep_r = self.vec_init_ep_gate(torch.cat((h, h_ep_r, h_ep_p), dim=-1))
        a_ep_p = self.vec_init_ep_gate(torch.cat((h, h_ep_p, h_ep_r), dim=-1))
        dyn_gates = self.vec_init_dyn_gate(h)
        g_xd, g_ft = torch.split(dyn_gates, self.c_v, dim=-1)
        qg_m, qg_x, qg_f = torch.split(self.q_vec_gate(h), self.c_v, dim=-1)

        n_fix_sqrt = torch.sqrt(fix_mask.float().sum(dim=-1).clamp_min(1.0))[:, None, None, None]
        anc_h = self.vec_init_anc_proj(static_ctx["h_f"])
        w_at = env_t_anc * anc_mask.float()
        w_ar = static_ctx["env_r_anc"] * anc_mask.float()
        w_ap = static_ctx["env_p_anc"] * anc_mask.float()
        v_anc_init = (
            torch.einsum("bif,bfc,bifd->bicd", w_at, anc_h, u_t_anc)
            + 0.5 * torch.einsum("bif,bfc,bifd->bicd", w_ar, anc_h, static_ctx["u_r_anc"])
            + 0.5 * torch.einsum("bif,bfc,bifd->bicd", w_ap, anc_h, static_ctx["u_p_anc"])
        ) / n_fix_sqrt

        v = (
            a_ep_r.unsqueeze(-1) * static_ctx["r_disp"].unsqueeze(-2)
            + a_ep_p.unsqueeze(-1) * static_ctx["p_disp"].unsqueeze(-2)
            + g_xd.unsqueeze(-1) * x_disp.unsqueeze(-2)
            + g_ft.unsqueeze(-1) * static_ctx["f_tilde"].unsqueeze(-2)
            + qg_m.unsqueeze(-1) * static_ctx["q_m_disp"].unsqueeze(-2)
            + qg_x.unsqueeze(-1) * x_q_disp.unsqueeze(-2)
            + qg_f.unsqueeze(-1) * fq_tilde_eff.unsqueeze(-2)
            + v_anc_init
        )
        v = rms_norm_vector(v, act_mask)

        z = None
        if self.enable_l2:
            z_ep_r = self.l2_init_ep_gate(torch.cat((h, h_ep_r, h_ep_p), dim=-1))
            z_ep_p = self.l2_init_ep_gate(torch.cat((h, h_ep_p, h_ep_r), dim=-1))
            z_dg = self.l2_init_dyn_gate(h)
            zx, zf, zn = torch.split(z_dg, self.c_t, dim=-1)
            zqg_m, zqg_x, zqg_f = torch.split(self.q_z_gate(h), self.c_t, dim=-1)
            anc_hz = self.l2_init_anc_proj(static_ctx["h_f"])
            z_anc_init = (
                torch.einsum("bif,bfc,bifm->bicm", w_at, anc_hz, t_t_anc)
                + 0.5 * torch.einsum("bif,bfc,bifm->bicm", w_ar, anc_hz, static_ctx["t_r_anc"])
                + 0.5 * torch.einsum("bif,bfc,bifm->bicm", w_ap, anc_hz, static_ctx["t_p_anc"])
            ) / n_fix_sqrt

            z_rr = vec_outer_stf5(static_ctx["r_disp"], static_ctx["r_disp"]).unsqueeze(-2)
            z_pp = vec_outer_stf5(static_ctx["p_disp"], static_ctx["p_disp"]).unsqueeze(-2)
            z_xx = vec_outer_stf5(x_disp, x_disp).unsqueeze(-2)
            z_ff = vec_outer_stf5(static_ctx["f_tilde"], static_ctx["f_tilde"]).unsqueeze(-2)
            z_nn = vec_outer_stf5(n_surf, n_surf)[:, None, None, :]
            z_qm = vec_outer_stf5(static_ctx["q_m_disp"], static_ctx["q_m_disp"]).unsqueeze(-2)
            z_xq = vec_outer_stf5(x_q_disp, x_q_disp).unsqueeze(-2)
            z_fq = vec_outer_stf5(fq_tilde_eff, fq_tilde_eff).unsqueeze(-2)
            z = (
                z_ep_r.unsqueeze(-1) * z_rr
                + z_ep_p.unsqueeze(-1) * z_pp
                + zx.unsqueeze(-1) * z_xx
                + zf.unsqueeze(-1) * z_ff
                + zn.unsqueeze(-1) * z_nn
                + zqg_m.unsqueeze(-1) * z_qm
                + zqg_x.unsqueeze(-1) * z_xq
                + zqg_f.unsqueeze(-1) * z_fq
                + z_anc_init
            )
            z = rms_norm_stf5(z, act_mask)

        cross_kv = static_ctx["cross_kv"]
        for l_idx, blk in enumerate(self.blocks):
            h, p, v, z = blk(
                h=h,
                p=p,
                v=v,
                z=z,
                e_t=e_t,
                act_mask=act_mask,
                act_is_ads=act_is_ads,
                pair_mask=pair_mask,
                rbf_t=rbf_t_mob,
                env_t=env_t_mob,
                u_t=u_t_mob,
                t_stf=t_t_mob,
                static_ctx=dyn_ctx,
                cross_cache=cross_kv.get(l_idx),
                t_scalar=time.float(),
                bf16=bf16,
            )

        # 5. Equivariant Velocity Readout Head + Q/DPA4(Q) residual skips
        v_learned = self.vel_v_proj(v.transpose(-1, -2)).squeeze(-1)

        f_act_sc = torch.stack(
            (
                static_ctx["f_norm_s"],
                torch.arcsinh(
                    (static_ctx["f_tilde"] * (static_ctx["r_disp"] - static_ctx["p_disp"])).sum(dim=-1)
                    * 0.5
                ).abs(),
                static_ctx["probe_valid"][:, None].expand(-1, n),
            ),
            dim=-1,
        )
        disp_ar = self.vel_disp_mlp(torch.cat((h, h_ep_r, h_ep_p, f_act_sc), dim=-1))
        disp_ap = self.vel_disp_mlp(torch.cat((h, h_ep_p, h_ep_r, f_act_sc), dim=-1))
        ar = torch.where(act_is_ads, disp_ar[..., 1], disp_ar[..., 0]).unsqueeze(-1)
        ap = torch.where(act_is_ads, disp_ap[..., 1], disp_ap[..., 0]).unsqueeze(-1)
        v_disp = ar * static_ctx["r_disp"] + ap * static_ctx["p_disp"]

        fc = self.vel_force_mlp(torch.cat((h, static_ctx["e_sym"], f_act_sc), dim=-1))
        v_force = torch.where(act_is_ads, fc[..., 1], fc[..., 0]).unsqueeze(-1) * static_ctx["f_tilde"]

        fq_sc = torch.stack(
            (
                fq_norm_eff,
                torch.arcsinh(
                    (fq_tilde_eff * (static_ctx["r_disp"] - static_ctx["p_disp"])).sum(dim=-1) * 0.5
                ).abs(),
                qv_eff[:, None].expand(-1, n),
            ),
            dim=-1,
        )
        q_fc = self.q_vel_force_mlp(torch.cat((h, static_ctx["e_sym"], fq_sc), dim=-1))
        v_q_force = torch.where(act_is_ads, q_fc[..., 1], q_fc[..., 0]).unsqueeze(-1) * fq_tilde_eff
        q_dc = self.q_vel_disp_mlp(
            torch.cat((h, static_ctx["e_sym"], static_ctx["q_m_geom"], fq_sc), dim=-1)
        )
        aqm = torch.where(act_is_ads, q_dc[..., 1], q_dc[..., 0]).unsqueeze(-1)
        axq = torch.where(act_is_ads, q_dc[..., 3], q_dc[..., 2]).unsqueeze(-1)
        v_q_disp = aqm * static_ctx["q_m_disp"] + axq * x_q_disp

        f_cnt = fix_mask.shape[1]
        shared_vel_anc = (
            self.vel_anc_h_proj(h)[:, :, None, :]
            + self.vel_anc_f_proj(static_ctx["h_f"])[:, None, :, :]
        )
        t_anc = time.float()[:, None, None].expand(-1, n, f_cnt)
        roles_anc = act_is_ads.float()[:, :, None].expand(-1, -1, f_cnt)
        pv_anc = static_ctx["probe_valid"][:, None, None].expand(-1, n, f_cnt)
        site_rp = static_ctx["site_geom_rp"]
        site_pr = sym_anchor_swap_site_geom(site_rp)
        g_va_rp = torch.cat(
            (
                torch.stack(
                    (
                        static_ctx["d_r_anc"],
                        static_ctx["d_p_anc"],
                        d_t_anc,
                        static_ctx["d_probe_anc"],
                        t_anc,
                        roles_anc,
                        static_ctx["probe_fp_anc"],
                        pv_anc,
                    ),
                    dim=-1,
                ),
                rbf_t_anc,
            ),
            dim=-1,
        )
        g_va_pr = torch.cat(
            (
                torch.stack(
                    (
                        static_ctx["d_p_anc"],
                        static_ctx["d_r_anc"],
                        d_t_anc,
                        static_ctx["d_probe_anc"],
                        t_anc,
                        roles_anc,
                        static_ctx["probe_fp_anc"],
                        pv_anc,
                    ),
                    dim=-1,
                ),
                rbf_t_anc,
            ),
            dim=-1,
        )
        hid_va_rp = shared_vel_anc + self.vel_anc_site_proj(site_rp) + self.vel_anc_geom_proj(g_va_rp)
        hid_va_pr = shared_vel_anc + self.vel_anc_site_proj(site_pr) + self.vel_anc_geom_proj(g_va_pr)
        va_rp = self.vel_anc_out(hid_va_rp)
        va_pr = self.vel_anc_out(hid_va_pr)[..., _ANC_PR_PERM]
        va_sym = 0.5 * (va_rp + va_pr)
        va_3 = torch.where(
            act_is_ads[:, :, None, None].expand(-1, -1, f_cnt, 3), va_sym[..., 3:6], va_sym[..., 0:3]
        )
        anc_gate = (env_t_anc * anc_mask.float()).unsqueeze(-1)
        va_3 = va_3 * anc_gate
        denom_anc = anc_gate.squeeze(-1).sum(dim=-1, keepdim=True).clamp_min(1.0)
        v_anc_out = (
            torch.einsum("bif,bifd->bid", va_3[..., 0], u_t_anc)
            + torch.einsum("bif,bifd->bid", va_3[..., 1], static_ctx["u_r_anc"])
            + torch.einsum("bif,bifd->bid", va_3[..., 2], static_ctx["u_p_anc"])
        ) / denom_anc

        vel = v_learned + v_disp + v_force + v_q_force + v_q_disp + v_anc_out
        if self.enable_l2:
            v_sub = self.l2_vel_v_sub(v.transpose(-1, -2)).transpose(-1, -2)
            zv_vec = stf5_contract_vec(z, v_sub)
            vel = vel + self.l2_vel_z_proj(zv_vec.transpose(-1, -2)).squeeze(-1)
        vel_out = vel * act_f

        return vel_out


class SharedFlow(EquivariantPBCFlowDiTv10PathDiT):
    def __init__(self):
        super().__init__(
            d_model=256,
            heads=4,
            d_pair=64,
            c_v=32,
            c_t=16,
            ffn_dim=1024,
            dynamic_blocks=8,
            endpoint_blocks=2,
            endpoint_ffn_dim=512,
            fixed_blocks=2,
            fixed_dim=128,
            fixed_heads=4,
            fixed_ffn_dim=256,
            cross_blocks=(1, 3, 5, 7),
        )

        self.q_gain = nn.Parameter(torch.tensor(0.5))

    def encode_static(self, batch):
        if "act_q" not in batch:
            return EquivariantPBCFlowDiTv8C.encode_static(self, batch)
        return super().encode_static(batch)

    def forward(self, x, t, batch, static_ctx=None):
        if "act_q" not in batch:
            return EquivariantPBCFlowDiTv8C.forward(self, x, t, batch, static_ctx=static_ctx)
        return self.q_gain * super().forward(x, t, batch, static_ctx=static_ctx)
