import math

import numpy as np
import torch
from torch import nn

from .flow import make_coord3d_v8c_model
from .geometry import (
    centered_mic_displacement,
    centered_soft_mic_bipartite,
    centered_soft_mic_pairs,
)
from .probe import compute_safe_probe_from_q


def mic(x, b):
    return centered_mic_displacement(x, b["reduced_cell"], b["reduced_inv"], b["pbc"])


def norm(v):
    return torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def compress(v):
    r = norm(v)
    return v * torch.asinh(r) / r.clamp_min(1e-7)


class Head(nn.Module):
    """Scalar messages and polar-vector bases. Exchange R/P keeps both projected forces invariant."""

    def __init__(self, d=128):
        super().__init__()
        self.z = nn.Embedding(120, 24)
        self.embed = nn.Sequential(nn.Linear(64 + 24 + 6, d), nn.LayerNorm(d), nn.SiLU())
        self.edges = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * d + 5, d), nn.SiLU(), nn.Linear(d, d + 2)) for _ in range(3)
        )
        self.up = nn.ModuleList(
            nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))
            for _ in range(3)
        )
        self.out = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 10))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, b, c):
        x = c["x0"]
        mask = b["act_mask"]
        m = mask.unsqueeze(-1)
        # A short contact can give finite forces whose squared FP32 norm overflows.
        # Keep the original transform for ordinary inputs and recompute only overflowed vectors.
        force = c["f0"]
        extreme = force.abs().amax(-1, keepdim=True) > 1.0e18
        regular = compress(torch.where(extreme, 0.0, force))
        f = torch.where(extreme, compress(force.double()).to(force.dtype), regular) * m
        t = mic(b["act_p"] - b["act_r"], b) * m
        u = t / torch.linalg.vector_norm(t, dim=(1, 2), keepdim=True).clamp_min(1.0e-6)
        par = (u * f).sum((1, 2), keepdim=True) * u
        q = compress(mic(b["act_q"] - x, b)) * m
        mid = compress(0.5 * (mic(b["act_r"] - x, b) + mic(b["act_p"] - x, b))) * m
        feat = torch.cat(
            [
                self.z(b["act_z"].clamp(0, 119)),
                c["h0"],
                b["act_is_ads"][..., None].float(),
                norm(f),
                norm(t),
                norm(q),
                norm(mid),
                (f * par).sum(-1, keepdim=True),
            ],
            -1,
        )
        s = self.embed(feat) * m
        d, r, _ = centered_soft_mic_pairs(x, b["reduced_cell"], b["reduced_inv"], b["pbc"], mask=mask)
        w = (
            ((d > 0) & (d < 6) & mask[:, :, None] & mask[:, None, :]).float()
            * (1 + torch.cos(d * math.pi / 6))
            * 0.5
        )
        w = (w / w.sum(2, keepdim=True).clamp_min(1).sqrt()).unsqueeze(-1)
        geom = torch.stack(
            (
                d / 6,
                torch.exp(-d),
                (f[:, :, None] * r).sum(-1),
                (f[:, None] * r).sum(-1),
                (f[:, :, None] * f[:, None]).sum(-1),
            ),
            -1,
        )
        vecs = [f, par, q, mid]
        n = x.size(1)
        for edge, up in zip(self.edges, self.up):
            z = (
                edge(
                    torch.cat(
                        (s[:, :, None].expand(-1, -1, n, -1), s[:, None].expand(-1, n, -1, -1), geom),
                        -1,
                    )
                )
                * w
            )
            s = (s + up(torch.cat([s, z[..., :-2].sum(2)], -1))) * m
            vecs.extend([(z[..., -2:-1] * r).sum(2), (z[..., -1:] * f[:, None]).sum(2)])
        dx = 0.08 * (self.out(s)[..., None] * torch.stack(vecs, dim=2)).sum(2)
        cap = torch.where(b["act_is_ads"][..., None], 0.30, 0.15)
        return (x + dx / torch.sqrt(1 + (norm(dx) / cap) ** 2)) * m


class Refinement(nn.Module):
    def forward(self, b, q, ctx, h, v, phys):
        raw, desc, ok = phys
        mask = b["act_mask"]
        m = mask[..., None]
        f = compress(raw) * m
        t = mic(b["act_p"] - b["act_r"], b) * m
        u = t / torch.linalg.vector_norm(t, dim=(1, 2), keepdim=True).clamp_min(1e-6)
        par = (u * f).sum((1, 2), keepdim=True) * u
        mid = compress(mic(b["act_m"] - q, b)) * m
        r, p = mic(b["act_r"] - q, b), mic(b["act_p"] - q, b)
        center = compress(0.5 * (r + p)) * m
        contrast = compress((p - r) * torch.tanh(norm(p) - norm(r))) * m
        flags = torch.stack((b["act_is_ads"].float(), ok[:, None].expand_as(mask)), -1)
        h = (
            self.embed(
                torch.cat(
                    (
                        h,
                        ctx["e_sym"],
                        desc,
                        flags,
                        norm(f),
                        norm(par),
                        norm(t),
                        norm(mid),
                        norm(center),
                        norm(contrast),
                    ),
                    -1,
                )
            )
            * m
        )
        cell = (b["reduced_cell"], b["reduced_inv"], b["pbc"])

        def edges(d, unit, valid, active):
            w = (valid & (d < 6)).float() * (1 + torch.cos(d * torch.pi / 6)) * 0.5
            w = (w / w.sum(2, keepdim=True).clamp_min(1).sqrt())[..., None]
            cols = [
                d / 6,
                torch.exp(-d),
                torch.exp(-2 * (d - 1.5) ** 2),
                torch.exp(-2 * (d - 2.5) ** 2),
                (unit * f[:, :, None]).sum(-1),
            ]
            if active:
                cols.extend(
                    [
                        (unit * f[:, None]).sum(-1),
                        (f[:, :, None] * f[:, None]).sum(-1),
                        (unit * mid[:, :, None]).sum(-1),
                    ]
                )
            return unit, torch.stack(cols, -1), w

        d, rhat, _ = centered_soft_mic_pairs(q, *cell, mask=mask)
        active = edges(d, rhat, mask[:, :, None] & mask[:, None, :] & (d > 0), True)
        df, uf, _ = centered_soft_mic_bipartite(
            q, b["fix_pos"], *cell, src_mask=mask, dst_mask=b["fix_mask"]
        )
        fixed = edges(df, uf, mask[:, :, None] & b["fix_mask"][:, None], False)
        basis = [
            self.vec(v.transpose(-1, -2)).transpose(-1, -2),
            torch.stack((par, f - par, mid, center, contrast), 2),
        ]
        for block in self.blocks:
            h, local = block(h, ctx["h_f"], f, m, active, fixed)
            basis.append(local)
        dx = 0.08 * (self.readout(h)[..., None] * torch.cat(basis, dim=2)).sum(2)
        cap = torch.where(b["act_is_ads"][..., None], 0.80, 0.40)
        return (q + dx / torch.sqrt(1 + (norm(dx) / cap) ** 2)) * m


class FastDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.draft = make_coord3d_v8c_model(enable_l2=True)

    def rollout(self, b):
        x = b["act_m"]
        ctx = self.draft.encode_static(b)

        def vel(z, t):
            return self.draft(z, x.new_full((len(x),), t), b, static_ctx=ctx)

        for t in (0.0, 0.1):
            half = x + 0.05 * vel(x, t)
            x = x + 0.10 * vel(half, t + 0.05)
        state = {}

        def retain_last(module, args, result):
            state.update(h=result[0], v=result[2])

        hook = self.draft.blocks[-1].register_forward_hook(retain_last)
        try:
            q = (x + 0.8 * vel(x, 0.2)) * b["act_mask"][..., None]
        finally:
            hook.remove()
        return q, ctx, state["h"], state["v"]


WIDTH = 448
DEPTH = 6


class WideBlock(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.pair = nn.Sequential(nn.Linear(2 * d + 8, d), nn.SiLU(), nn.Linear(d, d + 8))
        self.anchor = nn.Sequential(nn.Linear(d + 128 + 5, 128), nn.SiLU(), nn.Linear(128, 132))
        n = 2 * d + 128 + 12
        self.update = nn.Sequential(
            nn.LayerNorm(n), nn.Linear(n, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, h, h_f, f, m, active, fixed):
        def msg(g, t, net):
            _, feat, w = g
            pair = torch.cat(
                (
                    h[:, :, None].expand(-1, -1, t.size(1), -1),
                    t[:, None].expand(-1, h.size(1), -1, -1),
                    feat,
                ),
                -1,
            )
            return net(pair) * w

        a = msg(active, h, self.pair)
        z = msg(fixed, h_f, self.anchor)
        vectors = torch.cat(
            (
                torch.einsum("bijc,bijd->bicd", a[..., WIDTH : WIDTH + 4], active[0]),
                torch.einsum("bijc,bjd->bicd", a[..., WIDTH + 4 :], f),
                torch.einsum("bijc,bijd->bicd", z[..., 128:], fixed[0]),
            ),
            dim=2,
        )
        delta = self.update(
            torch.cat(
                (
                    h,
                    a[..., :WIDTH].sum(2),
                    z[..., :128].sum(2),
                    torch.linalg.vector_norm(vectors, dim=-1),
                ),
                -1,
            )
        )
        return self.norm(h + delta) * m, vectors


class WideRefine(Refinement):
    """Reuse V11A's equivariant vector basis, symmetric endpoints and bounded correction."""

    def __init__(self):
        nn.Module.__init__(self)
        self.embed = nn.Sequential(nn.Linear(256 + 256 + 64 + 8, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.vec = nn.Linear(32, 12, bias=False)
        self.blocks = nn.ModuleList(WideBlock() for _ in range(DEPTH))
        self.readout = nn.Sequential(
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 17 + 12 * DEPTH)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)


def danger(b, q):
    """Exact periodic contacts among movable atoms and between movable and fixed atoms."""
    m = b["act_mask"]
    allpos = torch.cat((q, b["fix_pos"]), 1)
    valid = m[:, :, None] & torch.cat((m, b["fix_mask"]), 1)[:, None, :]
    valid = valid & ~torch.eye(q.size(1), allpos.size(1), device=q.device, dtype=torch.bool)[None]
    d = mic(q[:, :, None] - allpos[:, None], b)
    return (valid & (d.square().sum(-1) < 0.45**2)).any(dim=(1, 2))


def rescue(ds, ids, q, which):
    out = q.clone()
    for j in torch.where(which)[0].tolist():
        i = ids[j]
        a, z = ds.atom_ptr[i : i + 2]
        m = ds.movable[a:z].astype(bool)
        x = ds.reactant[a:z].astype(float)
        x[m] = q[j, : m.sum()].cpu().numpy()
        safe, _, _, _ = compute_safe_probe_from_q(
            x,
            ds.reactant[a:z],
            ds.product[a:z],
            ds.atomic_numbers[a:z],
            m,
            ds.tags[a:z],
            ds.cell[i],
            ds.pbc[i],
        )
        assert np.array_equal(safe[~m], x[~m])
        out[j, : m.sum()] = torch.as_tensor(safe[m], device=q.device, dtype=q.dtype)
    return out


@torch.no_grad()
def live_features(ds, ids, b, q, dp):
    hit = danger(b, q)
    start = rescue(ds, ids, q, hit) if hit.any() else q

    def features(ii, x):
        try:
            return dp(ds, ii, x, True)
        except FloatingPointError:
            if len(ii) == 1:
                return x.new_zeros(x.shape), x.new_zeros((*x.shape[:2], 64)), x.new_zeros(1)
            k = len(ii) // 2
            return tuple(torch.cat(t) for t in zip(features(ii[:k], x[:k]), features(ii[k:], x[k:])))

    f, h, ok = features(ids, start)
    retry = ~hit & ~ok.bool()
    if retry.any():
        start = rescue(ds, ids, start, retry)
        f[retry], h[retry], ok[retry] = features(ids[retry.cpu().numpy()], start[retry])
    ok = ok.bool() & ~danger(b, start)
    valid = ok[:, None, None]
    return start, (torch.where(valid, f, 0.0), torch.where(valid, h, 0.0), ok.float()), hit | retry
