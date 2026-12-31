"""Periodic adaptation of tuoping/MolGEN (e6f675b). See licenses/MolGEN-LICENSE."""

import math
from functools import lru_cache
from itertools import product

import numpy as np
import torch
from torch import Tensor, nn


@lru_cache(None)
def edges(n):
    return np.stack(np.where(~np.eye(n, dtype=bool)))


@lru_cache(None)
def lattice(device):
    return torch.tensor(list(product([-1.0, 0.0, 1.0], repeat=3)), device=device)


def mv(d, c):
    return torch.bmm(d[:, None], c).squeeze(1)


def mic(d, b, g):
    with torch.no_grad():
        c = b["reduced_cell"][g]
        offset = mv(mv(d, b["inv"][g]).floor(), c)
        choices = (d - offset)[:, None, :] + b["shifts"][g]
        idx = choices.square().sum(-1).argmin(-1)
        shift = b["shifts"][g, idx] - offset
    return d + shift


def pool(x, g, n):
    return x.new_zeros(n).index_add_(0, g, x)


def smooth_vector(d, b, g):
    # Symmetric averaging at the Wigner-Seitz boundary prevents a discontinuous
    # direction from entering the vector readout at exact image ties.
    with torch.no_grad():
        offset = mv(mv(d, b["inv"][g]).floor(), b["reduced_cell"][g])
        choices = (d - offset)[:, None] + b["shifts"][g]
        w = (-choices.norm(dim=-1) / 0.05).softmax(1)
        shift = (w[..., None] * b["shifts"][g]).sum(1) - offset
    return d + shift


def draw(b):
    device = b["source"].device
    return (
        torch.cat(
            [
                torch.randn(
                    n,
                    3,
                    device=device,
                    generator=torch.Generator(device=device).manual_seed(7351 + int(k)),
                )
                for n, k in zip(b["counts"], b["ids"])
            ]
        )
        * b["movable"][:, None]
    )


def geom(b, x):
    i, j = b["edge_index"]
    u = smooth_vector(x[i] - x[j], b, b["edge_graph"])
    r = mic(x[i] - x[j], b, b["edge_graph"]).norm(dim=-1)
    return u / r[:, None].clamp_min(1.0e-5), r


def degree(i, x):
    return pool(x.new_ones(len(i)), i, len(x)).clamp_min(1.0)[:, None]


def agg(i, msg, x):
    return msg.new_zeros((len(x), *msg.shape[1:])).index_add_(0, i, msg)


def mlp(a, h, c):
    return nn.Sequential(nn.Linear(a, h), nn.SiLU(), nn.Linear(h, c))


class MLP(nn.Module):
    """Multi-layer perceptron."""

    def __init__(self, dims: list[int], act=None) -> None:
        """
        Args:
            dims (list of int): Input, hidden, and output dimensions.
            act (activation function, or None): Activation function that
                applies to all but the output layer. For example, 'nn.ReLU()'.
                If None, no activation function is applied.
        """
        super().__init__()
        self.dims = dims
        self.act = act

        num_layers = len(dims)

        layers = []
        for i in range(num_layers - 1):
            layers += [nn.Linear(dims[i], dims[i + 1])]
            if (act is not None) and (i < num_layers - 2):
                layers += [act]

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(dims={self.dims}, act={self.act})"


def graph_softmax(scores, index, dim_size):
    maximum = scores.new_full((dim_size, scores.size(1)), -torch.inf)
    maximum.scatter_reduce_(0, index[:, None].expand_as(scores), scores.detach(), "amax")
    numer = (scores - maximum[index]).exp()
    return numer / torch.zeros_like(maximum).index_add_(0, index, numer)[index].clamp_min(1.0e-12)


class EquivariantAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, edge_dim: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.edge_dim = edge_dim
        self.W_Q = nn.Linear(dim, dim)
        self.W_K = nn.Linear(dim, dim)
        self.W_Vh = nn.Linear(dim, dim)
        self.W_Vv = nn.Parameter(torch.empty(dim, dim))
        self.W_Oh = nn.Parameter(torch.empty(dim, dim))
        self.W_Ov = nn.Parameter(torch.empty(dim, dim))
        self.edge_bias = MLP([edge_dim, edge_dim, num_heads], act=nn.SiLU())

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_Vv, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_Oh, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_Ov, a=math.sqrt(5))

    def forward(
        self, h: Tensor, v: Tensor, edge_index: Tensor, edge_attr: Tensor, edge_len: Tensor
    ) -> tuple[Tensor, Tensor]:
        query_nodes = h
        num_nodes = h.size(0)
        i = edge_index[0]
        j = edge_index[1]

        # Query, key, value embedding
        d_k = self.dim // self.num_heads
        query = self.W_Q(h).view(-1, self.num_heads, d_k)[j]
        key = self.W_K(h).view(-1, self.num_heads, d_k)[i]
        value_h = self.W_Vh(h).view(-1, self.num_heads, d_k)[i]
        value_v = torch.einsum("ndi, df -> nfi", v, self.W_Vv).view(-1, self.num_heads, d_k, 3)[i]

        # Multi-head attention
        scores = (query * key).sum(dim=-1) / math.sqrt(d_k) - edge_len + self.edge_bias(edge_attr)
        alpha = graph_softmax(scores, index=j, dim_size=num_nodes)

        h = (alpha[..., None] * value_h).view(-1, self.dim)
        h = agg(j, h, query_nodes)

        v = (alpha[..., None, None] * value_v).view(-1, self.dim, 3)
        v = agg(j, v, query_nodes)

        dh = h @ self.W_Oh
        dv = torch.einsum("ndi, df -> nfi", v, self.W_Ov)
        return dh, dv

    def extra_repr(self) -> str:
        return (
            f"(W_Vv): tensor({list(self.W_Vv.shape)}, requires_grad={self.W_Vv.requires_grad}) \n"
            + f"(W_Oh): tensor({list(self.W_Oh.shape)}, requires_grad={self.W_Oh.requires_grad}) \n"
            + f"(W_Ov): tensor({list(self.W_Ov.shape)}, requires_grad={self.W_Ov.requires_grad})"
        )


class EquivariantFeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.ff_dim = ff_dim
        self.W1 = nn.Parameter(torch.empty(dim, dim))
        self.W2 = nn.Parameter(torch.empty(dim, dim))
        self.ffn1 = MLP([dim * 2, ff_dim, dim], act=nn.SiLU())
        self.ffn2 = MLP([dim * 2, ff_dim, dim], act=nn.SiLU())
        self.norm = nn.LayerNorm(dim)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))

    def forward(self, h: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        v1 = torch.einsum("ndi, df -> nfi", v, self.W1)
        v2 = torch.einsum("ndi, df -> nfi", v, self.W2)
        v1_norm = torch.linalg.norm(v1, dim=-1)
        dh = self.ffn1(torch.cat([h, v1_norm], dim=-1))
        u = self.ffn2(torch.cat([h, v1_norm], dim=-1))
        dv = self.norm(u)[..., None] * v2
        return dh, dv

    def extra_repr(self) -> str:
        return (
            f"(W1): tensor({list(self.W1.shape)}, requires_grad={self.W1.requires_grad}) \n"
            + f"(W2): tensor({list(self.W2.shape)}, requires_grad={self.W2.requires_grad}) "
        )


class EquivariantTransformerLayer(nn.Module):
    """Equivariant transformer attention and feedforward layer.

    Reference: https://arxiv.org/pdf/2402.12714
    """

    def __init__(self, dim: int, num_heads: int, ff_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.attn = EquivariantAttention(dim, num_heads, edge_dim)
        self.feedforward = EquivariantFeedForward(dim, ff_dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self, h: Tensor, v: Tensor, edge_index: Tensor, edge_attr: Tensor, edge_len: Tensor
    ) -> tuple[Tensor, Tensor]:
        # Attention
        dh, dv = self.attn(self.norm1(h), v, edge_index, edge_attr, edge_len)
        h = h + dh
        v = v + dv

        # Feedfoward
        dh, dv = self.feedforward(self.norm2(h), v)
        h = h + dh
        v = v + dv
        return h, v


class MolGEN(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.z = nn.Embedding(119, h)
        self.tag = nn.Embedding(3, h)
        self.time = mlp(1, h, h)
        self.register_buffer("centers", torch.linspace(0, 12, 96))
        self.radial = mlp(96, 128, 120)
        self.pair = nn.Linear(h, 120)
        self.reaction = mlp(360, h, h)
        self.edge = mlp(3 * h, h, h)
        self.scalar = mlp(2 * h, h, h)
        self.vec = mlp(h, h, h)
        self.layers = nn.ModuleList(EquivariantTransformerLayer(h, 8, 768, h) for _ in range(6))
        self.gate = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.Sigmoid())
        self.out = nn.Linear(h, 1, bias=False)

    def field(self, b, x, t):
        i, j = b["edge_index"]
        # A common periodic pair index aligns TS/R/P messages atom by atom.
        u, r = geom(b, x)
        dr, dp = b["d_r"], b["d_p"]
        take = (r < 12.0) | (dr < 12.0) | (dp < 12.0)
        i, j, r, u, dr, dp = (a[take] for a in (i, j, r, u, dr, dp))
        f = self.z(b["z"]) + self.tag(b["tags"])
        pair = self.pair(f)
        factors = pair[i] * pair[j]

        def message(d):
            radial = self.radial(torch.exp(-((d[:, None] - self.centers) / 0.22).square()))
            return radial * factors * (0.5 + 0.5 * (torch.pi * (d / 12).clamp_max(1)).cos())[:, None]

        edge = self.reaction(torch.cat([message(r), message(dr), message(dp)], 1))
        msg = self.edge(torch.cat((f[i], f[j], edge), 1))
        norm = degree(i, x).rsqrt()
        h = (
            self.scalar(torch.cat([f, agg(i, msg * f[j], x) * norm], 1))
            + self.time(t[:, None])[b["graph"]]
        )
        v = agg(i, self.vec(msg)[:, :, None] * u[:, None, :], x) * norm[:, :, None]
        edges = torch.stack((j, i))
        for layer in self.layers:
            h, v = layer(h, v, edges, edge, r[:, None])
        return (
            self.out((self.gate(h)[:, :, None] * v).transpose(1, 2)).squeeze(-1) * b["movable"][:, None]
        )

    def sample(self, b, nfe):
        x = b["source"] + draw(b)
        for k in range(nfe):
            t = x.new_full((b["n_graphs"],), k / nfe)
            x = x + self.field(b, x, t) / nfe
        return x


@torch.no_grad()
def predict(model, rows):
    """20 Euler steps with one reproducible noise draw per reaction."""
    from ase.geometry import minkowski_reduce

    device = next(model.parameters()).device
    counts = [len(r["tags"]) for r in rows]
    ptr = np.cumsum([0] + counts)

    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)

    def cat(k, dtype=torch.float32):
        return tensor(np.concatenate([r[k] for r in rows]), dtype)

    graph = tensor(np.repeat(np.arange(len(rows)), counts), torch.long)
    cells = np.array([minkowski_reduce(r["cell"], r["pbc"])[0] for r in rows])
    b = dict(
        counts=counts,
        graph=graph,
        n_graphs=len(rows),
        ids=[r["sample_index"] for r in rows],
        z=cat("atomic_numbers", torch.long),
        tags=cat("tags", torch.long),
        movable=cat("movable_mask", torch.bool),
        reduced_cell=tensor(cells),
        inv=tensor(np.linalg.inv(cells)),
    )
    b["shifts"] = lattice(device) @ b["reduced_cell"]
    i, j = b["edge_index"] = tensor(
        np.concatenate([edges(n) + o for n, o in zip(counts, ptr)], axis=1), torch.long
    )
    b["edge_graph"] = g = graph[i]
    r, p = cat("reactant_positions"), cat("product_positions")
    b["source"] = 0.5 * (r + p)
    b["d_r"], b["d_p"] = [mic(x[i] - x[j], b, g).norm(dim=-1) for x in (r, p)]
    x = model.sample(b, 20).cpu().numpy()
    result = []
    for row, a, z in zip(rows, ptr[:-1], ptr[1:]):
        y = row["reactant_positions"].astype(float)
        m = row["movable_mask"]
        y[m] = x[a:z][m]
        result.append(y)
    return result
