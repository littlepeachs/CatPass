import torch


@torch.no_grad()
def sample_active_v8c_nfe5(model, batch: dict, use_static_cache: bool = True) -> torch.Tensor:
    """2-step midpoint RK2 to t=0.20 + terminal Euler extrapolation (5 dynamic calls, cached static memory)."""
    d0 = batch["act_m"].float().clone()
    b = d0.shape[0]
    act_f = batch["act_mask"].unsqueeze(-1).float()
    static_ctx = model.encode_static(batch) if use_static_cache else None

    v0 = model(d0, d0.new_zeros((b,)), batch, static_ctx=static_ctx)
    s05 = (d0 + 0.05 * v0) * act_f
    v05 = model(s05, d0.new_full((b,), 0.05), batch, static_ctx=static_ctx)
    d1 = (d0 + 0.10 * v05) * act_f

    v10 = model(d1, d0.new_full((b,), 0.10), batch, static_ctx=static_ctx)
    s15 = (d1 + 0.05 * v10) * act_f
    v15 = model(s15, d0.new_full((b,), 0.15), batch, static_ctx=static_ctx)
    d2 = (d1 + 0.10 * v15) * act_f

    v20 = model(d2, d0.new_full((b,), 0.20), batch, static_ctx=static_ctx)
    return (d2 + 0.80 * v20) * act_f


def unpack_dense_to_full_coords(pred_act_cpu: torch.Tensor, batch: dict, g_idx: int) -> torch.Tensor:
    """Reassemble active predicted coordinates and fixed reference coordinates into full [N_atoms, 3] tensor."""
    na = int(batch["n_act_list"][g_idx])
    nf = int(batch["n_fix_list"][g_idx])
    n_tot = int(batch["n_atoms_list"][g_idx])
    out = torch.empty((n_tot, 3), dtype=torch.float32)
    out[batch["act_orig_idx"][g_idx]] = pred_act_cpu[g_idx, :na]
    out[batch["fix_orig_idx"][g_idx]] = batch["fix_ref_positions"][g_idx][:nf]
    return out


@torch.no_grad()
def sample_active_v9a_nfe5(model, batch: dict, use_static_cache: bool = True) -> torch.Tensor:
    """2-step midpoint RK2 from Q to t=0.20 + terminal Euler extrapolation (5 dynamic calls)."""
    d0 = batch["act_q"].float().clone()
    b = d0.shape[0]
    act_f = batch["act_mask"].unsqueeze(-1).float()
    static_ctx = model.encode_static(batch) if use_static_cache else None

    v0 = model(d0, d0.new_zeros((b,)), batch, static_ctx=static_ctx)
    s05 = (d0 + 0.05 * v0) * act_f
    v05 = model(s05, d0.new_full((b,), 0.05), batch, static_ctx=static_ctx)
    d1 = (d0 + 0.10 * v05) * act_f

    v10 = model(d1, d0.new_full((b,), 0.10), batch, static_ctx=static_ctx)
    s15 = (d1 + 0.05 * v10) * act_f
    v15 = model(s15, d0.new_full((b,), 0.15), batch, static_ctx=static_ctx)
    d2 = (d1 + 0.10 * v15) * act_f

    v20 = model(d2, d0.new_full((b,), 0.20), batch, static_ctx=static_ctx)
    return (d2 + 0.80 * v20) * act_f
