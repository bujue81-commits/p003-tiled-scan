"""Optional replacement for the read-only P003 scan. The default remains the baseline."""
from __future__ import annotations
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import p003_pherc0332_gpu_eval as ev


def _scan_native_all_windings(model, theta, z, k_max, tile):
    """One no-grad scan; return native log gaps in the original k-major layout.

    The private transform API here is pinned by the PHerc0332 loader. Do not
    cache this across calls or use it for the differentiable training loss.
    """
    from gap_parameterization import lower_bounded_gap

    gap, _, _, truncate = model._get_transform_parts()
    if truncate is not None:
        raise ValueError("the tiled scan requires an untruncated gap transform")
    ks = torch.arange(1, k_max + 1, dtype=torch.long, device=theta.device)
    sampled = theta.new_empty((k_max, theta.numel()))
    for start in range(0, theta.numel(), tile):
        ix = slice(start, start + tile)
        logits = gap.get_logits_by_winding(theta[ix], z[ix])
        if logits.dtype != sampled.dtype:
            raise ValueError("tiled scan would change the logits dtype")
        selected = ks.clamp(max=logits.shape[-1] - 1)
        sampled[:, ix] = logits.index_select(-1, selected).T
    pieces = []
    for six in sampled.split(6):
        # Reproduce the original contiguous flattened shape for softplus and log.
        native = lower_bounded_gap(
            six.reshape(-1), gap.dr_per_winding.detach(), gap.min_gap,
            gap.softplus_bias, gap.softplus_scale,
        )
        pieces.append(torch.log(native).reshape_as(six))
    return torch.cat(pieces)


def build_dilated_scan(
    model,
    samplers: ev.GeneralScrollSamplers,
    ell_min: float,
    n_th_scan: int = 128,
    n_z_scan: int = 256,
    *,
    scan_tile: int = 0,
) -> tuple[torch.Tensor, float]:
    if type(scan_tile) is not int or scan_tile < 0:
        raise ValueError("scan_tile must be a nonnegative integer")
    device = samplers.device
    torch.cuda.synchronize()
    t0 = perf_counter()
    with torch.no_grad():
        th = ((torch.arange(n_th_scan, dtype=torch.float64, device=device) + 0.5) / n_th_scan) * (2.0 * math.pi)
        zv = samplers.z0 + ((torch.arange(n_z_scan, dtype=torch.float64, device=device) + 0.5) / n_z_scan) * samplers.z_span
        thm, zm = torch.meshgrid(th, zv, indexing="ij")
        thf, zf = samplers._clamp_coords(thm.reshape(-1), zm.reshape(-1))
        n_pts = thf.numel()
        native = (_scan_native_all_windings(model, thf, zf, samplers.k_max, scan_tile)
                  if scan_tile else None)
        scores = torch.zeros(samplers.n_cells, dtype=torch.float64, device=device)
        for k0 in range(1, samplers.k_max + 1, 6):
            ks = torch.arange(k0, min(k0 + 6, samplers.k_max + 1), dtype=torch.long, device=device)
            k_rep = ks.repeat_interleave(n_pts)
            th_rep = thf.repeat(ks.numel())
            z_rep = zf.repeat(ks.numel())
            log_gaps = (model.get_native_log_gaps(k_rep, th_rep, z_rep) if native is None
                        else native[k0 - 1:k0 - 1 + ks.numel()].reshape(-1))
            d = F.relu(ell_min - log_gaps)
            if d.any():
                mask = d > 0
                km, thm2, zm2, dm = k_rep[mask], th_rep[mask], z_rep[mask], d[mask]
                c = samplers.cell_ids(km, thm2, zm2)
                pkm = samplers.pk[km - 1]
                scores.scatter_add_(0, c, dm.to(torch.float64) * (pkm / n_pts))
        grid = scores.view(1, samplers.k_max, samplers.n_theta, samplers.n_z_cells)
        g_pad = F.pad(grid, (1, 1, 0, 0), mode="replicate")
        g_pad = torch.cat([g_pad[:, :, -1:, :], g_pad, g_pad[:, :, :1, :]], dim=2)
        dil = F.max_pool2d(g_pad, kernel_size=3, stride=1)
        scores_dil = (0.85 * grid + 0.15 * dil).reshape(-1)
    torch.cuda.synchronize()
    return scores_dil, (perf_counter() - t0) * 1e3
