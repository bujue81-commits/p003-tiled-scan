"""Original dense proposal scan and table from the pinned P003 benchmark."""
from __future__ import annotations
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import p003_pherc0332_gpu_eval as ev


class CompactDilatedScanProposal:
    """Exact unbiased mixture q_c = (1-alpha)*p_c + alpha*h_c using compact active-cell CDF.

    Mathematically identical to GeneralScrollSamplers.sample_mix(scores, alpha), but draws
    the (1-alpha) defensive branch via direct analytic IID and the alpha exploitation branch
    from a compact CDF over only the nonzero active cells (~3k instead of 491k).
    """

    def __init__(self, samplers: ev.GeneralScrollSamplers, scores: torch.Tensor, alpha: float) -> None:
        self.s = samplers
        self.alpha = float(alpha)
        h, _ = samplers._safe_proposal(scores)
        self.h = h  # (n_cells,) FP64
        self.q = (1.0 - self.alpha) * samplers.p_cell + self.alpha * h  # (n_cells,) FP64
        self.w_table = (samplers.p_cell / self.q).to(torch.float32)  # (n_cells,) FP32, max <= 1/(1-alpha)

        nz = torch.nonzero(h > 0, as_tuple=False).squeeze(1)
        if nz.numel() == 0 or nz.numel() == samplers.n_cells:
            self.cold = True
            self.active_cells = None
            self.active_cdf = None
        else:
            self.cold = False
            self.active_cells = nz
            cdf = torch.cumsum(h[nz], dim=0)
            cdf[-1] = 1.0
            self.active_cdf = cdf

    def sample(self, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cold:
            return self.s.sample_iid(gen)
        n = self.s.n_samples
        # Deterministic split n_exp = round(n*alpha), n_iid = n - n_exp gives exact mixture marginal
        # (n_iid/n)*p_c + (n_exp/n)*h_c when alpha = n_exp / n (e.g. 0.75 * 2000 = 1500 exact!).
        n_exp = int(round(n * self.alpha))
        n_iid = n - n_exp
        assert abs(n_exp / n - self.alpha) < 1e-12, "alpha * N must be exact integer"

        # 1. Defensive branch: n_iid direct IID samples from P.
        a, b = 1.0, float(self.s.k_max)
        total_mass = ((b + 1.0) ** 2 - a * a) / 2.0
        u_k = torch.rand(n_iid, device=self.s.device, generator=gen)
        k_i = torch.ceil(torch.sqrt(2.0 * u_k * total_mass + a * a) - 1.0).clamp(min=a, max=b).long()
        th_i = torch.rand(n_iid, device=self.s.device, generator=gen) * (2.0 * math.pi)
        z_i = torch.empty(n_iid, device=self.s.device).uniform_(self.s.z0, self.s.z1, generator=gen)
        th_i, z_i = self.s._clamp_coords(th_i, z_i)
        c_i = self.s.cell_ids(k_i, th_i, z_i)

        # 2. Exploitation branch: n_exp samples from compact active-cell CDF (~3k elements).
        u_c = torch.rand(n_exp, dtype=torch.float64, device=self.s.device, generator=gen)
        u_c = torch.clamp(u_c, max=float(np.nextafter(1.0, 0.0)))
        idx = torch.searchsorted(self.active_cdf, u_c, right=True).clamp(max=self.active_cells.numel() - 1)
        c_e = self.active_cells[idx]
        k_e, th_e, z_e = self.s._sample_from_cells(c_e, gen)

        k = torch.cat([k_i, k_e], dim=0)
        theta = torch.cat([th_i, th_e], dim=0)
        z = torch.cat([z_i, z_e], dim=0)
        cells = torch.cat([c_i, c_e], dim=0)
        w = self.w_table[cells]
        return k, theta, z, w


def build_dilated_scan(
    model,
    samplers: ev.GeneralScrollSamplers,
    ell_min: float,
    n_th_scan: int = 128,
    n_z_scan: int = 256,
) -> tuple[torch.Tensor, float]:
    device = samplers.device
    torch.cuda.synchronize()
    t0 = perf_counter()
    with torch.no_grad():
        th = ((torch.arange(n_th_scan, dtype=torch.float64, device=device) + 0.5) / n_th_scan) * (2.0 * math.pi)
        zv = samplers.z0 + ((torch.arange(n_z_scan, dtype=torch.float64, device=device) + 0.5) / n_z_scan) * samplers.z_span
        thm, zm = torch.meshgrid(th, zv, indexing="ij")
        thf, zf = samplers._clamp_coords(thm.reshape(-1), zm.reshape(-1))
        n_pts = thf.numel()
        scores = torch.zeros(samplers.n_cells, dtype=torch.float64, device=device)
        for k0 in range(1, samplers.k_max + 1, 6):
            ks = torch.arange(k0, min(k0 + 6, samplers.k_max + 1), dtype=torch.long, device=device)
            k_rep = ks.repeat_interleave(n_pts)
            th_rep = thf.repeat(ks.numel())
            z_rep = zf.repeat(ks.numel())
            d = F.relu(ell_min - model.get_native_log_gaps(k_rep, th_rep, z_rep))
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
