"""Read-only checkpoint loader and sampler extracted from the pinned P003 benchmark."""
from __future__ import annotations
import ast
import hashlib
import math
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


CKPT_SHA = "d838f9b414a19789225c862fe56d66cd85e1173a3d8b229d1b6b8543500c8055"


MODEL_SHA = "364755384643156ab5de6848b17398e7518a9a73d67ea5249ca552a4bee3a1e6"


UMB_SHA = "c00ac929eb4760834412b76e41b121fcc58e509953aa17eb2acb0be3104f8978"


SRC_COMMIT = "d8f224789bee995f4f7ed9dfb4b5189dbc72041d"


LOSS_COMMIT = "2546c088cca73607fcbfd2a657177c39524183cf"


LOADER_NAMES = (
    "geom_utils", "checkpoint_io", "transforms", "umbilicus",
    "flatten_spiral_checkpoint", "flow_fields", "gap_parameterization",
    "flow_triton", "gap_triton", "flow_grad_smoothing", "sample_spiral", "devices",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def isolate_defs(path: Path, names: set[str], env: dict) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            nodes.append(node)
    if len(nodes) != len(names):
        raise RuntimeError(f"Expected {len(names)} defs from {path.name}, got {len(nodes)}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path.name, "exec"), env)
    return env


class GeneralScrollSamplers:
    """General, non-hardcoded unbiased GPU samplers for any (K, z0, z1, N)."""

    def __init__(
        self,
        k_max: int,
        z0: float,
        z1: float,
        n_samples: int,
        device: torch.device,
        k_groups: int = 20,
        n_theta: int = 8,
        n_z_cells: int = 10,
    ) -> None:
        assert k_max % k_groups == 0, "k_max must be divisible by k_groups"
        self.k_max = k_max
        self.z0 = float(z0)
        self.z1 = float(z1)
        self.z_span = self.z1 - self.z0
        self.n_samples = int(n_samples)
        self.device = device
        self.k_groups = k_groups
        self.group_size = k_max // k_groups
        self.n_theta = n_theta
        self.n_z_cells = n_z_cells
        self.n_cells = k_groups * n_theta * n_z_cells

        # Exact circumference probability P(k) proportional to k + 0.5 for k = 1..k_max.
        ks = torch.arange(1, k_max + 1, dtype=torch.float64, device=device)
        pk = ks + 0.5
        self.total_k_mass = float(pk.sum().item())
        self.pk = pk / self.total_k_mass  # (k_max,)

        # Per-group mass and conditional intra-group CDF for exact conditional k | group.
        pk_g = self.pk.view(k_groups, self.group_size)
        self.p_group = pk_g.sum(dim=1)  # (k_groups,)
        cond_cdf = torch.cumsum(pk_g / self.p_group.unsqueeze(1), dim=1)
        cond_cdf[:, -1] = 1.0
        self.cond_k_cdf = cond_cdf  # (k_groups, group_size)
        self.group_base_k = (torch.arange(k_groups, device=device) * self.group_size + 1).long()

        # Cell prior p_c over (k_groups, n_theta, n_z_cells).
        p_cell = (
            self.p_group[:, None, None]
            / float(n_theta * n_z_cells)
            * torch.ones((1, n_theta, n_z_cells), dtype=torch.float64, device=device)
        ).reshape(-1)
        self.p_cell = p_cell  # (n_cells,), sums to 1 in FP64
        self.u_cell = torch.full((self.n_cells,), 1.0 / self.n_cells, dtype=torch.float64, device=device)
        self.p_cell_cdf = torch.cumsum(self.p_cell, dim=0)
        self.p_cell_cdf[-1] = 1.0

        # Precompute strict FP32 upper bounds for half-open intervals [0, 2pi) and [z0, z1).
        self.two_pi_hi = float(np.nextafter(np.float32(2.0 * math.pi), np.float32(0.0)))
        self.z1_hi = float(np.nextafter(np.float32(self.z1), np.float32(self.z0)))

    def _clamp_coords(self, theta: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return theta.to(torch.float32).clamp(0.0, self.two_pi_hi), z.to(torch.float32).clamp(self.z0, self.z1_hi)

    def _sample_k_in_group(self, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        cdf = self.cond_k_cdf[g]  # (N, group_size)
        # Strict right-open comparison avoids selecting a zero-probability slot.
        offset = (u.unsqueeze(1) >= cdf[:, :-1]).sum(dim=1)
        return self.group_base_k[g] + offset

    def sample_iid(self, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.n_samples
        a = 1.0
        b = float(self.k_max)
        total_mass = ((b + 1.0) ** 2 - a * a) / 2.0
        u = torch.rand(n, device=self.device, generator=gen)
        k = torch.ceil(torch.sqrt(2.0 * u * total_mass + a * a) - 1.0).clamp(min=a, max=b).long()
        theta = torch.rand(n, device=self.device, generator=gen) * (2.0 * math.pi)
        z = torch.empty(n, device=self.device).uniform_(self.z0, self.z1, generator=gen)
        theta, z = self._clamp_coords(theta, z)
        w = torch.ones(n, dtype=torch.float32, device=self.device)
        return k, theta, z, w

    def sample_strat_kz(self, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_z = self.n_samples // self.k_groups
        assert n_z * self.k_groups == self.n_samples
        g = torch.arange(self.k_groups, device=self.device).repeat_interleave(n_z)
        z_idx = torch.arange(n_z, device=self.device).repeat(self.k_groups)
        u_k = torch.rand(self.n_samples, dtype=torch.float64, device=self.device, generator=gen)
        u_th = torch.rand(self.n_samples, dtype=torch.float64, device=self.device, generator=gen)
        u_z = torch.rand(self.n_samples, dtype=torch.float64, device=self.device, generator=gen)
        k = self._sample_k_in_group(g, u_k)
        theta = u_th * (2.0 * math.pi)
        z = self.z0 + ((z_idx.to(torch.float64) + u_z) / float(n_z)) * self.z_span
        theta, z = self._clamp_coords(theta, z)
        w = (self.n_samples * self.p_group[g] / float(n_z)).to(torch.float32)
        return k, theta, z, w

    def _safe_proposal(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Coherent cold fallback when history is zero, subnormal, or non-finite."""
        s = scores.to(torch.float64)
        total = s.sum()
        if not torch.isfinite(total) or float(total.item()) <= 1e-300:
            h = self.p_cell
        else:
            h = s / total
            if not torch.isfinite(h).all() or float(h.sum().item()) <= 0.0:
                h = self.p_cell
        cdf = torch.cumsum(h, dim=0)
        cdf[-1] = 1.0
        return h, cdf

    def _sample_from_cells(
        self, cells: torch.Tensor, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = cells.numel()
        g = torch.div(cells, self.n_theta * self.n_z_cells, rounding_mode="floor")
        rem = cells - g * (self.n_theta * self.n_z_cells)
        ti = torch.div(rem, self.n_z_cells, rounding_mode="floor")
        zi = rem - ti * self.n_z_cells
        u_k = torch.rand(n, dtype=torch.float64, device=self.device, generator=gen)
        u_th = torch.rand(n, dtype=torch.float64, device=self.device, generator=gen)
        u_z = torch.rand(n, dtype=torch.float64, device=self.device, generator=gen)
        k = self._sample_k_in_group(g, u_k)
        theta = ((ti.to(torch.float64) + u_th) / float(self.n_theta)) * (2.0 * math.pi)
        z = self.z0 + ((zi.to(torch.float64) + u_z) / float(self.n_z_cells)) * self.z_span
        theta, z = self._clamp_coords(theta, z)
        return k, theta, z

    def _draw_cells_from_cdf(self, cdf: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
        # Clamp strictly below 1.0 so zero-mass trailing cells are never selected.
        u = torch.rand(n, dtype=torch.float64, device=self.device, generator=gen)
        u = torch.clamp(u, max=float(np.nextafter(1.0, 0.0)))
        return torch.searchsorted(cdf, u, right=True).clamp(max=self.n_cells - 1)

    def cell_ids(self, k: torch.Tensor, theta: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        g = torch.div(k - 1, self.group_size, rounding_mode="floor").clamp(0, self.k_groups - 1)
        ti = torch.floor(theta.to(torch.float64) / (2.0 * math.pi) * self.n_theta).long().clamp(0, self.n_theta - 1)
        zi = torch.floor((z.to(torch.float64) - self.z0) / self.z_span * self.n_z_cells).long().clamp(0, self.n_z_cells - 1)
        return (g * self.n_theta + ti) * self.n_z_cells + zi

    def sample_mix(
        self, scores: torch.Tensor, alpha: float, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, _ = self._safe_proposal(scores)
        q = (1.0 - alpha) * self.p_cell + alpha * h
        q_cdf = torch.cumsum(q, dim=0)
        q_cdf[-1] = 1.0
        cells = self._draw_cells_from_cdf(q_cdf, self.n_samples, gen)
        k, theta, z = self._sample_from_cells(cells, gen)
        w = (self.p_cell[cells] / q[cells]).to(torch.float32)
        return k, theta, z, w, cells

    def sample_strat_mix(
        self, scores: torch.Tensor, alpha: float, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_exp = int(round(self.n_samples * alpha))
        n_str = self.n_samples - n_exp
        assert n_str % self.k_groups == 0, "n_str must divide evenly by k_groups"
        n_z_str = n_str // self.k_groups
        assert n_z_str % self.n_z_cells == 0, "n_z_str must be a multiple of n_z_cells"

        # Stratified exploration component (uniform marginal u_c = 1/n_cells over all cells).
        g_s = torch.arange(self.k_groups, device=self.device).repeat_interleave(n_z_str)
        zi_s = torch.arange(n_z_str, device=self.device).repeat(self.k_groups)
        u_k = torch.rand(n_str, dtype=torch.float64, device=self.device, generator=gen)
        u_th = torch.rand(n_str, dtype=torch.float64, device=self.device, generator=gen)
        u_z = torch.rand(n_str, dtype=torch.float64, device=self.device, generator=gen)
        k_s = self._sample_k_in_group(g_s, u_k)
        th_s = u_th * (2.0 * math.pi)
        z_s = self.z0 + ((zi_s.to(torch.float64) + u_z) / float(n_z_str)) * self.z_span
        th_s, z_s = self._clamp_coords(th_s, z_s)
        c_s = self.cell_ids(k_s, th_s, z_s)

        # Exploitation component from coherent safe proposal h.
        h, h_cdf = self._safe_proposal(scores)
        c_e = self._draw_cells_from_cdf(h_cdf, n_exp, gen)
        k_e, th_e, z_e = self._sample_from_cells(c_e, gen)

        k = torch.cat([k_s, k_e], dim=0)
        theta = torch.cat([th_s, th_e], dim=0)
        z = torch.cat([z_s, z_e], dim=0)
        cells = torch.cat([c_s, c_e], dim=0)

        # Unified MIS balance-heuristic denominator q_c = (1-alpha)*u_c + alpha*h_c.
        q = (1.0 - alpha) * self.u_cell + alpha * h
        w = (self.p_cell[cells] / q[cells]).to(torch.float32)
        return k, theta, z, w, cells


def load_real_pherc0332(villa: Path, ckpt_dir: Path, device: torch.device):
    ckpt_path = ckpt_dir / "checkpoint_fitted.ckpt"
    umb_path = ckpt_dir / "umbilicus.json"
    deps_dir = ckpt_dir / "deps"
    if deps_dir.exists():
        sys.path.insert(0, str(deps_dir))

    assert sha256_file(ckpt_path) == CKPT_SHA, "checkpoint SHA-256 mismatch"
    assert sha256_file(umb_path) == UMB_SHA, "umbilicus SHA-256 mismatch"

    tmp = tempfile.TemporaryDirectory()
    tdir = Path(tmp.name)
    for name in LOADER_NAMES:
        blob = subprocess.check_output(["git", "-C", str(villa), "show", f"{SRC_COMMIT}:spiral-fitting/{name}.py"])
        (tdir / f"{name}.py").write_bytes(blob)
    loss_blob = subprocess.check_output(["git", "-C", str(villa), "show", f"{LOSS_COMMIT}:spiral-fitting/losses.py"])
    (tdir / "external_losses.py").write_bytes(loss_blob)

    sys.path.insert(0, str(tdir))
    from checkpoint_io import model_state_sha256
    from geom_utils import cached_scalar_tensor
    from transforms import SpiralAndTransform
    from umbilicus import json_umbilicus_z_to_yx

    fsc = isolate_defs(
        tdir / "flatten_spiral_checkpoint.py",
        {"MODEL_CONFIG_KEYS", "_checkpoint_config", "_build_model"},
        dict(Path=Path, torch=torch, np=np, SpiralAndTransform=SpiralAndTransform, json_umbilicus_z_to_yx=json_umbilicus_z_to_yx),
    )
    loss_env = isolate_defs(
        tdir / "external_losses.py",
        {"_sample_windings_by_circumference", "get_min_spacing_loss"},
        dict(torch=torch, np=np, F=F, _cached_scalar_tensor=cached_scalar_tensor),
    )

    with torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    ):
        ck = torch.load(ckpt_path, weights_only=True, map_location="cpu", mmap=True)
    cfg = fsc["_checkpoint_config"](ck)
    z0, z1 = int(ck["z_begin"]), int(ck["z_end"])
    assert (z0, z1) == (690, 8395), f"Unexpected z bounds: {(z0, z1)}"
    assert (
        int(cfg["shell_outer_winding_idx"]),
        int(cfg["sample_count_minimum_spacing_independent_samples"]),
        float(cfg["dense_min_spacing_d_min_wv"]),
    ) == (62, 2000, 6.0)
    sha = model_state_sha256(ck["spiral_and_transform"], ck.get("frozen_epochs", ()), z0, z1)
    assert sha == ck["model_state_sha256"] == MODEL_SHA, f"Model SHA mismatch: {sha}"

    model = fsc["_build_model"](ck, cfg, umb_path, device)
    model.eval()
    return tmp, model, cfg, loss_env["get_min_spacing_loss"], model_state_sha256, ck
