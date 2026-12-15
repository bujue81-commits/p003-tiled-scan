"""No-data CPU check for winding-major ordering and cache lifetime."""

import json

import torch

from p003_scan_all_k_contract import candidate_ordered


class SyntheticNativeGap:
    def __init__(self, dtype):
        self.shift = torch.tensor(0.0, dtype=dtype)
        self.dr_per_winding = torch.tensor(7.3, dtype=dtype)
        self.min_gap, self.softplus_bias, self.softplus_scale = 1.0, 4.0, 11.0
        self._pinned_scaled_logits = None

    def get_logits_by_winding(self, theta, z):
        k = torch.arange(62, dtype=theta.dtype)
        return self.shift + .015 * torch.sin(theta[:, None] + k) + (z[:, None] - 2.0 * k) * .00001

    def native(self, k, theta, z):
        value = self.get_logits_by_winding(theta, z)
        return torch.log(lower(value.gather(-1, k[:, None]).squeeze(-1),
                               self.dr_per_winding, self.min_gap,
                               self.softplus_bias, self.softplus_scale))


def lower(latent, dr, minimum, bias, scale):
    return minimum + (dr - minimum) * (
        torch.nn.functional.softplus(latent * scale + bias)
        / torch.nn.functional.softplus(latent.new_tensor(bias)))


def baseline(model, ks, th, z):
    return torch.cat([
        model.native(group.repeat_interleave(th.numel()), th.repeat(group.numel()), z.repeat(group.numel()))
        .reshape(group.numel(), -1) for group in ks.split(6)])


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    checks = negative_controls = 0
    for dtype in (torch.float32, torch.float64):
        theta, z = (v.reshape(-1) for v in torch.meshgrid(
            torch.linspace(-0.01, 6.30, 19, dtype=dtype),
            torch.linspace(689.0, 8394.0, 11, dtype=dtype), indexing="ij"))
        for count in (1, 5, 6, 7, 13, 60):
            m = SyntheticNativeGap(dtype)
            ks = torch.arange(1, count + 1)
            before = baseline(m, ks, theta, z)
            for update in range(2):
                if update:
                    m.shift += .08
                exact = baseline(m, ks, theta, z)
                if update:
                    if torch.equal(before, exact):
                        raise RuntimeError("negative control did not detect the old state")
                    negative_controls += 1
                for tile in (32, 65, 208, 209, 210):
                    result = candidate_ordered(m, lower, ks, theta, z, tile)
                    if not torch.equal(exact, result):
                        raise RuntimeError(f"ordering mismatch: {dtype=}, {count=}, {tile=}, {update=}")
                    checks += 1
    print(json.dumps({"device":"cpu", "torch":torch.__version__, "scope":"synthetic",
                      "exact_checks":checks, "stale_controls_detected":negative_controls}))


if __name__ == "__main__":
    main()
