# Evidence and limitations

## Frozen scan: engineering benchmark

One RTX 5080, Windows, PyTorch 2.11.0+cu128, CUDA 12.8. Fixed public PHerc0332 M6/s1/Vb fit. Each run used synchronized wall time for scan and proposal only; timing pairs alternated execution order after warm-up. A separate comparison on that frozen state found 13/13 exact fields, with an unchanged model digest. [Paired data](../results/rtx5080-frozen-scan.csv).

| | Original | Tiled (1,024 points) |
|---|---:|---:|
| Median scan + proposal | 23.3617 ms | 13.5925 ms |
| Extra peak allocation | 285.94 MiB | 47.89 MiB |
| Faster paired runs | 0/8 | 8/8 |

The memory figure is peak allocated bytes minus the pre-run allocation, not device capacity, allocator-reserved memory, or total VRAM. The original and tiled predictions here are scan and proposal quantities, not reconstructed geometry or text. A separate 44/44 CPU integration check covered the default fallback, full tiling, remainder tiles and an empty-support case. The 5080 performance data used the frozen probe wrapper, not the applied integration file.

## Same-scroll continuation: companion study, not an engineering speed test

Using the original scanner path in continued optimization on the same PHerc0332 volume, refresh-50 versus IID lowered the equal-winding-weighted collapse penalty by **73.17%** (M6/s1/Vb) and **76.72%** (SWA/s1/Vb) at wall-budget endpoints. Each recipe supplied eight paired blocks, all favoring refresh-50 on this energy measure. SWA's exact paired resampling interval for the latter effect was **[−78.31%, −74.90%]**, to two decimals. These experimental fits are not two independent scrolls.

| At up to the logged 750 ms wall budget | M6 | SWA |
|---|---:|---:|
| W1 f025 mean change | 0.0000 pp | −0.1886 pp |
| W1 off-model points, mean change | +2.625 | +46.875 |
| W1 jumps, mean change | +31.375 | +63.875 |
| W2 f025 mean change | Not measured | −0.2099 pp |
| W2 jumps, mean change | Not measured | +75.625 |

On SWA both windows had more jumps and lower f025 in every paired block. The two evaluation windows had 50,365 and 100,525 trajectory points. They are public same-scroll windows, not independent blind samples or 150,890 independent trials. The initial SWA W2 fixed-denominator score counted 57,379 local hits against 57,380 in the published score (difference −0.000995 pp), with matching initial off-model and jump totals. The reason for the one-point discrepancy was not isolated, and official endpoint parity is not claimed. Logged wall times are taken before cloning the snapshot; offline scoring is excluded. The 400-step and wall endpoints share training trajectories. [Aggregate SWA comparisons](../results/swa-aggregate.csv). The improved penalty does not establish reduced winding errors, better unwrapped surfaces, or readable ink.

**Data and methods.** Data are from EduceLab-Scrolls via the Vesuvius Challenge ([Parsons et al., 2023](https://doi.org/10.48550/arXiv.2304.02084)). Code and results here do not redistribute scroll datasets, fitted checkpoints or scoring annotations. The defensive-mixture technique follows [Hesterberg (1995)](https://doi.org/10.1080/00401706.1995.10484303).
