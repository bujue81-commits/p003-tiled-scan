# Tiled proposal scans for spiral fitting

Team: [Chenchen Liu and Fang Yuan](AUTHORS.md), co-leads.

This package reduces redundant interpolation during dense proposal refreshes in spiral fitting. It uses the same winding-major order and existing proposal distributions. The reference path remains the default.

## Results

On one frozen PHerc0332 M6/s1/Vb fit, an RTX 5080 ran the full 60 × 128 × 256 scan plus proposal construction in **23.36 ms** on the original path and **13.59 ms** on the tiled path (medians; **41.8% lower latency**, 8/8 alternating pairs). Incremental peak memory allocated by PyTorch fell from **285.9 MiB to 47.9 MiB** (**83.3% lower**). The separately executed comparison found exact agreement on all 13 checked fields, including native log gaps, probability tables and same-seed draws. [Paired measurements](results/rtx5080-frozen-scan.csv) · [Scope and geometry companion](docs/REPORT.md).

The measured code is the read-only scan wrapper in this package. The optional integration in `scan_opt_in.py` was checked separately on CPU. There was no measurement of end-to-end training speed or text recovery.

## CPU smoke test (no scroll data or GitHub access)

Use Python 3.12 and a CPU-capable PyTorch environment, preferably in a fresh virtual environment. From the folder containing this README:

```text
python -m pip install torch
python smoke_test.py
```

The smoke test checks winding-major ordering on synthetic inputs and detects reuse of an old buffer after a simulated state change. It does not need a Vesuvius account, CT, a model checkpoint, or a clone of the private research repository. The validated run reported 120/120 exact comparisons and detected all 12 intentionally stale controls.

## Reproduce the frozen real-fit comparison

1. In an isolated Python 3.12 environment install PyTorch, NumPy 2.x, SciPy, einops, pyro-ppl and tqdm. For GPU timing, use a build of PyTorch that supports your GPU and install it according to [PyTorch's guide](https://pytorch.org/get-started/locally/). The reported 5080 run used PyTorch 2.11.0+cu128; CPU package verification used 2.9.1+cpu.
2. Make a clone of [ScrollPrize/villa](https://github.com/ScrollPrize/villa) that contains commits `d8f224789bee995f4f7ed9dfb4b5189dbc72041d` and `2546c088cca73607fcbfd2a657177c39524183cf`. The probe reads the pinned objects and does not require you to switch branches.
3. Supply your authorized local PHerc0332 **M6/s1/Vb** `checkpoint_fitted.ckpt` and the root `umbilicus.json` in one directory, acquired from the [organizer's volume index](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/). The checkpoint and model hashes are checked before use. No scan data, weights or original annotations are included or downloaded by this package. See the [organizer's data terms](https://dl.ash2txt.org/LICENSE.txt).
4. Substitute your two local directories. Start with `--small --device cpu --repeats 2` if you want a quick check; omit `--small` for full-grid comparability.

```text
python p003_scan_all_k_frozen_probe.py --villa VILLA_DIR --ckpt-dir CHECKPOINT_DIR --device cuda --tile 1024 --repeats 8
```

Use `--device cpu` to check parity without an NVIDIA GPU. A reported speedup is meaningful only if `parity_pass`, `baseline_stable` and `model_state_unchanged` are true. Timings depend on the device and software build. The program does no training and never evaluates L2 seams.

## Integration

The baseline `build_dilated_scan` is provided in `p003_pherc0332_stage5.py`. `scan_opt_in.build_dilated_scan` has the same two outputs and adds a keyword: `scan_tile=0` keeps the original behavior, `scan_tile=1024` opts into tiling. Use this only with the pinned native transform; each call computes a fresh buffer. Do not use this helper for differentiable spacing calls or carry the buffer across optimizer steps.

**Data source:** EduceLab-Scrolls, via the Vesuvius Challenge. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). Upstream source prerequisites are taken from ScrollPrize/villa at the pinned revisions.

## License

The package code is available under the [MIT License](LICENSE). The license does not apply to third-party checkpoints, scans, or annotations.
