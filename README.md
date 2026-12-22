# R2-Dreamer (Apple MLX Port)

Apple Silicon ([MLX](https://github.com/ml-explore/mlx)) port of the official PyTorch implementation of [R2-Dreamer](https://openreview.net/forum?id=Je2QqXrcQq) (ICLR 2026) — a decoder-free, augmentation-free world model with Barlow-Twins redundancy reduction on latent representations.

This repository focuses on the **`r2dreamer` path** in `float32`, runs natively on Apple Silicon Macs (M-series and A-series chips via Unified Memory), has **zero PyTorch runtime dependencies**, and includes an SSD-backed NumPy replay buffer designed for low-RAM machines (e.g., 8 GB Macs).

> **Upstream reference:** [nm512/r2dreamer](https://github.com/nm512/r2dreamer) (`r2dreamer-main/`, read-only reference for all numerical parity tests).

---

## What Is Included

- **Core world model & agent (`r2dreamer` path, `float32`):**
  - `tools.py` (`to_f32`, `to_i32`, `rpad`, `weight_init_`, `tensorstats`, `compute_rms`, `compute_global_norm`, `convert`, `Every`, `Once`)
  - `distributions.py` (`symlog`, `symexp`, `unimix_logits`, `OneHotDist` with straight-through gradients, `MultiOneHotDist`, `TwoHot`, `MSEDist`, `SymlogDist`, `Bound`, `bounded_normal`, `normal_std_fixed`, `binary`, `symexp_twohot`, `kl`)
  - `optim/` (functional `LaProp` optimizer and `clip_grad_agc` via `mlx.utils.tree_flatten` / `tree_unflatten`)
  - `networks.py` (`LambdaLayer`, `BlockLinear`, `Conv2dSamePad`, `RMSNorm2D`, `ConvEncoder`, `MultiEncoder`, `MLP`, `MLPHead`, `Projector`, `ReturnEMA`) — native `NHWC` convolutions with `NHWC -> NCHW` transpose right before flatten to match PyTorch feature ordering 1:1
  - `rssm.py` (`Deter`, `RSSM`)
  - `dreamer.py` (`Dreamer` with Barlow-Twins loss using `ddof=1`, `mx.stop_gradient` target paths, frozen EMA `_slow_value`, non-finite gradient guard, and optional `--compile` via `mx.compile`)
- **Official base configs (`configs.py`):**
  - Exact model sizes from upstream (`size12M`, `size25M`, `size50M`, `size100M`, `size200M`, `size400M`)
  - Exact environment presets (`dmc_vision`, `dmc_proprio`, `atari100k`, `crafter`, `metaworld`, `memorymaze`)
- **SSD-backed replay buffer (`buffer.py`):**
  - Pure NumPy uncompressed `.npy` episode storage with `mmap_mode="r"` window slicing
  - Bounded in-RAM LRU cache list (default max 2 windows of `batch_length + 1`), `uint8` `64x64x3` frames, optional `frame_stack=2`
- **Training loop (`trainer.py`, `train.py`):**
  - Online collection, evaluation, JSONL logging (`metrics.jsonl`), bit-exact `safetensors` checkpointing (`--resume`), built-in `DummyPixelEnv`, optional `gym:<EnvID>`, and all Apple-Silicon-compatible `r2dreamer` environments (`envs/`)

### Scope / Not Included
- `dreamer` (decoder/reconstruction), `infonce`, and `dreamerpro` representation losses are intentionally omitted to keep this port focused on `r2dreamer`.
- `isaaclab` is excluded because it requires NVIDIA CUDA/RTX on Linux.
- Training runs in `float32` (no `bfloat16` autocast).

---

## Installation

Tested on macOS (Apple Silicon, Python 3.12, `mlx 0.33.0`, `numpy 2.5.5`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional Environment Backends
Install only the suites you want to train on:

```bash
pip install crafter                                  # Crafter
pip install dm_control mujoco                        # DMC Vision / Proprio (+ lxml for dmc_subtle)
pip install ale_py                                   # Atari 100k (supply ROMs via AutoROM or ALE_ROM_PATH)
pip install metaworld mujoco                         # Meta-World
pip install memory_maze mujoco dm_control gym==0.26.2  # Memory Maze
```

*(On macOS, do not set `MUJOCO_GL=egl`; leave it unset or use `glfw`.)*

---

## Quick Start

### Smoke run (built-in dummy pixel environment)
```bash
python train.py --env dummy --model size12M --batch-size 4 --batch-length 16 --steps 2000 --logdir ./runs/dummy_test
```

### Enable `mx.compile` (pure `float32`, faster steady-state training)
```bash
python train.py --env dummy --model size12M --compile --batch-size 4 --batch-length 16 --steps 2000 --logdir ./runs/dummy_compiled
```

### Train on an R2-Dreamer benchmark
```bash
python train.py --env crafter --model size12M --batch-size 4 --batch-length 16 --steps 10000
python train.py --env dmc_vision --task dmc_walker_walk --model size12M --batch-size 4 --batch-length 16 --steps 10000
python train.py --env dmc_proprio --task dmc_walker_walk --model size12M --batch-size 4 --batch-length 16 --steps 10000
python train.py --env atari100k --task atari_alien --model size12M --batch-size 4 --batch-length 16 --steps 10000
```

### Resume from a checkpoint
```bash
python train.py --env dummy --model size12M --resume ./runs/dummy_test/checkpoint --steps 4000
```

On Macs with more Unified Memory (16–128+ GB), omit `--batch-size`/`--batch-length` to use the upstream defaults (`16x64`) or choose `--model size25M` .. `size400M`.

---

## Available Benchmarks

Adapted from the upstream `r2dreamer` README:

| Environment        | Observation | Action | Budget | Description |
|-------------------|---|---|---|-----------------------|
| [Meta-World](https://github.com/Farama-Foundation/Metaworld) | Image | Continuous | 1M | Robotic manipulation with complex contact interactions.|
| [DMC Proprio](https://github.com/deepmind/dm_control) | State | Continuous | 500K | DeepMind Control Suite with low-dimensional inputs. |
| [DMC Vision](https://github.com/deepmind/dm_control) | Image | Continuous |1M| DeepMind Control Suite with high-dimensional images inputs. |
| [DMC Subtle](envs/dmc_subtle.py) | Image | Continuous |1M| DeepMind Control Suite with tiny task-relevant objects. |
| [Atari 100k](https://github.com/Farama-Foundation/Arcade-Learning-Environment) | Image | Discrete |400K| 26 Atari games. |
| [Crafter](https://github.com/danijar/crafter) | Image | Discrete |1M| Survival environment to evaluates diverse agent abilities.|
| [Memory Maze](https://github.com/jurgisp/memory-maze) | Image |Discrete |100M| 3D mazes to evaluate RL agents' long-term memory.|
| ~~[IsaacLab](https://github.com/isaac-sim/IsaacLab)~~ *(CUDA-only, not supported on Apple Silicon)* | State / Image | Continuous | 0.5M–1M | GPU-parallelized robotic simulation. |

---

## Verification & Benchmarks (MacBook Neo, 8 GB Unified Memory)

All numerical parity tests compare directly against an unmodified checkout of `r2dreamer-main/` (placed alongside this directory) in `float32` using `mlx 0.33.0`, `torch 2.16.0`, and `numpy 2.5.5`.

### Numerical Parity
| Test | Result |
|---|---|
| `tests/test_block1_distributions.py` (`tools`, `distributions`, `LaProp`, `AGC`) | `strict max_abs_diff = 7.629e-06` (`LaProp` 12 steps = `0.000e+00`, `symexp`/`symexp_twohot` `abs/max <= 1.891e-06`) |
| `tests/test_block2_networks.py` (`BlockLinear`, `Conv2dSamePad`, `RMSNorm2D`, `MultiEncoder`, `MLPHead`, `Projector`, `ReturnEMA`) | `max_abs_diff = 5.913e-05` (`BlockLinear` fwd/grad_w = `0.0`, `ReturnEMA` = `0.0`) |
| `tests/test_block3_rssm.py` (`RSSM` + Barlow-Twins) | `max_abs_diff = 3.219e-06` (`total_loss = 0.0`, all 27 RSSM grads `abs/max <= 1.454e-06`) |
| `tests/test_block4_dreamer.py` (2 full training updates, 70,377 params) | `max_abs_diff = 4.578e-05` (Step 1: 6/8 losses `0.0`, all params `<= 8.941e-08`; Step 2: all params `<= 1.834e-05`) |
| `tests/test_block5_buffer.py` (`SSDReplayBuffer`, 50 eps × 64 frames, 20 batches) | `peak_tracemalloc = 5.46 MB` (`frame_stack=1`) / `7.16 MB` (`frame_stack=2`) |
| `tests/test_trainer_e2e.py` (`size12M`, checkpoint roundtrip) | `ckpt_diff = 0.0e+00`, `RSS = 385.8 MB` / `MetalPk = 800.5 MB` (`frame_stack=1`) |
| `tests/test_envs.py` (wrappers parity, `ParallelEnv`, discrete/proprio/continuous E2E) | Passed (`6.92s`) |

### PyTorch vs. MLX Throughput (1.42M-param config, `B=4, T=16, H=5`, `fp32`)
| Backend | `act/s` | `upd/s` | Peak RSS | Metal Peak | `L@1 → L@10 → L@20` |
|---|---:|---:|---:|---:|---:|
| PyTorch CPU | 946.6 | 9.28 | 563.8 MB | n/a | 31.74 → 31.66 → 31.30 |
| PyTorch MPS | 752.4 | 11.44 | 565.2 MB | n/a | 31.61 → 31.34 → 31.74 |
| **MLX (eager)** | **1603.4** | **23.33** | **90.5 MB** | **276.4 MB** | **31.77 → 31.81 → 31.30** |

### `mx.compile` on Official `size12M` (11.84M params, `B=4, T=16, H=5`, `fp32`)
| Mode | Warmup | Throughput | Metal Peak | `L@20` |
|---|---:|---:|---:|---:|
| `eager` (default) | 0.331s | 4.33 upd/s | 898.6 MB | 73.04 |
| `compiled` (`--compile`) | 4.956s | **5.16 upd/s (1.19×)** | 1077.7 MB | 73.04 |

Parity between `eager` and `compiled` over 2 full deterministic steps: `0.000e+00` on losses, `0.000e+00` (step 1) / `2.910e-11` (step 2) on parameters; PRNG flow and graph-internal `NaN` skipping verified (`params_changed=0.0`).

---

## Running Tests

Place the upstream `r2dreamer-main/` directory next to this repo to run the numerical parity tests:

```bash
python tests/test_block1_distributions.py
python tests/test_block2_networks.py
python tests/test_block3_rssm.py
python tests/test_block4_dreamer.py
python tests/test_block5_buffer.py
python tests/test_trainer_e2e.py
python tests/test_envs.py
python tests/test_compile_parity.py
python tests/benchmark_pytorch_vs_mlx.py
```

---

## License & Acknowledgments

- Released under the [MIT License](LICENSE), preserving the upstream copyright of [r2dreamer](https://github.com/nm512/r2dreamer) (`Copyright (c) 2026 Naoki Morihira`).
- `optim/laprop.py` is ported from the upstream MIT-licensed [LaProp optimizer](https://github.com/Z-T-WANG/LaProp-Optimizer) (`Copyright (c) 2020 Wang, T. Zhikang`).

---

## Citation

If you find this code useful, please consider citing:

```bibtex
@inproceedings{
morihira2026rdreamer,
title={R2-Dreamer: Redundancy-Reduced World Models without Decoders or Augmentation},
author={Naoki Morihira and Amal Nahar and Kartik Bharadwaj and Yasuhiro Kato and Akinobu Hayashi and Tatsuya Harada},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=Je2QqXrcQq}
}
```

[r2dreamer]: https://openreview.net/forum?id=Je2QqXrcQq&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DICLR.cc%2F2026%2FConference%2FAuthors%23your-submissions)
[dreamerv3-torch]: https://github.com/NM512/dreamerv3-torch
