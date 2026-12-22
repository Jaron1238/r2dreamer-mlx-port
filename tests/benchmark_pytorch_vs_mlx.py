"""Block 6: End-to-End Benchmark PyTorch (CPU/MPS) vs. MLX (Metal) on size12M config.

Runs each backend in an isolated subprocess for accurate per-backend peak RSS.
Workloads:
  - 500 dummy-env steps (10 episodes x 50 steps, 64x64x3 uint8) via SSDReplayBuffer
  - 500 agent.act() inference steps
  - 20 full R2-Dreamer training updates (batch_size=4, batch_length=16, imag_horizon=5)
"""

import argparse
import copy
import importlib.util
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PORT_DIR = Path(__file__).resolve().parent.parent
REF_DIR = Path(__file__).resolve().parent.parent.parent / "r2dreamer-main"
if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))

from buffer import SSDReplayBuffer
import configs as mx_configs

SEED = 0
ENV_STEPS = 500
EP_LEN = 50
UPDATES = 20
BATCH_SIZE = 4
BATCH_LENGTH = 16
IMAG_HORIZON = 5
ACT_DIM = 3


def _load_file_as(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_pt_dreamer():
    saved = {k: sys.modules.get(k) for k in ("tools", "distributions", "networks", "rssm", "optim")}
    try:
        pt_tools = _load_file_as("pt_tools_bm", REF_DIR / "tools.py")
        sys.modules["tools"] = pt_tools
        pt_dists = _load_file_as("pt_distributions_bm", REF_DIR / "distributions.py")
        sys.modules["distributions"] = pt_dists
        pt_net = _load_file_as("pt_networks_bm", REF_DIR / "networks.py")
        sys.modules["networks"] = pt_net
        pt_rssm = _load_file_as("pt_rssm_bm", REF_DIR / "rssm.py")
        sys.modules["rssm"] = pt_rssm
        pt_optim_pkg = importlib.util.module_from_spec(importlib.util.spec_from_loader("pt_optim_bm", loader=None))
        pt_laprop = _load_file_as("pt_optim_bm.laprop", REF_DIR / "optim" / "laprop.py")
        pt_agc = _load_file_as("pt_optim_bm.agc", REF_DIR / "optim" / "agc.py")
        pt_optim_pkg.LaProp = pt_laprop.LaProp
        pt_optim_pkg.clip_grad_agc_ = pt_agc.clip_grad_agc_
        sys.modules["optim"] = pt_optim_pkg
        pt_dreamer = _load_file_as("pt_dreamer_bm", REF_DIR / "dreamer.py")
    finally:
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
            else:
                sys.modules.pop(k, None)
    return pt_dreamer, pt_agc.clip_grad_agc_


def _populate_buffer(buf_dir: Path):
    rng = np.random.default_rng(SEED)
    buf = SSDReplayBuffer(
        directory=buf_dir,
        batch_size=BATCH_SIZE,
        batch_length=BATCH_LENGTH,
        max_cached_episodes=2,
        frame_stack=1,
        seed=SEED,
        as_mlx=False,
    )
    for step in range(ENV_STEPS):
        t = step % EP_LEN
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        act = rng.normal(size=(ACT_DIM,)).astype(np.float32)
        rew = np.array([np.sin(step * 0.1)], dtype=np.float32)
        is_first = np.array([t == 0], dtype=bool)
        is_last = np.array([t == EP_LEN - 1], dtype=bool)
        is_term = np.array([t == EP_LEN - 1 and ((step // EP_LEN) % 2 == 1)], dtype=bool)
        buf.add_step({
            "image": img,
            "action": act,
            "reward": rew,
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": is_term,
            "stoch": np.zeros((32, 16), dtype=np.float32),
            "deter": np.zeros((2048,), dtype=np.float32),
        })
    return buf


def _make_cfg(device: str):
    cfg = mx_configs.make_config("size12M", imag_horizon=IMAG_HORIZON)
    cfg.device = device
    cfg.rssm.device = device
    cfg.encoder.mlp.device = device
    cfg.reward.device = device
    cfg.cont.device = device
    cfg.actor.device = device
    cfg.critic.device = device
    return cfg


def _run_worker(backend: str, buf_dir: str):
    obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3))})
    act_space = SimpleNamespace(shape=(ACT_DIM,))
    buf = SSDReplayBuffer(
        directory=buf_dir, batch_size=BATCH_SIZE, batch_length=BATCH_LENGTH,
        max_cached_episodes=2, frame_stack=1, seed=SEED, as_mlx=(backend == "mlx")
    )
    # Register existing episode dirs saved by parent
    for ep_dir in sorted(Path(buf_dir).glob("ep_*")):
        keys = tuple(f.stem for f in sorted(ep_dir.glob("*.npy")))
        length = int(np.load(ep_dir / "action.npy", mmap_mode="r").shape[0])
        buf._episodes.append({"id": int(ep_dir.name.split("_")[1]), "path": ep_dir, "length": length, "keys": keys})
        buf._total_steps += length

    # Pre-sample identical batches deterministically
    batches = [buf.sample() for _ in range(UPDATES)]
    rng = np.random.default_rng(123)
    act_obs_img = rng.integers(0, 256, size=(1, 64, 64, 3), dtype=np.uint8)
    act_is_first = np.array([[False]], dtype=bool)

    losses = []
    if backend in ("pt_cpu", "pt_mps"):
        import torch
        from tensordict import TensorDict

        device = "cpu" if backend == "pt_cpu" else "mps"
        pt_dreamer, pt_agc = _load_pt_dreamer()
        torch.manual_seed(SEED)
        cfg = _make_cfg(device)
        agent = pt_dreamer.Dreamer(cfg, obs_space, act_space).to(device)
        agent._agc = lambda params: pt_agc(params, float(cfg.agc), float(cfg.pmin), foreach=False)
        n_params = sum(p.numel() for p in agent._named_params.values())

        def _sync():
            if device == "mps":
                torch.mps.synchronize()

        # 500 act() steps (float32, no bfloat16 autocast)
        state = agent.get_initial_state(1)
        obs_t = TensorDict({"image": torch.tensor(act_obs_img, device=device), "is_first": torch.tensor(act_is_first, device=device)}, batch_size=(1,))
        _, state = agent._act(obs_t, state, eval=False)
        _sync()
        t_act0 = time.perf_counter()
        for _ in range(ENV_STEPS):
            _, state = agent._act(obs_t, state, eval=False)
        _sync()
        act_sps = ENV_STEPS / (time.perf_counter() - t_act0)

        # 20 training updates (float32, no bfloat16 autocast)
        t_upd0 = None
        for i, (data, _, (is_np, id_np)) in enumerate(batches):
            td = TensorDict({k: torch.tensor(v, device=device) for k, v in data.items()}, batch_size=(BATCH_SIZE, BATCH_LENGTH))
            p_td = agent.preprocess(td)
            agent._update_slow_target()
            _, mets = agent._cal_grad(p_td, (torch.tensor(is_np, device=device), torch.tensor(id_np, device=device)))
            agent._agc(agent._named_params.values())
            agent._optimizer.step()
            agent._scheduler.step()
            agent._optimizer.zero_grad(set_to_none=True)
            _sync()
            losses.append(float(mets["opt/loss"].detach().cpu().item()))
            if i == 0:
                t_upd0 = time.perf_counter()
        upd_sps = (UPDATES - 1) / (time.perf_counter() - t_upd0)
        metal_peak_mb = None

    else:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        import dreamer as mx_dreamer

        mx.random.seed(SEED)
        cfg = _make_cfg("cpu")
        agent = mx_dreamer.Dreamer(cfg, obs_space, act_space)
        n_params = sum(p.size for _, p in tree_flatten(agent.trainable_parameters()))
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        state = agent.get_initial_state(1)
        obs_m = {"image": mx.array(act_obs_img), "is_first": mx.array(act_is_first)}
        act_keys = mx.random.split(mx.random.key(0), ENV_STEPS + 1)
        a_out, state = agent.act(obs_m, state, eval=False, key=act_keys[0])
        mx.eval(a_out, state)
        t_act0 = time.perf_counter()
        for i in range(ENV_STEPS):
            a_out, state = agent.act(obs_m, state, eval=False, key=act_keys[i + 1])
            mx.eval(a_out, state)
        act_sps = ENV_STEPS / (time.perf_counter() - t_act0)

        upd_keys = mx.random.split(mx.random.key(42), UPDATES)
        t_upd0 = None
        for i, (data, _, initial) in enumerate(batches):
            _, mets = agent.update_batch(data, initial, key=upd_keys[i])
            losses.append(float(mets["opt/loss"].item()))
            if i == 0:
                t_upd0 = time.perf_counter()
        upd_sps = (UPDATES - 1) / (time.perf_counter() - t_upd0)
        metal_peak_mb = (mx.get_peak_memory() / (1024 * 1024)) if hasattr(mx, "get_peak_memory") else None

    # macOS ru_maxrss is in bytes
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print("JSON_RESULT:" + json.dumps({
        "backend": backend,
        "params": n_params,
        "act_sps": act_sps,
        "upd_sps": upd_sps,
        "rss_mb": rss_mb,
        "metal_peak_mb": metal_peak_mb,
        "loss_1": losses[0],
        "loss_10": losses[9],
        "loss_20": losses[-1],
    }))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--buf-dir", type=str, default=None)
    args = parser.parse_args()
    if args.worker is not None:
        _run_worker(args.worker, args.buf_dir)
        return

    import torch
    backends = ["pt_cpu"]
    if torch.backends.mps.is_available():
        backends.append("pt_mps")
    backends.append("mlx")

    print("=" * 84)
    print(f"Block 6 Benchmark: size12M | {ENV_STEPS} env/act steps + {UPDATES} updates (B={BATCH_SIZE}, T={BATCH_LENGTH}, H={IMAG_HORIZON})")
    print("=" * 84)

    with tempfile.TemporaryDirectory() as tmp:
        buf = _populate_buffer(Path(tmp))
        print(f"SSDReplayBuffer populated: {buf.num_episodes} episodes, {buf.count()} steps\n")

        results = []
        for b in backends:
            print(f"Running {b} subprocess...")
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", b, "--buf-dir", tmp],
                capture_output=True, text=True, check=False,
            )
            json_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON_RESULT:")]
            if proc.returncode != 0 or not json_lines:
                print(f"  [{b}] FAILED (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
                continue
            results.append(json.loads(json_lines[-1].split("JSON_RESULT:", 1)[1]))

    print("\n" + "-" * 96)
    print(f"{'Backend':<10} | {'Params':>9} | {'act/s':>8} | {'upd/s':>7} | {'PeakRSS':>9} | {'MetalPk':>9} | {'L@1':>7} | {'L@10':>7} | {'L@20':>7}")
    print("-" * 96)
    for r in results:
        mpk = f"{r['metal_peak_mb']:.1f} MB" if r["metal_peak_mb"] is not None else "   n/a "
        print(
            f"{r['backend']:<10} | {r['params']:>9,} | {r['act_sps']:>8.1f} | {r['upd_sps']:>7.2f} | "
            f"{r['rss_mb']:>6.1f} MB | {mpk:>9} | {r['loss_1']:>7.2f} | {r['loss_10']:>7.2f} | {r['loss_20']:>7.2f}"
        )
    print("-" * 96)


if __name__ == "__main__":
    main()
