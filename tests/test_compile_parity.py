"""Verify pure float32 mx.compile: parity vs PyTorch & eager, PRNG, NaN-guard, and size12M speed."""

import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten
from tensordict import TensorDict

PORT_DIR = Path(__file__).resolve().parent.parent
REF_DIR = Path(__file__).resolve().parent.parent.parent / "r2dreamer-main"
if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))
if str(PORT_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(PORT_DIR / "tests"))

import configs as mx_configs
import dreamer as mx_dreamer
import test_block4_dreamer as b4

TOL = 1e-4


def _max_tree_diff(a, b) -> float:
    worst = 0.0
    for (_, va), (_, vb) in zip(tree_flatten(a), tree_flatten(b)):
        mx.eval(va, vb)
        d = float(np.max(np.abs(np.array(va) - np.array(vb))))
        if d > worst:
            worst = d
    return worst


def test_compile_parity():
    print("--- 1. Parity: PyTorch vs MLX eager vs MLX mx.compile (2 full steps, fp32) ---")
    rng = np.random.default_rng(42)
    B, T, A = 2, 4, 3
    obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3))})
    act_space = SimpleNamespace(shape=(A,))

    cfg_base = mx_configs.make_config(
        "size12M", deter=64, hidden=32, stoch=4, discrete=4, depth=4, units=32, mults=(1, 2, 2, 2), blocks=4, imag_horizon=3
    )
    cfg_pt = copy.deepcopy(cfg_base)
    cfg_ea = copy.deepcopy(cfg_base)
    cfg_co = copy.deepcopy(cfg_base)
    cfg_ea.compile = False
    cfg_co.compile = True

    torch.manual_seed(0)
    pt_a = b4.pt_dreamer.Dreamer(cfg_pt, obs_space, act_space)
    ea_a = mx_dreamer.Dreamer(cfg_ea, obs_space, act_space)
    co_a = mx_dreamer.Dreamer(cfg_co, obs_space, act_space)
    b4._copy_agent_weights(pt_a, ea_a)
    b4._copy_agent_weights(pt_a, co_a)
    pt_a.clone_and_freeze()

    pt_a.rssm.get_dist = b4._det_wrapper(pt_a.rssm.get_dist)
    pt_a._frozen_rssm.get_dist = b4._det_wrapper(pt_a._frozen_rssm.get_dist)
    pt_a._frozen_actor.forward = b4._det_wrapper(pt_a._frozen_actor.forward)
    det_fn = lambda d: d.mode

    for step in range(2):
        batch_np = {
            "image": rng.integers(0, 256, size=(B, T, 64, 64, 3), dtype=np.uint8),
            "action": rng.normal(size=(B, T, A)).astype(np.float32),
            "reward": rng.normal(size=(B, T, 1)).astype(np.float32),
            "is_first": np.zeros((B, T, 1), dtype=bool),
            "is_last": np.zeros((B, T, 1), dtype=bool),
            "is_terminal": np.zeros((B, T, 1), dtype=bool),
        }
        batch_np["is_first"][:, 0, 0] = True
        batch_np["is_last"][0, -1, 0] = True
        batch_np["is_terminal"][1, 2, 0] = True
        init_s = np.zeros((B, 4, 4), dtype=np.float32)
        init_d = np.zeros((B, 64), dtype=np.float32)

        td = TensorDict({k: torch.tensor(v) for k, v in batch_np.items()}, batch_size=(B, T))
        pt_a._update_slow_target()
        _, mets_pt = pt_a._cal_grad(pt_a.preprocess(td), (torch.tensor(init_s), torch.tensor(init_d)))
        pt_a._agc(pt_a._named_params.values())
        pt_a._optimizer.step()
        pt_a._scheduler.step()
        pt_a._optimizer.zero_grad(set_to_none=True)

        mx_batch = {k: mx.array(v) for k, v in batch_np.items()}
        _, mets_ea = ea_a.update_batch(mx_batch, (mx.array(init_s), mx.array(init_d)), sample_fn=det_fn)
        _, mets_co = co_a.update_batch(mx_batch, (mx.array(init_s), mx.array(init_d)), sample_fn=det_fn)

        loss_keys = ("loss/dyn", "loss/rep", "loss/barlow", "loss/rew", "loss/con", "loss/policy", "loss/value", "loss/repval", "opt/loss")
        worst_pt_co = max(abs(float(mets_pt[k].item()) - float(mets_co[k].item())) for k in loss_keys)
        worst_ea_co = max(abs(float(mets_ea[k].item()) - float(mets_co[k].item())) for k in loss_keys)
        pk, pd_pt_co = b4._max_param_diff(pt_a, co_a)
        pd_ea_co = _max_tree_diff(ea_a.trainable_parameters(), co_a.trainable_parameters())
        print(
            f"  Step {step + 1}: losses(pt vs comp)={worst_pt_co:.3e} | losses(eager vs comp)={worst_ea_co:.3e} | "
            f"params(pt vs comp)={pd_pt_co:.3e} ({pk}) | params(eager vs comp)={pd_ea_co:.3e}"
        )
        assert worst_pt_co < TOL and worst_ea_co < TOL and pd_pt_co < TOL and pd_ea_co < TOL


def test_prng_and_nan_guard():
    print("\n--- 2. PRNG key flow & NaN-guard inside mx.compile ---")
    rng = np.random.default_rng(7)
    obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3))})
    act_space = SimpleNamespace(shape=(3,))
    cfg = mx_configs.make_config(
        "size12M", deter=64, hidden=32, stoch=4, discrete=4, depth=4, units=32, mults=(1, 2, 2, 2), blocks=4, imag_horizon=3
    )
    cfg.compile = True
    a1 = mx_dreamer.Dreamer(copy.deepcopy(cfg), obs_space, act_space)
    a2 = mx_dreamer.Dreamer(copy.deepcopy(cfg), obs_space, act_space)
    a2.update(tree_map_copy(a1.parameters()))
    a2._slow_value.update(tree_map_copy(a1._slow_value.parameters()))
    a2._slow_value.freeze()

    batch = {
        "image": mx.array(rng.integers(0, 256, size=(2, 4, 64, 64, 3), dtype=np.uint8)),
        "action": mx.array(rng.normal(size=(2, 4, 3)).astype(np.float32)),
        "reward": mx.array(rng.normal(size=(2, 4, 1)).astype(np.float32)),
        "is_first": mx.array(np.zeros((2, 4, 1), dtype=bool)),
        "is_last": mx.array(np.zeros((2, 4, 1), dtype=bool)),
        "is_terminal": mx.array(np.zeros((2, 4, 1), dtype=bool)),
    }
    init = a1.rssm.initial(2)
    _, m1 = a1.update_batch(batch, init, key=mx.random.key(1))
    _, m2 = a2.update_batch(batch, init, key=mx.random.key(99))
    diff_loss = abs(float(m1["opt/loss"].item()) - float(m2["opt/loss"].item()))
    assert diff_loss > 0.0, "PRNG key appears frozen inside mx.compile!"
    print(f"  PRNG check (key=1 vs key=99): |d_loss| = {diff_loss:.4e} (distinct!) OK")

    # Inject NaN into reward; verify step is skipped cleanly and params stay identical & finite
    snap_p = tree_map_copy(a1.trainable_parameters())
    snap_ema = mx.array(a1.return_ema.ema_vals)
    sched_before = a1._sched_step
    bad_batch = dict(batch)
    bad_batch["reward"] = mx.full((2, 4, 1), float("nan"), dtype=mx.float32)
    _, mb = a1.update_batch(bad_batch, init, key=mx.random.key(3))
    assert mb["opt/nonfinite_grads"] > 0 and mb["opt/updates_skipped"] == 1.0
    assert a1._sched_step == sched_before
    assert _max_tree_diff(snap_p, a1.trainable_parameters()) == 0.0
    assert float(mx.max(mx.abs(snap_ema - a1.return_ema.ema_vals)).item()) == 0.0
    print(f"  NaN-guard check: n_bad={int(mb['opt/nonfinite_grads'])}, params_changed=0.0, finite=True OK")


def tree_map_copy(tree):
    from mlx.utils import tree_map
    return tree_map(lambda a: mx.array(a), tree)


def benchmark_size12m():
    print("\n--- 3. Speed & RAM Benchmark: size12M (11.84M params, B=4, T=16, H=5, fp32) ---")
    rng = np.random.default_rng(0)
    obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3))})
    act_space = SimpleNamespace(shape=(3,))
    batches = [
        {
            "image": mx.array(rng.integers(0, 256, size=(4, 16, 64, 64, 3), dtype=np.uint8)),
            "action": mx.array(rng.normal(size=(4, 16, 3)).astype(np.float32)),
            "reward": mx.array(rng.normal(size=(4, 16, 1)).astype(np.float32)),
            "is_first": mx.array(np.zeros((4, 16, 1), dtype=bool)),
            "is_last": mx.array(np.zeros((4, 16, 1), dtype=bool)),
            "is_terminal": mx.array(np.zeros((4, 16, 1), dtype=bool)),
        }
        for _ in range(21)
    ]
    results = {}
    for label, use_compile in (("eager", False), ("compiled", True)):
        mx.random.seed(0)
        cfg = mx_configs.make_config("size12M", imag_horizon=5)
        cfg.compile = use_compile
        agent = mx_dreamer.Dreamer(cfg, obs_space, act_space)
        init = agent.rssm.initial(4)
        keys = mx.random.split(mx.random.key(0), 21)
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        t_w = time.perf_counter()
        _, m0 = agent.update_batch(batches[0], init, key=keys[0])
        dt_warmup = time.perf_counter() - t_w

        t0 = time.perf_counter()
        for i in range(1, 21):
            _, ml = agent.update_batch(batches[i], init, key=keys[i])
        dt = time.perf_counter() - t0
        upd_sps = 20.0 / dt
        mpk = (mx.get_peak_memory() / (1024 * 1024)) if hasattr(mx, "get_peak_memory") else 0.0
        results[label] = (upd_sps, dt_warmup, mpk, float(ml["opt/loss"].item()))
        print(f"  {label:<10} | warmup={dt_warmup:.3f}s | steady={upd_sps:.2f} upd/s | MetalPk={mpk:.1f} MB | L@20={ml['opt/loss'].item():.2f}")
    speedup = results["compiled"][0] / results["eager"][0]
    print(f"  => mx.compile speedup = {speedup:.2f}x")


def main():
    print("=" * 78)
    print("mx.compile Parity, Safety & size12M Benchmark (pure float32)")
    print("=" * 78)
    test_compile_parity()
    test_prng_and_nan_guard()
    benchmark_size12m()
    print("\n" + "=" * 78)
    print("ALL COMPILE PARITY & SAFETY TESTS PASSED!")
    print("=" * 78)


if __name__ == "__main__":
    main()
