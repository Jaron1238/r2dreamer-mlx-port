"""Block 4 parity test: 2 full R2-Dreamer training updates (PyTorch float32 vs MLX float32)."""

import copy
import importlib.util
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
TOL = 1e-4


def _load_file_as(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))

import configs as mx_configs
import dreamer as mx_dreamer

_saved = {k: sys.modules.get(k) for k in ("tools", "distributions", "networks", "rssm", "optim")}
try:
    pt_tools = _load_file_as("pt_tools_b4", REF_DIR / "tools.py")
    sys.modules["tools"] = pt_tools
    pt_dists = _load_file_as("pt_distributions_b4", REF_DIR / "distributions.py")
    sys.modules["distributions"] = pt_dists
    pt_net = _load_file_as("pt_networks_b4", REF_DIR / "networks.py")
    sys.modules["networks"] = pt_net
    pt_rssm = _load_file_as("pt_rssm_b4", REF_DIR / "rssm.py")
    sys.modules["rssm"] = pt_rssm
    pt_optim_pkg = importlib.util.module_from_spec(importlib.util.spec_from_loader("pt_optim_b4", loader=None))
    pt_laprop = _load_file_as("pt_optim_b4.laprop", REF_DIR / "optim" / "laprop.py")
    pt_agc = _load_file_as("pt_optim_b4.agc", REF_DIR / "optim" / "agc.py")
    pt_optim_pkg.LaProp = pt_laprop.LaProp
    pt_optim_pkg.clip_grad_agc_ = pt_agc.clip_grad_agc_
    sys.modules["optim"] = pt_optim_pkg
    pt_dreamer = _load_file_as("pt_dreamer_b4", REF_DIR / "dreamer.py")
finally:
    for k, v in _saved.items():
        if v is not None:
            sys.modules[k] = v
        else:
            sys.modules.pop(k, None)


class _DetDist:
    def __init__(self, base):
        self._base = base

    def rsample(self, *args, **kwargs):
        return self._base.mode if not callable(self._base.mode) else self._base.mode()

    def __getattr__(self, name):
        return getattr(self._base, name)


def _det_wrapper(fn):
    return lambda *args, **kwargs: _DetDist(fn(*args, **kwargs))


def _copy_linear(pm, mm):
    mm.weight = mx.array(pm.weight.detach().cpu().numpy())
    if getattr(pm, "bias", None) is not None:
        mm.bias = mx.array(pm.bias.detach().cpu().numpy())


def _copy_conv2d(pm, mm):
    mm.weight = mx.array(pm.weight.detach().cpu().numpy().transpose(0, 2, 3, 1))
    if getattr(pm, "bias", None) is not None:
        mm.bias = mx.array(pm.bias.detach().cpu().numpy())


def _copy_rmsnorm(pm, mm):
    mm.weight = mx.array(pm.weight.detach().cpu().numpy())


def _copy_seq(pt_seq, mx_seq):
    for pm, mm in zip(pt_seq, mx_seq.layers):
        if isinstance(pm, torch.nn.Conv2d):
            _copy_conv2d(pm, mm)
        elif isinstance(pm, torch.nn.Linear):
            _copy_linear(pm, mm)
        elif isinstance(pm, torch.nn.RMSNorm):
            _copy_rmsnorm(pm, mm)
        elif isinstance(pm, pt_net.BlockLinear):
            mm.weight = mx.array(pm.weight.detach().cpu().numpy())
            mm.bias = mx.array(pm.bias.detach().cpu().numpy())


def _copy_mlp_head(pt_h, mx_h):
    _copy_seq(pt_h.mlp.layers, mx_h.mlp.layers)
    _copy_linear(pt_h.last, mx_h.last)


def _copy_agent_weights(pt_a, mx_a):
    _copy_seq(pt_a.encoder.encoders[0].layers, mx_a.encoder.encoders[0].layers)
    for name in ("dyn_in0", "dyn_in1", "dyn_in2", "dyn_hid"):
        _copy_seq(getattr(pt_a.rssm._deter_net, f"_{name}"), getattr(mx_a.rssm.deter_net, name))
    mx_a.rssm.deter_net.dyn_gru.weight = mx.array(pt_a.rssm._deter_net._dyn_gru.weight.detach().cpu().numpy())
    mx_a.rssm.deter_net.dyn_gru.bias = mx.array(pt_a.rssm._deter_net._dyn_gru.bias.detach().cpu().numpy())
    _copy_seq(pt_a.rssm._obs_net, mx_a.rssm.obs_net)
    _copy_seq(pt_a.rssm._img_net, mx_a.rssm.img_net)
    _copy_mlp_head(pt_a.reward, mx_a.reward)
    _copy_mlp_head(pt_a.cont, mx_a.cont)
    _copy_mlp_head(pt_a.actor, mx_a.actor)
    _copy_mlp_head(pt_a.value, mx_a.value)
    _copy_mlp_head(pt_a._slow_value, mx_a._slow_value)
    _copy_linear(pt_a.prj.w, mx_a.prj.w)
    mx_a._slow_value.freeze()


def _max_param_diff(pt_a, mx_a) -> tuple[str, float]:
    pairs = []
    for i, pm in enumerate(pt_a.encoder.encoders[0].layers):
        mm = mx_a.encoder.encoders[0].layers.layers[i]
        if isinstance(pm, torch.nn.Conv2d):
            pairs.append((f"enc.L{i}.w", pm.weight, mx.transpose(mm.weight, (0, 3, 1, 2))))
            pairs.append((f"enc.L{i}.b", pm.bias, mm.bias))
        elif isinstance(pm, torch.nn.RMSNorm):
            pairs.append((f"enc.L{i}.w", pm.weight, mm.weight))
    for name in ("dyn_in0", "dyn_in1", "dyn_in2", "dyn_hid"):
        for i, pm in enumerate(getattr(pt_a.rssm._deter_net, f"_{name}")):
            mm = getattr(mx_a.rssm.deter_net, name).layers[i]
            if hasattr(pm, "weight"):
                pairs.append((f"rssm.{name}.L{i}.w", pm.weight, mm.weight))
            if getattr(pm, "bias", None) is not None:
                pairs.append((f"rssm.{name}.L{i}.b", pm.bias, mm.bias))
    pairs.append(("rssm.dyn_gru.w", pt_a.rssm._deter_net._dyn_gru.weight, mx_a.rssm.deter_net.dyn_gru.weight))
    pairs.append(("rssm.dyn_gru.b", pt_a.rssm._deter_net._dyn_gru.bias, mx_a.rssm.deter_net.dyn_gru.bias))
    for name in ("obs_net", "img_net"):
        for i, pm in enumerate(getattr(pt_a.rssm, f"_{name}")):
            mm = getattr(mx_a.rssm, name).layers[i]
            if hasattr(pm, "weight"):
                pairs.append((f"rssm.{name}.L{i}.w", pm.weight, mm.weight))
            if getattr(pm, "bias", None) is not None:
                pairs.append((f"rssm.{name}.L{i}.b", pm.bias, mm.bias))
    for hname in ("reward", "cont", "actor", "value", "_slow_value"):
        ph, mh = getattr(pt_a, hname), getattr(mx_a, hname)
        for i, pm in enumerate(ph.mlp.layers):
            mm = mh.mlp.layers.layers[i]
            if hasattr(pm, "weight"):
                pairs.append((f"{hname}.mlp.L{i}.w", pm.weight, mm.weight))
            if getattr(pm, "bias", None) is not None:
                pairs.append((f"{hname}.mlp.L{i}.b", pm.bias, mm.bias))
        pairs.append((f"{hname}.last.w", ph.last.weight, mh.last.weight))
        pairs.append((f"{hname}.last.b", ph.last.bias, mh.last.bias))
    pairs.append(("prj.w", pt_a.prj.w.weight, mx_a.prj.w.weight))

    worst_k, worst_d = "", 0.0
    for k, pv, mv in pairs:
        mx.eval(mv)
        d = float(np.max(np.abs(pv.detach().cpu().numpy() - np.array(mv))))
        if d > worst_d:
            worst_k, worst_d = k, d
    return worst_k, worst_d


def _check(name: str, d: float, tol: float = TOL) -> float:
    print(f"  {name:<44} max_abs_diff = {d:.3e}")
    assert d < tol, f"{name} failed: max_abs_diff={d:.3e} >= {tol:.3e}"
    return d


def test_two_training_steps():
    rng = np.random.default_rng(42)
    B, T, A = 2, 4, 3
    obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3))})
    act_space = SimpleNamespace(shape=(A,))

    cfg_pt = mx_configs.make_config("size12M", deter=64, hidden=32, stoch=4, discrete=4, depth=4, units=32, mults=(1, 2, 2, 2), blocks=4, imag_horizon=3)
    cfg_mx = copy.deepcopy(cfg_pt)

    torch.manual_seed(0)
    pt_a = pt_dreamer.Dreamer(cfg_pt, obs_space, act_space)
    mx_a = mx_dreamer.Dreamer(cfg_mx, obs_space, act_space)
    _copy_agent_weights(pt_a, mx_a)
    pt_a.clone_and_freeze()

    tkeys = [k for k, _ in tree_flatten(mx_a.trainable_parameters())]
    assert not any(k.startswith("_slow_value") for k in tkeys), "_slow_value must be excluded!"
    assert any(k.startswith("rssm.deter_net.") for k in tkeys), "rssm.deter_net must be trainable!"
    pt_n = sum(p.numel() for p in pt_a._named_params.values())
    mx_n = sum(p.size for _, p in tree_flatten(mx_a.trainable_parameters()))
    assert pt_n == mx_n, f"Trainable param count mismatch: PyTorch={pt_n} vs MLX={mx_n}"
    print(f"  Trainable param count exact match: {mx_n:,}")

    pt_a.rssm.get_dist = _det_wrapper(pt_a.rssm.get_dist)
    pt_a._frozen_rssm.get_dist = _det_wrapper(pt_a._frozen_rssm.get_dist)
    pt_a._frozen_actor.forward = _det_wrapper(pt_a._frozen_actor.forward)
    det_fn = lambda d: d.mode

    worst = 0.0
    for step in range(2):
        img_np = rng.integers(0, 256, size=(B, T, 64, 64, 3), dtype=np.uint8)
        act_np = rng.normal(size=(B, T, A)).astype(np.float32)
        rew_np = rng.normal(size=(B, T, 1)).astype(np.float32)
        is_first_np = np.zeros((B, T, 1), dtype=bool)
        is_first_np[:, 0, 0] = True
        is_last_np = np.zeros((B, T, 1), dtype=bool)
        is_last_np[0, -1, 0] = True
        is_term_np = np.zeros((B, T, 1), dtype=bool)
        is_term_np[1, 2, 0] = True
        init_s_np = np.zeros((B, 4, 4), dtype=np.float32)
        init_d_np = np.zeros((B, 64), dtype=np.float32)

        pt_td = TensorDict(
            {
                "image": torch.tensor(img_np),
                "action": torch.tensor(act_np),
                "reward": torch.tensor(rew_np),
                "is_first": torch.tensor(is_first_np),
                "is_last": torch.tensor(is_last_np),
                "is_terminal": torch.tensor(is_term_np),
            },
            batch_size=(B, T),
        )
        p_pt = pt_a.preprocess(pt_td)
        pt_a._update_slow_target()
        _, mets_pt = pt_a._cal_grad(p_pt, (torch.tensor(init_s_np), torch.tensor(init_d_np)))
        pt_a._agc(pt_a._named_params.values())
        pt_lr_used = pt_a._optimizer.param_groups[0]["lr"]
        pt_a._optimizer.step()
        pt_a._scheduler.step()
        pt_a._optimizer.zero_grad(set_to_none=True)

        mx_data = {
            "image": mx.array(img_np),
            "action": mx.array(act_np),
            "reward": mx.array(rew_np),
            "is_first": mx.array(is_first_np),
            "is_last": mx.array(is_last_np),
            "is_terminal": mx.array(is_term_np),
        }
        _, mets_mx = mx_a.update_batch(
            mx_data, (mx.array(init_s_np), mx.array(init_d_np)), sample_fn=det_fn
        )

        print(f"\n--- Step {step + 1} ---")
        for k in ("loss/dyn", "loss/rep", "loss/barlow", "loss/rew", "loss/con", "loss/policy", "loss/value", "loss/repval", "opt/loss"):
            v_pt = float(mets_pt[k].detach().cpu().item())
            v_mx = float(mets_mx[k].item())
            worst = max(worst, _check(f"step{step+1} {k}", abs(v_pt - v_mx)))

        for k in ("ret_005", "ret_095", "adv", "con", "rew", "val", "tar", "slowval", "weight", "action_entropy"):
            v_pt = float(mets_pt[k].detach().cpu().item())
            v_mx = float(mets_mx[k].item())
            worst = max(worst, _check(f"step{step+1} metric/{k}", abs(v_pt - v_mx)))

        pk, pd = _max_param_diff(pt_a, mx_a)
        worst = max(worst, _check(f"step{step+1} params ({pk})", pd))
        assert abs(pt_lr_used - mets_mx["opt/lr"]) < 1e-12

    print("\n--- size12M full preset stochastic smoke test ---")
    neo_cfg = mx_configs.make_config("size12M")
    neo_agent = mx_dreamer.Dreamer(neo_cfg, obs_space, act_space)
    n_params = sum(p.size for _, p in tree_flatten(neo_agent.trainable_parameters()))
    img_np = rng.integers(0, 256, size=(2, 4, 64, 64, 3), dtype=np.uint8)
    s_data = {
        "image": mx.array(img_np),
        "action": mx.array(rng.normal(size=(2, 4, A)).astype(np.float32)),
        "reward": mx.array(rng.normal(size=(2, 4, 1)).astype(np.float32)),
        "is_first": mx.array(np.zeros((2, 4, 1), dtype=bool)),
        "is_last": mx.array(np.zeros((2, 4, 1), dtype=bool)),
        "is_terminal": mx.array(np.zeros((2, 4, 1), dtype=bool)),
    }
    init_state = neo_agent.get_initial_state(2)
    t_s = time.perf_counter()
    _, s_mets = neo_agent.update_batch(
        s_data, (init_state["stoch"], init_state["deter"]), key=mx.random.key(0)
    )
    dt_s = time.perf_counter() - t_s
    loss_val = float(s_mets["opt/loss"].item())
    assert np.isfinite(loss_val), f"Non-finite size12M loss: {loss_val}"
    print(f"  size12M trainable params = {n_params:,} | 1 stochastic update = {dt_s:.3f}s | loss = {loss_val:.4f}")
    return worst


def main():
    t0 = time.perf_counter()
    print("=" * 72)
    print("Block 4 Parity Tests: 2 Full R2-Dreamer Updates (PyTorch vs MLX, fp32)")
    print("=" * 72)
    worst = test_two_training_steps()
    dt = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ALL BLOCK 4 TESTS PASSED | max_abs_diff = {worst:.3e} | time = {dt:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
