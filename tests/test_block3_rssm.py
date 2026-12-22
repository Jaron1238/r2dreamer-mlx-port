"""Block 3 numerical parity tests: RSSM + Barlow-Twins loss (PyTorch vs MLX, float32)."""

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as mxnn
import numpy as np
import torch
from mlx.utils import tree_flatten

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

import networks as mx_net
import rssm as mx_rssm

_saved = {k: sys.modules.get(k) for k in ("tools", "distributions", "networks")}
try:
    pt_tools = _load_file_as("pt_tools_b3", REF_DIR / "tools.py")
    sys.modules["tools"] = pt_tools
    pt_dists = _load_file_as("pt_distributions_b3", REF_DIR / "distributions.py")
    sys.modules["distributions"] = pt_dists
    pt_net = _load_file_as("pt_networks_b3", REF_DIR / "networks.py")
    sys.modules["networks"] = pt_net
    pt_rssm = _load_file_as("pt_rssm_b3", REF_DIR / "rssm.py")
finally:
    for k, v in _saved.items():
        if v is not None:
            sys.modules[k] = v
        else:
            sys.modules.pop(k, None)


class _DetIndep:
    """Test-only deterministic wrapper returning .mode (identical ST Jacobian to .rsample)."""

    def __init__(self, base):
        self._base = base

    def rsample(self, *args, **kwargs):
        return self._base.mode

    def entropy(self):
        return self._base.entropy()


class _DetPtRSSM(pt_rssm.RSSM):
    def get_dist(self, logit):
        return _DetIndep(super().get_dist(logit))


def _diff(a_pt: torch.Tensor, a_mx: mx.array) -> float:
    mx.eval(a_mx)
    return float(np.max(np.abs(a_pt.detach().cpu().numpy() - np.array(a_mx))))


def _check(name: str, d: float, tol: float = TOL) -> float:
    print(f"  {name:<44} max_abs_diff = {d:.3e}")
    assert d < tol, f"{name} failed: max_abs_diff={d:.3e} >= {tol:.3e}"
    return d


def _copy_linear(pt_m, mx_m):
    mx_m.weight = mx.array(pt_m.weight.detach().cpu().numpy())
    if getattr(pt_m, "bias", None) is not None:
        mx_m.bias = mx.array(pt_m.bias.detach().cpu().numpy())


def _copy_block_linear(pt_m, mx_m):
    mx_m.weight = mx.array(pt_m.weight.detach().cpu().numpy())
    mx_m.bias = mx.array(pt_m.bias.detach().cpu().numpy())


def _copy_rmsnorm(pt_m, mx_m):
    mx_m.weight = mx.array(pt_m.weight.detach().cpu().numpy())


def _copy_seq(pt_seq, mx_seq):
    for pm, mm in zip(pt_seq, mx_seq.layers):
        if isinstance(pm, torch.nn.Linear):
            _copy_linear(pm, mm)
        elif isinstance(pm, torch.nn.RMSNorm):
            _copy_rmsnorm(pm, mm)
        elif isinstance(pm, pt_net.BlockLinear):
            _copy_block_linear(pm, mm)


def _copy_rssm(pt_m, mx_m):
    _copy_seq(pt_m._deter_net._dyn_in0, mx_m.deter_net.dyn_in0)
    _copy_seq(pt_m._deter_net._dyn_in1, mx_m.deter_net.dyn_in1)
    _copy_seq(pt_m._deter_net._dyn_in2, mx_m.deter_net.dyn_in2)
    _copy_seq(pt_m._deter_net._dyn_hid, mx_m.deter_net.dyn_hid)
    _copy_block_linear(pt_m._deter_net._dyn_gru, mx_m.deter_net.dyn_gru)
    _copy_seq(pt_m._obs_net, mx_m.obs_net)
    _copy_seq(pt_m._img_net, mx_m.img_net)


def _get_seq_grad(mx_seq_grads, idx):
    return mx_seq_grads["layers"][idx]


def _check_grad(name: str, pv: torch.Tensor, mv: mx.array) -> float:
    mx.eval(mv)
    a = pv.detach().cpu().numpy()
    b = np.array(mv)
    abs_d = float(np.max(np.abs(a - b)))
    scale = float(np.max(np.abs(a)))
    rel_d = abs_d / max(scale, 1e-8)
    print(f"  {name:<44} abs={abs_d:.3e}  max|ref|={scale:.3e}  abs/max={rel_d:.3e}")
    # RMSNorm(eps=1e-4) at zero reset states scales bias grads up to ~200 (1 ULP > 1e-5).
    assert abs_d < TOL or rel_d < 1e-5, f"{name} failed: abs={abs_d:.3e}, abs/max={rel_d:.3e}"
    return rel_d if scale > 10.0 else abs_d


def _check_rssm_grads(pt_m, mx_grads) -> float:
    worst = 0.0
    for name in ("_dyn_in0", "_dyn_in1", "_dyn_in2", "_dyn_hid"):
        pt_seq = getattr(pt_m._deter_net, name)
        mx_seq_g = mx_grads["deter_net"][name.lstrip("_")]
        for i, pm in enumerate(pt_seq):
            if hasattr(pm, "weight"):
                worst = max(worst, _check_grad(f"deter.{name}.L{i}.w", pm.weight.grad, _get_seq_grad(mx_seq_g, i)["weight"]))
            if getattr(pm, "bias", None) is not None:
                worst = max(worst, _check_grad(f"deter.{name}.L{i}.b", pm.bias.grad, _get_seq_grad(mx_seq_g, i)["bias"]))
    worst = max(worst, _check_grad("deter._dyn_gru.w", pt_m._deter_net._dyn_gru.weight.grad, mx_grads["deter_net"]["dyn_gru"]["weight"]))
    worst = max(worst, _check_grad("deter._dyn_gru.b", pt_m._deter_net._dyn_gru.bias.grad, mx_grads["deter_net"]["dyn_gru"]["bias"]))
    for name in ("_obs_net", "_img_net"):
        pt_seq = getattr(pt_m, name)
        mx_seq_g = mx_grads[name.lstrip("_")]
        for i, pm in enumerate(pt_seq):
            if hasattr(pm, "weight"):
                worst = max(worst, _check_grad(f"{name}.L{i}.w", pm.weight.grad, _get_seq_grad(mx_seq_g, i)["weight"]))
            if getattr(pm, "bias", None) is not None:
                worst = max(worst, _check_grad(f"{name}.L{i}.b", pm.bias.grad, _get_seq_grad(mx_seq_g, i)["bias"]))
    return worst


def test_rssm_observe_kl_imagine_and_barlow():
    rng = np.random.default_rng(20)
    cfg = SimpleNamespace(
        stoch=4,
        deter=64,
        hidden=32,
        discrete=4,
        img_layers=2,
        obs_layers=1,
        dyn_layers=1,
        blocks=4,
        act="SiLU",
        norm=True,
        unimix_ratio=0.01,
        initial="learned",
        device="cpu",
    )
    B, T, E, A = 2, 4, 24, 3
    pt_m = _DetPtRSSM(cfg, E, A)
    mx_m = mx_rssm.RSSM(cfg, E, A)
    _copy_rssm(pt_m, mx_m)

    # initial
    is_pt, id_pt = pt_m.initial(B)
    is_mx, id_mx = mx_m.initial(B)
    worst = max(_check("initial.stoch", _diff(is_pt, is_mx)), _check("initial.deter", _diff(id_pt, id_mx)))

    embed_np = rng.normal(size=(B, T, E)).astype(np.float32)
    action_np = rng.normal(size=(B, T, A)).astype(np.float32) * 2.0  # triggers action clip
    reset_np = np.array([[True, False, False, False], [False, False, True, False]], dtype=bool)
    free = 1.0

    # PyTorch observe + prior + kl_loss + imagine_with_action
    embed_pt = torch.tensor(embed_np, requires_grad=True)
    action_pt = torch.tensor(action_np)
    reset_pt = torch.tensor(reset_np)
    post_s_pt, post_d_pt, post_l_pt = pt_m.observe(embed_pt, action_pt, (is_pt, id_pt), reset_pt)
    _, prior_l_pt = pt_m.prior(post_d_pt)
    dyn_pt, rep_pt = pt_m.kl_loss(post_l_pt, prior_l_pt, free=free)
    feat_pt = pt_m.get_feat(post_s_pt, post_d_pt)
    img_s_pt, img_d_pt = pt_m.imagine_with_action(post_s_pt[:, -1], post_d_pt[:, -1], action_pt)

    # Barlow Twins (exact formula from r2dreamer-main/dreamer.py)
    pt_prj = pt_net.Projector(pt_m.feat_size, E)
    mx_prj = mx_net.Projector(mx_m.feat_size, E)
    _copy_linear(pt_prj.w, mx_prj.w)
    barlow_lambd = 5e-4

    x1_pt = pt_prj(feat_pt.reshape(B * T, -1))
    x2_pt = embed_pt.reshape(B * T, -1).detach()
    x1n_pt = (x1_pt - x1_pt.mean(0)) / (x1_pt.std(0) + 1e-8)
    x2n_pt = (x2_pt - x2_pt.mean(0)) / (x2_pt.std(0) + 1e-8)
    c_pt = torch.mm(x1n_pt.T, x2n_pt) / (B * T)
    inv_pt = (torch.diagonal(c_pt) - 1.0).pow(2).sum()
    off_mask_pt = ~torch.eye(E, dtype=torch.bool)
    red_pt = c_pt[off_mask_pt].pow(2).sum()
    barlow_pt = inv_pt + barlow_lambd * red_pt

    total_pt = dyn_pt.mean() + 0.1 * rep_pt.mean() + 0.05 * barlow_pt + 0.1 * img_d_pt.mean()
    total_pt.backward()

    # MLX forward
    det_fn = lambda d: d.mode
    embed_mx = mx.array(embed_np)
    action_mx = mx.array(action_np)
    reset_mx = mx.array(reset_np)
    post_s_mx, post_d_mx, post_l_mx = mx_m.observe(embed_mx, action_mx, (is_mx, id_mx), reset_mx, sample_fn=det_fn)
    _, prior_l_mx = mx_m.prior(post_d_mx, sample_fn=det_fn)
    dyn_mx, rep_mx = mx_m.kl_loss(post_l_mx, prior_l_mx, free=free)
    feat_mx = mx_m.get_feat(post_s_mx, post_d_mx)
    img_s_mx, img_d_mx = mx_m.imagine_with_action(post_s_mx[:, -1], post_d_mx[:, -1], action_mx, sample_fn=det_fn)

    worst = max(worst, _check("observe.post_stoch", _diff(post_s_pt, post_s_mx)))
    worst = max(worst, _check("observe.post_deter", _diff(post_d_pt, post_d_mx)))
    worst = max(worst, _check("observe.post_logit", _diff(post_l_pt, post_l_mx)))
    worst = max(worst, _check("prior.logit", _diff(prior_l_pt, prior_l_mx)))
    worst = max(worst, _check("kl_loss.dyn", _diff(dyn_pt, dyn_mx)))
    worst = max(worst, _check("kl_loss.rep", _diff(rep_pt, rep_mx)))
    worst = max(worst, _check("imagine.stoch", _diff(img_s_pt, img_s_mx)))
    worst = max(worst, _check("imagine.deter", _diff(img_d_pt, img_d_mx)))

    def mx_total_fn():
        ps, pd, pl = mx_m.observe(embed_mx, action_mx, (is_mx, id_mx), reset_mx, sample_fn=det_fn)
        _, prl = mx_m.prior(pd, sample_fn=det_fn)
        dl, rl = mx_m.kl_loss(pl, prl, free=free)
        feat = mx_m.get_feat(ps, pd)
        _, id_img = mx_m.imagine_with_action(ps[:, -1], pd[:, -1], action_mx, sample_fn=det_fn)
        x1 = mx_prj(mx.reshape(feat, (B * T, -1)))
        x2 = mx.stop_gradient(mx.reshape(embed_mx, (B * T, -1)))
        x1n = (x1 - mx.mean(x1, axis=0)) / (mx.std(x1, axis=0, ddof=1) + 1e-8)
        x2n = (x2 - mx.mean(x2, axis=0)) / (mx.std(x2, axis=0, ddof=1) + 1e-8)
        c = mx.matmul(x1n.T, x2n) / (B * T)
        inv = mx.sum((mx.diag(c) - 1.0) ** 2)
        red = mx.sum((c * (1.0 - mx.eye(E, dtype=mx.float32))) ** 2)
        bl = inv + barlow_lambd * red
        return mx.mean(dl) + 0.1 * mx.mean(rl) + 0.05 * bl + 0.1 * mx.mean(id_img)

    # Joint value_and_grad for both RSSM & Projector
    class _Wrap(mxnn.Module):
        def __init__(self, r, p):
            super().__init__()
            self.r = r
            self.p = p

    wrap = _Wrap(mx_m, mx_prj)
    total_mx, grads = mxnn.value_and_grad(wrap, mx_total_fn)()
    worst = max(worst, _check("total_loss (dyn+rep+barlow+img)", _diff(total_pt, total_mx)))
    worst = max(worst, _check("barlow prj.w.grad", _diff(pt_prj.w.weight.grad, grads["p"]["w"]["weight"])))
    worst = max(worst, _check_rssm_grads(pt_m, grads["r"]))

    # Real stochastic rsample smoke check (default code path)
    ps_r, pd_r, _ = mx_m.observe(embed_mx, action_mx, (is_mx, id_mx), reset_mx, key=mx.random.key(0))
    mx.eval(ps_r, pd_r)
    ps_np = np.array(ps_r)
    assert np.allclose(ps_np.sum(axis=-1), 1.0)
    assert np.all((ps_np == 0.0) | (ps_np == 1.0))
    assert np.all(np.isfinite(np.array(pd_r)))
    print("  stochastic observe() smoke check             OK (exact one-hot, finite)")
    return worst


def main():
    t0 = time.perf_counter()
    print("=" * 72)
    print("Block 3 Parity Tests: RSSM + Barlow-Twins (PyTorch vs MLX, float32)")
    print("=" * 72)
    worst = test_rssm_observe_kl_imagine_and_barlow()
    dt = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ALL BLOCK 3 TESTS PASSED | max_abs_diff = {worst:.3e} | time = {dt:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
