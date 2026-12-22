"""Block 2 numerical parity tests against r2dreamer-main/networks.py (r2dreamer path, float32)."""

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as mxnn
import numpy as np
import torch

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

_saved_tools = sys.modules.get("tools")
_saved_dists = sys.modules.get("distributions")
try:
    pt_tools = _load_file_as("pt_tools_b2", REF_DIR / "tools.py")
    sys.modules["tools"] = pt_tools
    pt_dists = _load_file_as("pt_distributions_b2", REF_DIR / "distributions.py")
    sys.modules["distributions"] = pt_dists
    pt_net = _load_file_as("pt_networks_b2", REF_DIR / "networks.py")
finally:
    if _saved_tools is not None:
        sys.modules["tools"] = _saved_tools
    else:
        sys.modules.pop("tools", None)
    if _saved_dists is not None:
        sys.modules["distributions"] = _saved_dists
    else:
        sys.modules.pop("distributions", None)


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


def _copy_conv2d(pt_m, mx_m):
    mx_m.weight = mx.array(pt_m.weight.detach().cpu().numpy().transpose(0, 2, 3, 1))
    if getattr(pt_m, "bias", None) is not None:
        mx_m.bias = mx.array(pt_m.bias.detach().cpu().numpy())


def _copy_rmsnorm(pt_m, mx_m):
    mx_m.weight = mx.array(pt_m.weight.detach().cpu().numpy())


def _copy_sequential(pt_seq, mx_seq):
    for pm, mm in zip(pt_seq, mx_seq.layers):
        if isinstance(pm, torch.nn.Conv2d):
            _copy_conv2d(pm, mm)
        elif isinstance(pm, torch.nn.Linear):
            _copy_linear(pm, mm)
        elif isinstance(pm, torch.nn.RMSNorm):
            _copy_rmsnorm(pm, mm)


def _check_seq_grads(prefix: str, pt_seq, mx_seq_grads) -> float:
    worst = 0.0
    for i, pm in enumerate(pt_seq):
        g = mx_seq_grads["layers"][i]
        if isinstance(pm, torch.nn.Conv2d):
            g_w = mx.transpose(g["weight"], (0, 3, 1, 2))
            worst = max(worst, _check(f"{prefix}.L{i}.grad_w", _diff(pm.weight.grad, g_w)))
            if pm.bias is not None:
                worst = max(worst, _check(f"{prefix}.L{i}.grad_b", _diff(pm.bias.grad, g["bias"])))
        elif isinstance(pm, torch.nn.Linear):
            worst = max(worst, _check(f"{prefix}.L{i}.grad_w", _diff(pm.weight.grad, g["weight"])))
            if pm.bias is not None:
                worst = max(worst, _check(f"{prefix}.L{i}.grad_b", _diff(pm.bias.grad, g["bias"])))
        elif isinstance(pm, torch.nn.RMSNorm):
            worst = max(worst, _check(f"{prefix}.L{i}.grad_w", _diff(pm.weight.grad, g["weight"])))
    return worst


def test_block_linear():
    rng = np.random.default_rng(10)
    pt_m = pt_net.BlockLinear(in_ch=32, out_ch=48, blocks=4)
    pt_tools.weight_init_(pt_m)
    mx_m = mx_net.BlockLinear(in_ch=32, out_ch=48, blocks=4)
    mx_m.weight = mx.array(pt_m.weight.detach().cpu().numpy())
    mx_m.bias = mx.array(pt_m.bias.detach().cpu().numpy())

    x_np = rng.normal(size=(2, 4, 32)).astype(np.float32)
    w_np = rng.normal(size=(2, 4, 48)).astype(np.float32)
    x_pt = torch.tensor(x_np, requires_grad=True)
    y_pt = pt_m(x_pt)
    (y_pt * torch.tensor(w_np)).sum().backward()

    y_mx = mx_m(mx.array(x_np))
    _, grads = mxnn.value_and_grad(mx_m, lambda x: mx.sum(mx_m(x) * mx.array(w_np)))(mx.array(x_np))
    worst = _check("BlockLinear fwd", _diff(y_pt, y_mx))
    worst = max(worst, _check("BlockLinear grad_w", _diff(pt_m.weight.grad, grads["weight"])))
    worst = max(worst, _check("BlockLinear grad_b", _diff(pt_m.bias.grad, grads["bias"])))
    return worst


def test_conv2d_same_pad():
    rng = np.random.default_rng(11)
    worst = 0.0
    for k, s in ((5, 1), (4, 1), (5, 2), (3, 2)):
        pt_m = pt_net.Conv2dSamePad(3, 8, kernel_size=k, stride=s, bias=True)
        pt_tools.weight_init_(pt_m)
        mx_m = mx_net.Conv2dSamePad(3, 8, kernel_size=k, stride=s, bias=True)
        _copy_conv2d(pt_m, mx_m)

        x_nhwc = rng.normal(size=(2, 16, 16, 3)).astype(np.float32)
        x_pt = torch.tensor(x_nhwc.transpose(0, 3, 1, 2), requires_grad=True)
        y_pt = pt_m(x_pt)
        w_nchw = rng.normal(size=tuple(y_pt.shape)).astype(np.float32)
        (y_pt * torch.tensor(w_nchw)).sum().backward()

        y_mx = mx_m(mx.array(x_nhwc))
        w_nhwc = mx.array(w_nchw.transpose(0, 2, 3, 1))
        _, grads = mxnn.value_and_grad(mx_m, lambda x: mx.sum(mx_m(x) * w_nhwc))(mx.array(x_nhwc))

        worst = max(worst, _check(f"Conv2dSamePad(k={k},s={s}) fwd", _diff(y_pt.permute(0, 2, 3, 1), y_mx)))
        worst = max(
            worst,
            _check(f"Conv2dSamePad(k={k},s={s}) grad_w", _diff(pt_m.weight.grad, mx.transpose(grads["weight"], (0, 3, 1, 2)))),
        )
        worst = max(worst, _check(f"Conv2dSamePad(k={k},s={s}) grad_b", _diff(pt_m.bias.grad, grads["bias"])))
    return worst


def test_rmsnorm2d():
    rng = np.random.default_rng(12)
    pt_m = pt_net.RMSNorm2D(8, eps=1e-4)
    mx_m = mx_net.RMSNorm2D(8, eps=1e-4)
    _copy_rmsnorm(pt_m, mx_m)

    x_nhwc = rng.normal(size=(2, 8, 8, 8)).astype(np.float32)
    w_nhwc = rng.normal(size=x_nhwc.shape).astype(np.float32)
    x_pt = torch.tensor(x_nhwc.transpose(0, 3, 1, 2), requires_grad=True)
    y_pt = pt_m(x_pt).permute(0, 2, 3, 1)
    (y_pt * torch.tensor(w_nhwc)).sum().backward()

    y_mx = mx_m(mx.array(x_nhwc))
    _, grads = mxnn.value_and_grad(mx_m, lambda x: mx.sum(mx_m(x) * mx.array(w_nhwc)))(mx.array(x_nhwc))
    worst = _check("RMSNorm2D fwd", _diff(y_pt, y_mx))
    worst = max(worst, _check("RMSNorm2D grad_w", _diff(pt_m.weight.grad, grads["weight"])))
    return worst


def test_multi_encoder():
    rng = np.random.default_rng(13)
    cfg = SimpleNamespace(
        cnn_keys="image",
        mlp_keys="state",
        cnn=SimpleNamespace(act="SiLU", norm=True, kernel_size=5, depth=8, mults=[1, 2, 2, 2]),
        mlp=SimpleNamespace(name="mlp_enc", layers=2, units=32, act="SiLU", device="cpu", symlog_inputs=True),
    )
    shapes = {"image": (64, 64, 3), "state": (7,), "reward": (1,), "is_first": (), "log_score": (1,)}

    pt_m = pt_net.MultiEncoder(cfg, shapes)
    mx_m = mx_net.MultiEncoder(cfg, shapes)
    assert pt_m.out_dim == mx_m.out_dim, (pt_m.out_dim, mx_m.out_dim)
    _copy_sequential(pt_m.encoders[0].layers, mx_m.encoders[0].layers)
    _copy_sequential(pt_m.encoders[1].layers, mx_m.encoders[1].layers)

    img_np = rng.uniform(0.0, 1.0, size=(2, 4, 64, 64, 3)).astype(np.float32)
    st_np = rng.normal(size=(2, 4, 7)).astype(np.float32) * 5.0
    w_np = rng.normal(size=(2, 4, pt_m.out_dim)).astype(np.float32)

    obs_pt = {"image": torch.tensor(img_np), "state": torch.tensor(st_np), "reward": torch.zeros(2, 4, 1)}
    y_pt = pt_m(obs_pt)
    (y_pt * torch.tensor(w_np)).sum().backward()

    obs_mx = {"image": mx.array(img_np), "state": mx.array(st_np), "reward": mx.zeros((2, 4, 1))}
    y_mx = mx_m(obs_mx)
    _, grads = mxnn.value_and_grad(mx_m, lambda o: mx.sum(mx_m(o) * mx.array(w_np)))(obs_mx)

    worst = _check("MultiEncoder(64x64x3+state) fwd", _diff(y_pt, y_mx))
    worst = max(worst, _check_seq_grads("MultiEnc.cnn", pt_m.encoders[0].layers, grads["encoders"][0]["layers"]))
    worst = max(worst, _check_seq_grads("MultiEnc.mlp", pt_m.encoders[1].layers, grads["encoders"][1]["layers"]))
    return worst


def test_mlp_heads_and_projector():
    rng = np.random.default_rng(14)
    inp_dim = 48
    x_np = rng.normal(size=(2, 4, inp_dim)).astype(np.float32)
    worst = 0.0

    head_specs = [
        ("bounded_normal", [3], SimpleNamespace(name="bounded_normal", min_std=0.1, max_std=1.0), 0.01),
        ("onehot", [5], SimpleNamespace(name="onehot", unimix_ratio=0.01), 0.01),
        ("multi_onehot", [3, 4], SimpleNamespace(name="multi_onehot", unimix_ratio=0.01), 1.0),
        ("symexp_twohot", [255], SimpleNamespace(name="symexp_twohot", bin_num=255), 0.0),
        ("binary", [1], SimpleNamespace(name="binary"), 1.0),
        ("identity", [4], SimpleNamespace(name="identity"), 1.0),
    ]

    for name, shape, dist_cfg, outscale in head_specs:
        cfg = SimpleNamespace(
            name=name,
            layers=2,
            units=32,
            act="SiLU",
            symlog_inputs=False,
            device="cpu",
            outscale=outscale,
            shape=shape,
            dist=dist_cfg,
        )
        pt_h = pt_net.MLPHead(cfg, inp_dim)
        mx_h = mx_net.MLPHead(cfg, inp_dim)
        _copy_sequential(pt_h.mlp.layers, mx_h.mlp.layers)
        _copy_linear(pt_h.last, mx_h.last)

        if name == "bounded_normal":
            t_np = np.clip(rng.normal(size=(2, 4, 3)).astype(np.float32), -0.8, 0.8)
            pt_loss = -pt_h(torch.tensor(x_np)).log_prob(torch.tensor(t_np)).mean()
            mx_loss_fn = lambda x: -mx.mean(mx_h(x).log_prob(mx.array(t_np)))
        elif name == "onehot":
            t_np = np.eye(5, dtype=np.float32)[rng.integers(0, 5, size=(2, 4))]
            pt_loss = -pt_h(torch.tensor(x_np)).log_prob(torch.tensor(t_np)).mean()
            mx_loss_fn = lambda x: -mx.mean(mx_h(x).log_prob(mx.array(t_np)))
        elif name == "multi_onehot":
            t_np = np.concatenate([np.eye(s, dtype=np.float32)[rng.integers(0, s, size=(2, 4))] for s in shape], axis=-1)
            pt_loss = -pt_h(torch.tensor(x_np)).log_prob(torch.tensor(t_np)).mean()
            mx_loss_fn = lambda x: -mx.mean(mx_h(x).log_prob(mx.array(t_np)))
        elif name == "symexp_twohot":
            t_np = rng.normal(size=(2, 4, 1)).astype(np.float32) * 5.0
            pt_loss = -pt_h(torch.tensor(x_np)).log_prob(torch.tensor(t_np)).mean()
            mx_loss_fn = lambda x: -mx.mean(mx_h(x).log_prob(mx.array(t_np)))
        elif name == "binary":
            t_np = rng.integers(0, 2, size=(2, 4, 1)).astype(np.float32)
            pt_loss = -pt_h(torch.tensor(x_np)).log_prob(torch.tensor(t_np)).mean()
            mx_loss_fn = lambda x: -mx.mean(mx_h(x).log_prob(mx.array(t_np)))
        else:
            w_np = rng.normal(size=(2, 4, 4)).astype(np.float32)
            pt_loss = (pt_h(torch.tensor(x_np)) * torch.tensor(w_np)).sum()
            mx_loss_fn = lambda x: mx.sum(mx_h(x) * mx.array(w_np))

        pt_loss.backward()
        mx_loss, grads = mxnn.value_and_grad(mx_h, mx_loss_fn)(mx.array(x_np))
        worst = max(worst, _check(f"MLPHead({name}) loss", _diff(pt_loss, mx_loss)))
        worst = max(worst, _check(f"MLPHead({name}) last.grad_w", _diff(pt_h.last.weight.grad, grads["last"]["weight"])))
        worst = max(worst, _check(f"MLPHead({name}) last.grad_b", _diff(pt_h.last.bias.grad, grads["last"]["bias"])))
        worst = max(worst, _check_seq_grads(f"Head({name})", pt_h.mlp.layers, grads["mlp"]["layers"]))

    pt_p = pt_net.Projector(64, 32)
    mx_p = mx_net.Projector(64, 32)
    _copy_linear(pt_p.w, mx_p.w)
    px_np = rng.normal(size=(8, 64)).astype(np.float32)
    pw_np = rng.normal(size=(8, 32)).astype(np.float32)
    py_pt = pt_p(torch.tensor(px_np))
    (py_pt * torch.tensor(pw_np)).sum().backward()
    py_mx = mx_p(mx.array(px_np))
    _, pgrads = mxnn.value_and_grad(mx_p, lambda x: mx.sum(mx_p(x) * mx.array(pw_np)))(mx.array(px_np))
    worst = max(worst, _check("Projector fwd", _diff(py_pt, py_mx)))
    worst = max(worst, _check("Projector grad_w", _diff(pt_p.w.weight.grad, pgrads["w"]["weight"])))
    return worst


def test_return_ema():
    rng = np.random.default_rng(15)
    pt_ema = pt_net.ReturnEMA(device=torch.device("cpu"), alpha=1e-2)
    mx_ema = mx_net.ReturnEMA(alpha=1e-2)
    worst = 0.0
    for step in range(5):
        r_np = rng.normal(size=(8, 6, 1)).astype(np.float32) * (step + 1) * 5.0
        off_pt, sc_pt = pt_ema(torch.tensor(r_np))
        off_mx, sc_mx = mx_ema(mx.array(r_np))
        worst = max(worst, _check(f"ReturnEMA.s{step}.offset", _diff(off_pt, off_mx)))
        worst = max(worst, _check(f"ReturnEMA.s{step}.scale", _diff(sc_pt, sc_mx)))
        worst = max(worst, _check(f"ReturnEMA.s{step}.ema_vals", _diff(pt_ema.ema_vals, mx_ema.ema_vals)))
    return worst


def main():
    t0 = time.perf_counter()
    print("=" * 72)
    print("Block 2 Parity Tests: r2dreamer networks (PyTorch vs MLX, float32)")
    print("=" * 72)
    worst = 0.0
    print("\n--- BlockLinear ---")
    worst = max(worst, test_block_linear())
    print("\n--- Conv2dSamePad ---")
    worst = max(worst, test_conv2d_same_pad())
    print("\n--- RMSNorm2D ---")
    worst = max(worst, test_rmsnorm2d())
    print("\n--- MultiEncoder (64x64x3 + state) ---")
    worst = max(worst, test_multi_encoder())
    print("\n--- MLPHead & Projector ---")
    worst = max(worst, test_mlp_heads_and_projector())
    print("\n--- ReturnEMA ---")
    worst = max(worst, test_return_ema())
    dt = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ALL BLOCK 2 TESTS PASSED | max_abs_diff = {worst:.3e} | time = {dt:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
