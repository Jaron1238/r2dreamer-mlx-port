"""Block 1 numerical parity tests against r2dreamer-main (float32)."""

import importlib.util
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

PORT_DIR = Path(__file__).resolve().parent.parent
REF_DIR = Path(__file__).resolve().parent.parent.parent / "r2dreamer-main"
TOL = 1e-5


def _load_file_as(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))

import distributions as mx_dists
import tools as mx_tools
from optim import LaProp as MxLaProp
from optim import clip_grad_agc as mx_clip_grad_agc

_saved_tools = sys.modules.get("tools")
try:
    pt_tools = _load_file_as("pt_tools", REF_DIR / "tools.py")
    sys.modules["tools"] = pt_tools
    pt_dists = _load_file_as("pt_distributions", REF_DIR / "distributions.py")
finally:
    if _saved_tools is not None:
        sys.modules["tools"] = _saved_tools
    else:
        sys.modules.pop("tools", None)

pt_laprop_mod = _load_file_as("pt_laprop", REF_DIR / "optim" / "laprop.py")
pt_agc_mod = _load_file_as("pt_agc", REF_DIR / "optim" / "agc.py")
PtLaProp = pt_laprop_mod.LaProp
pt_clip_grad_agc_ = pt_agc_mod.clip_grad_agc_


def _diff(a_pt: torch.Tensor, a_mx: mx.array) -> float:
    mx.eval(a_mx)
    return float(np.max(np.abs(a_pt.detach().cpu().numpy() - np.array(a_mx))))


def _check(name: str, d: float, tol: float = TOL) -> float:
    print(f"  {name:<42} max_abs_diff = {d:.3e}")
    assert d < tol, f"{name} failed: max_abs_diff={d:.3e} >= {tol:.3e}"
    return d


def _check_scaled(name: str, a_pt: torch.Tensor, a_mx: mx.array, tol: float = TOL) -> float:
    mx.eval(a_mx)
    a = a_pt.detach().cpu().numpy()
    b = np.array(a_mx)
    abs_d = float(np.max(np.abs(a - b)))
    scale = float(np.max(np.abs(a)))
    rel_d = abs_d / max(scale, 1e-8)
    print(f"  {name:<42} abs = {abs_d:.3e}  max|ref| = {scale:.3e}  abs/max = {rel_d:.3e}")
    assert rel_d < tol, f"{name} failed: abs/max={rel_d:.3e} >= {tol:.3e}"
    return rel_d


def test_basic_math():
    rng = np.random.default_rng(0)
    x_np = rng.normal(size=(2, 4, 7)).astype(np.float32) * 3.0
    l1_np = rng.normal(size=(2, 4, 6)).astype(np.float32)
    l2_np = rng.normal(size=(2, 4, 6)).astype(np.float32)
    w_np = rng.normal(size=x_np.shape).astype(np.float32)

    mx_worst = 0.0
    x_pt = torch.tensor(x_np, requires_grad=True)
    y_pt = pt_dists.symlog(x_pt)
    (y_pt * torch.tensor(w_np)).sum().backward()
    x_mx = mx.array(x_np)
    y_mx = mx_dists.symlog(x_mx)
    _, g_mx = mx.value_and_grad(lambda x: mx.sum(mx_dists.symlog(x) * mx.array(w_np)))(x_mx)
    mx_worst = max(mx_worst, _check("symlog fwd", _diff(y_pt, y_mx)))
    mx_worst = max(mx_worst, _check("symlog grad", _diff(x_pt.grad, g_mx)))

    x_pt = torch.tensor(x_np, requires_grad=True)
    y_pt = pt_dists.symexp(x_pt)
    (y_pt * torch.tensor(w_np)).sum().backward()
    y_mx = mx_dists.symexp(x_mx)
    _, g_mx = mx.value_and_grad(lambda x: mx.sum(mx_dists.symexp(x) * mx.array(w_np)))(x_mx)
    _check_scaled("symexp fwd", y_pt, y_mx)
    _check_scaled("symexp grad", x_pt.grad, g_mx)

    l1_pt = torch.tensor(l1_np, requires_grad=True)
    u_pt = pt_dists.unimix_logits(l1_pt, 0.01)
    u_pt.sum().backward()
    u_mx = mx_dists.unimix_logits(mx.array(l1_np), 0.01)
    _, gu_mx = mx.value_and_grad(lambda a: mx.sum(mx_dists.unimix_logits(a, 0.01)))(mx.array(l1_np))
    mx_worst = max(mx_worst, _check("unimix_logits fwd", _diff(u_pt, u_mx)))
    mx_worst = max(mx_worst, _check("unimix_logits grad", _diff(l1_pt.grad, gu_mx)))

    l1_pt = torch.tensor(l1_np, requires_grad=True)
    l2_pt = torch.tensor(l2_np, requires_grad=True)
    kl_pt = pt_dists.kl(l1_pt, l2_pt)
    kl_pt.sum().backward()
    kl_mx = mx_dists.kl(mx.array(l1_np), mx.array(l2_np))
    _, (g1_mx, g2_mx) = mx.value_and_grad(
        lambda a, b: mx.sum(mx_dists.kl(a, b)), argnums=(0, 1)
    )(mx.array(l1_np), mx.array(l2_np))
    mx_worst = max(mx_worst, _check("kl fwd", _diff(kl_pt, kl_mx)))
    mx_worst = max(mx_worst, _check("kl grad_left", _diff(l1_pt.grad, g1_mx)))
    mx_worst = max(mx_worst, _check("kl grad_right", _diff(l2_pt.grad, g2_mx)))
    return mx_worst


def test_onehot_and_multi_onehot():
    rng = np.random.default_rng(1)
    mx_worst = 0.0

    logits_np = rng.normal(size=(2, 4, 5)).astype(np.float32)
    val_idx = rng.integers(0, 5, size=(2, 4))
    val_np = np.eye(5, dtype=np.float32)[val_idx]
    w_np = rng.normal(size=logits_np.shape).astype(np.float32)

    l_pt = torch.tensor(logits_np, requires_grad=True)
    d_pt = pt_dists.onehot(l_pt, unimix_ratio=0.01)
    mode_pt = d_pt.mode
    lp_pt = d_pt.log_prob(torch.tensor(val_np))
    ent_pt = d_pt.entropy()
    ((mode_pt * torch.tensor(w_np)).sum() + lp_pt.sum() + ent_pt.sum()).backward()

    l_mx = mx.array(logits_np)
    d_mx = mx_dists.onehot(l_mx, unimix_ratio=0.01)
    mx_worst = max(mx_worst, _check("OneHotDist.mode fwd", _diff(mode_pt, d_mx.mode)))
    mx_worst = max(mx_worst, _check("OneHotDist.log_prob fwd", _diff(lp_pt, d_mx.log_prob(mx.array(val_np)))))
    mx_worst = max(mx_worst, _check("OneHotDist.entropy fwd", _diff(ent_pt, d_mx.entropy())))

    def mx_loss(logits):
        d = mx_dists.onehot(logits, unimix_ratio=0.01)
        return mx.sum(d.mode * mx.array(w_np)) + mx.sum(d.log_prob(mx.array(val_np))) + mx.sum(d.entropy())

    _, g_mx = mx.value_and_grad(mx_loss)(l_mx)
    mx_worst = max(mx_worst, _check("OneHotDist grad", _diff(l_pt.grad, g_mx)))

    l_pt = torch.tensor(logits_np, requires_grad=True)
    s_pt = pt_dists.onehot(l_pt, unimix_ratio=0.01).rsample()
    (s_pt * torch.tensor(w_np)).sum().backward()

    s_mx = mx_dists.onehot(l_mx, unimix_ratio=0.01).rsample(key=mx.random.key(0))
    mx.eval(s_mx)
    assert s_mx.shape == tuple(s_pt.shape)
    s_mx_np = np.array(s_mx)
    assert np.allclose(s_mx_np.sum(axis=-1), 1.0)
    assert np.all((s_mx_np == 0.0) | (s_mx_np == 1.0))

    _, gs_mx = mx.value_and_grad(
        lambda logits: mx.sum(mx_dists.onehot(logits, unimix_ratio=0.01).rsample(key=mx.random.key(123)) * mx.array(w_np))
    )(l_mx)
    mx_worst = max(mx_worst, _check("OneHotDist.rsample ST grad", _diff(l_pt.grad, gs_mx)))

    shapes = (3, 5, 2)
    ml_np = rng.normal(size=(2, 4, sum(shapes))).astype(np.float32)
    mv_np = np.concatenate(
        [np.eye(s, dtype=np.float32)[rng.integers(0, s, size=(2, 4))] for s in shapes], axis=-1
    )
    mw_np = rng.normal(size=ml_np.shape).astype(np.float32)

    ml_pt = torch.tensor(ml_np, requires_grad=True)
    md_pt = pt_dists.multi_onehot(ml_pt, unimix_ratio=0.01, shape=shapes)
    m_mode_pt = md_pt.mode
    m_lp_pt = md_pt.log_prob(torch.tensor(mv_np))
    m_ent_pt = md_pt.entropy()
    ((m_mode_pt * torch.tensor(mw_np)).sum() + m_lp_pt.sum() + m_ent_pt.sum()).backward()

    ml_mx = mx.array(ml_np)
    md_mx = mx_dists.multi_onehot(ml_mx, unimix_ratio=0.01, shape=shapes)
    mx_worst = max(mx_worst, _check("MultiOneHotDist.mode fwd", _diff(m_mode_pt, md_mx.mode)))
    mx_worst = max(mx_worst, _check("MultiOneHotDist.log_prob fwd", _diff(m_lp_pt, md_mx.log_prob(mx.array(mv_np)))))
    mx_worst = max(mx_worst, _check("MultiOneHotDist.entropy fwd", _diff(m_ent_pt, md_mx.entropy())))

    def mx_mloss(logits):
        d = mx_dists.multi_onehot(logits, unimix_ratio=0.01, shape=shapes)
        return mx.sum(d.mode * mx.array(mw_np)) + mx.sum(d.log_prob(mx.array(mv_np))) + mx.sum(d.entropy())

    _, mg_mx = mx.value_and_grad(mx_mloss)(ml_mx)
    mx_worst = max(mx_worst, _check("MultiOneHotDist grad", _diff(ml_pt.grad, mg_mx)))
    return mx_worst


def test_twohot_mse_symlog():
    rng = np.random.default_rng(2)
    mx_worst = 0.0

    # Strict < 1e-5 verification of TwoHot math & autodiff on bounded bins [-5, 5]
    bins_np = np.linspace(-5.0, 5.0, 255, dtype=np.float32)
    logits_np = rng.normal(size=(2, 4, 255)).astype(np.float32)
    target_lin = np.array([[[-10.0], [-1.2], [0.0], [2.3]], [[-5.0], [0.01], [4.99], [10.0]]], dtype=np.float32)
    w_np = rng.normal(size=(2, 4, 1)).astype(np.float32)

    l_pt = torch.tensor(logits_np, requires_grad=True)
    d_pt = pt_dists.TwoHot(l_pt, torch.tensor(bins_np))
    m_pt = d_pt.mode()
    lp_pt = d_pt.log_prob(torch.tensor(target_lin))
    ((m_pt * torch.tensor(w_np)).sum() + lp_pt.sum()).backward()

    l_mx = mx.array(logits_np)
    d_mx = mx_dists.TwoHot(l_mx, mx.array(bins_np))
    mx_worst = max(mx_worst, _check("TwoHot(lin[-5,5]).mode fwd", _diff(m_pt, d_mx.mode())))
    mx_worst = max(mx_worst, _check("TwoHot(lin[-5,5]).log_prob fwd", _diff(lp_pt, d_mx.log_prob(mx.array(target_lin)))))
    _, g_lin = mx.value_and_grad(
        lambda l: mx.sum(mx_dists.TwoHot(l, mx.array(bins_np)).mode() * mx.array(w_np))
        + mx.sum(mx_dists.TwoHot(l, mx.array(bins_np)).log_prob(mx.array(target_lin)))
    )(l_mx)
    mx_worst = max(mx_worst, _check("TwoHot(lin[-5,5]) grad", _diff(l_pt.grad, g_lin)))

    # Full symexp_twohot (bins reach +-4.85e8; float32 ULP at peak = 32.0)
    for bin_num in (255, 254):
        logits_np = rng.normal(size=(2, 4, bin_num)).astype(np.float32)
        target_np = np.array(
            [[[-1e5], [0.0], [1.25], [500.0]], [[-3.7], [1e-4], [42.0], [1e9]]], dtype=np.float32
        )
        l_pt = torch.tensor(logits_np, requires_grad=True)
        d_pt = pt_dists.symexp_twohot(l_pt, bin_num=bin_num)
        mode_pt = d_pt.mode()
        lp_pt = d_pt.log_prob(torch.tensor(target_np))
        ((mode_pt * torch.tensor(w_np)).sum() + lp_pt.sum()).backward()

        l_mx = mx.array(logits_np)
        d_mx = mx_dists.symexp_twohot(l_mx, bin_num=bin_num)
        _check_scaled(f"symexp_twohot({bin_num}).mode fwd", mode_pt, d_mx.mode())
        mx_worst = max(mx_worst, _check(f"symexp_twohot({bin_num}).log_prob fwd", _diff(lp_pt, d_mx.log_prob(mx.array(target_np)))))
        _, g_mx = mx.value_and_grad(
            lambda l: mx.sum(mx_dists.symexp_twohot(l, bin_num=bin_num).mode() * mx.array(w_np))
            + mx.sum(mx_dists.symexp_twohot(l, bin_num=bin_num).log_prob(mx.array(target_np)))
        )(l_mx)
        _check_scaled(f"symexp_twohot({bin_num}) grad", l_pt.grad, g_mx)

    logits_np = rng.normal(size=(2, 4, 255)).astype(np.float32)
    target_np = rng.normal(size=(2, 4, 1)).astype(np.float32) * 10.0
    l_pt = torch.tensor(logits_np, requires_grad=True)
    pt_dists.symexp_twohot(l_pt, bin_num=255).log_prob(torch.tensor(target_np)).sum().backward()
    _, g_mx = mx.value_and_grad(
        lambda l: mx.sum(mx_dists.symexp_twohot(l, bin_num=255).log_prob(mx.array(target_np)))
    )(mx.array(logits_np))
    mx_worst = max(mx_worst, _check("symexp_twohot(255).log_prob grad", _diff(l_pt.grad, g_mx)))

    mode_np = rng.normal(size=(2, 4, 6)).astype(np.float32)
    val_np = rng.normal(size=(2, 4, 6)).astype(np.float32)
    for agg in ("sum", "mean"):
        m_pt = torch.tensor(mode_np, requires_grad=True)
        lp_pt = pt_dists.MSEDist(m_pt, agg=agg).log_prob(torch.tensor(val_np))
        lp_pt.sum().backward()
        m_mx = mx.array(mode_np)
        lp_mx = mx_dists.MSEDist(m_mx, agg=agg).log_prob(mx.array(val_np))
        _, g_mx = mx.value_and_grad(lambda m: mx.sum(mx_dists.MSEDist(m, agg=agg).log_prob(mx.array(val_np))))(m_mx)
        mx_worst = max(mx_worst, _check(f"MSEDist({agg}).log_prob fwd", _diff(lp_pt, lp_mx)))
        mx_worst = max(mx_worst, _check(f"MSEDist({agg}).log_prob grad", _diff(m_pt.grad, g_mx)))

    for dist_name in ("mse", "abs"):
        for agg in ("sum", "mean"):
            m_pt = torch.tensor(mode_np, requires_grad=True)
            d_pt = pt_dists.SymlogDist(m_pt, dist=dist_name, agg=agg)
            lp_pt = d_pt.log_prob(torch.tensor(val_np))
            lp_pt.sum().backward()
            m_mx = mx.array(mode_np)
            d_mx = mx_dists.SymlogDist(m_mx, dist=dist_name, agg=agg)
            mx_worst = max(mx_worst, _check(f"SymlogDist({dist_name},{agg}).mode", _diff(d_pt.mode(), d_mx.mode())))
            mx_worst = max(mx_worst, _check(f"SymlogDist({dist_name},{agg}).lp fwd", _diff(lp_pt, d_mx.log_prob(mx.array(val_np)))))
            _, g_mx = mx.value_and_grad(
                lambda m: mx.sum(mx_dists.SymlogDist(m, dist=dist_name, agg=agg).log_prob(mx.array(val_np)))
            )(m_mx)
            mx_worst = max(mx_worst, _check(f"SymlogDist({dist_name},{agg}).lp grad", _diff(m_pt.grad, g_mx)))
    return mx_worst


def test_continuous_and_binary():
    rng = np.random.default_rng(3)
    mx_worst = 0.0

    x_np = rng.normal(size=(2, 4, 6)).astype(np.float32)
    act_np = np.clip(rng.normal(size=(2, 4, 3)).astype(np.float32), -0.9, 0.9)
    x_pt = torch.tensor(x_np, requires_grad=True)
    d_pt = pt_dists.bounded_normal(x_pt, min_std=0.1, max_std=1.0)
    lp_pt = d_pt.log_prob(torch.tensor(act_np))
    ent_pt = d_pt.entropy()
    (lp_pt.sum() + ent_pt.sum()).backward()

    x_mx = mx.array(x_np)
    d_mx = mx_dists.bounded_normal(x_mx, min_std=0.1, max_std=1.0)
    mx_worst = max(mx_worst, _check("bounded_normal.mean fwd", _diff(d_pt.mean, d_mx.mean)))
    mx_worst = max(mx_worst, _check("bounded_normal.log_prob fwd", _diff(lp_pt, d_mx.log_prob(mx.array(act_np)))))
    mx_worst = max(mx_worst, _check("bounded_normal.entropy fwd", _diff(ent_pt, d_mx.entropy())))
    _, g_mx = mx.value_and_grad(
        lambda a: mx.sum(mx_dists.bounded_normal(a, 0.1, 1.0).log_prob(mx.array(act_np)))
        + mx.sum(mx_dists.bounded_normal(a, 0.1, 1.0).entropy())
    )(x_mx)
    mx_worst = max(mx_worst, _check("bounded_normal grad", _diff(x_pt.grad, g_mx)))

    m_np = rng.normal(size=(2, 4, 3)).astype(np.float32) * 2.0
    std_pt = torch.tensor(0.3, dtype=torch.float32)
    std_mx = mx.array(0.3, dtype=mx.float32)
    m_pt = torch.tensor(m_np, requires_grad=True)
    b_pt = pt_dists.normal_std_fixed(m_pt, std=std_pt)
    b_mode_pt = b_pt.mode
    b_lp_pt = b_pt.log_prob(torch.tensor(act_np))
    (b_mode_pt.sum() + b_lp_pt.sum()).backward()

    m_mx = mx.array(m_np)
    b_mx = mx_dists.normal_std_fixed(m_mx, std=std_mx)
    mx_worst = max(mx_worst, _check("Bound.mode fwd", _diff(b_mode_pt, b_mx.mode)))
    _check_scaled("Bound.log_prob fwd", b_lp_pt, b_mx.log_prob(mx.array(act_np)))
    _, gb_mx = mx.value_and_grad(
        lambda a: mx.sum(mx_dists.normal_std_fixed(a, std_mx).mode)
        + mx.sum(mx_dists.normal_std_fixed(a, std_mx).log_prob(mx.array(act_np)))
    )(m_mx)
    mx_worst = max(mx_worst, _check("Bound grad", _diff(m_pt.grad, gb_mx)))

    bl_np = rng.normal(size=(2, 4, 1)).astype(np.float32) * 3.0
    bt_np = rng.integers(0, 2, size=(2, 4, 1)).astype(np.float32)
    bl_pt = torch.tensor(bl_np, requires_grad=True)
    bd_pt = pt_dists.binary(bl_pt)
    blp_pt = bd_pt.log_prob(torch.tensor(bt_np))
    bent_pt = bd_pt.entropy()
    (blp_pt.sum() + bent_pt.sum()).backward()

    bl_mx = mx.array(bl_np)
    bd_mx = mx_dists.binary(bl_mx)
    mx_worst = max(mx_worst, _check("binary.mean fwd", _diff(bd_pt.mean, bd_mx.mean)))
    mx_worst = max(mx_worst, _check("binary.mode fwd", _diff(bd_pt.mode, bd_mx.mode)))
    mx_worst = max(mx_worst, _check("binary.log_prob fwd", _diff(blp_pt, bd_mx.log_prob(mx.array(bt_np)))))
    mx_worst = max(mx_worst, _check("binary.entropy fwd", _diff(bent_pt, bd_mx.entropy())))
    _, bg_mx = mx.value_and_grad(
        lambda a: mx.sum(mx_dists.binary(a).log_prob(mx.array(bt_np)))
        + mx.sum(mx_dists.binary(a).entropy())
    )(bl_mx)
    mx_worst = max(mx_worst, _check("binary grad", _diff(bl_pt.grad, bg_mx)))
    return mx_worst


def test_tools_and_optim():
    rng = np.random.default_rng(4)
    mx_worst = 0.0

    t_np = rng.normal(size=(2, 4, 5)).astype(np.float32)
    r_np = rng.normal(size=(2,)).astype(np.float32)
    mx_worst = max(mx_worst, _check("tools.rpad", _diff(pt_tools.rpad(torch.tensor(r_np), 2), mx_tools.rpad(mx.array(r_np), 2))))
    mx_worst = max(mx_worst, _check("tools.compute_rms", _diff(pt_tools.compute_rms([torch.tensor(t_np)]), mx_tools.compute_rms([mx.array(t_np)]))))
    mx_worst = max(mx_worst, _check("tools.compute_global_norm", _diff(pt_tools.compute_global_norm([torch.tensor(t_np)]), mx_tools.compute_global_norm([mx.array(t_np)]))))
    stats_pt = pt_tools.tensorstats(torch.tensor(t_np), "x")
    stats_mx = mx_tools.tensorstats(mx.array(t_np), "x")
    for k in stats_pt:
        mx_worst = max(mx_worst, _check(f"tools.tensorstats.{k}", _diff(stats_pt[k], stats_mx[k])))

    p1_np = rng.normal(size=(8, 4)).astype(np.float32)
    p2_np = np.array([1e-5, -1e-5], dtype=np.float32)
    g1_np = rng.normal(size=(8, 4)).astype(np.float32) * 10.0
    g2_np = np.array([0.5, -0.5], dtype=np.float32)
    g3_np = np.array([1e-5, 1e-5], dtype=np.float32)

    pt_params = [
        torch.tensor(p1_np, requires_grad=True),
        torch.tensor(p2_np, requires_grad=True),
        torch.tensor(p1_np, requires_grad=True),
    ]
    pt_params[0].grad = torch.tensor(g1_np)
    pt_params[1].grad = torch.tensor(g2_np)
    pt_params[2].grad = torch.tensor(np.pad(g3_np, (0, 30)).reshape(8, 4))
    pt_clip_grad_agc_(pt_params, clip=0.3, pmin=1e-3, foreach=False)

    mx_params = {"p0": mx.array(p1_np), "p1": mx.array(p2_np), "p2": mx.array(p1_np)}
    mx_grads = {
        "p0": mx.array(g1_np),
        "p1": mx.array(g2_np),
        "p2": mx.array(np.pad(g3_np, (0, 30)).reshape(8, 4)),
    }
    mx_clipped = mx_clip_grad_agc(mx_grads, mx_params, clip=0.3, pmin=1e-3)
    for i, k in enumerate(("p0", "p1", "p2")):
        mx_worst = max(mx_worst, _check(f"clip_grad_agc.{k}", _diff(pt_params[i].grad, mx_clipped[k])))

    configs = [
        dict(lr=4e-4, betas=(0.9, 0.999), eps=1e-15, weight_decay=0.0, amsgrad=False, centered=False),
        dict(lr=1e-3, betas=(0.9, 0.99), eps=1e-20, weight_decay=1e-3, amsgrad=True, centered=True),
    ]
    for ci, cfg in enumerate(configs):
        p_init = rng.normal(size=(5, 7)).astype(np.float32)
        p_pt = torch.tensor(p_init, requires_grad=True)
        opt_pt = PtLaProp([p_pt], **cfg)

        p_mx = {"w": mx.array(p_init)}
        opt_mx = MxLaProp(**cfg)

        step_worst = 0.0
        for _ in range(12):
            g_np = rng.normal(size=(5, 7)).astype(np.float32)
            p_pt.grad = torch.tensor(g_np)
            opt_pt.step()

            p_mx = opt_mx.apply_gradients({"w": mx.array(g_np)}, p_mx)
            mx.eval(p_mx["w"])
            step_worst = max(step_worst, _diff(p_pt, p_mx["w"]))
        mx_worst = max(mx_worst, _check(f"LaProp cfg{ci} (12 steps)", step_worst))
    return mx_worst


def main():
    t0 = time.perf_counter()
    print("=" * 72)
    print("Block 1 Final Parity Tests (PyTorch r2dreamer-main vs MLX, float32)")
    print("=" * 72)
    worst = 0.0
    print("\n--- Basic math & KL ---")
    worst = max(worst, test_basic_math())
    print("\n--- OneHotDist & MultiOneHotDist ---")
    worst = max(worst, test_onehot_and_multi_onehot())
    print("\n--- TwoHot, MSEDist, SymlogDist ---")
    worst = max(worst, test_twohot_mse_symlog())
    print("\n--- bounded_normal, Bound, binary ---")
    worst = max(worst, test_continuous_and_binary())
    print("\n--- tools, AGC, LaProp ---")
    worst = max(worst, test_tools_and_optim())
    dt = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ALL BLOCK 1 TESTS PASSED | strict max_abs_diff = {worst:.3e} | time = {dt:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
