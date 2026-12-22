"""Tests for r2dreamer-mlx-port/envs/ (wrappers parity, ParallelEnv, vision/discrete/proprio integration)."""

import importlib.util
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mlx.core as mx
import numpy as np

PORT_DIR = Path(__file__).resolve().parent.parent
REF_DIR = Path(__file__).resolve().parent.parent.parent / "r2dreamer-main"
if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))

import configs
import dreamer
import envs as mx_envs
import tools as mx_tools
from buffer import SSDReplayBuffer
from trainer import JSONLLogger, OnlineTrainer


class _TinyContEnv(gym.Env):
    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
            "log_success": gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32),
        })
        self.action_space = gym.spaces.Box(-2.0, 2.0, shape=(3,), dtype=np.float32)
        self._t = 0

    def reset(self, **kwargs):
        self._t = 0
        return {
            "image": self._rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            "log_success": 0.0,
            "is_first": True,
            "is_last": False,
            "is_terminal": False,
        }

    def step(self, action):
        self._t += 1
        term = self._t == 25
        return {
            "image": self._rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            "log_success": float(action[0] > 0),
            "is_first": False,
            "is_last": term,
            "is_terminal": term,
        }, float(np.sum(action)), term, {}


class _TinyDiscEnv(gym.Env):
    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
        })
        self.action_space = gym.spaces.Discrete(4)
        self._t = 0

    def reset(self, **kwargs):
        self._t = 0
        return {
            "image": self._rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            "is_first": True,
            "is_last": False,
            "is_terminal": False,
        }

    def step(self, action):
        self._t += 1
        return {
            "image": self._rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            "is_first": False,
            "is_last": False,
            "is_terminal": False,
        }, float(action) * 0.25, False, {}


class _TinyProprioEnv(gym.Env):
    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
            "orientations": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "height": gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32),
        })
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, **kwargs):
        return {
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "orientations": self._rng.normal(size=(6,)).astype(np.float32),
            "height": np.array([1.0], dtype=np.float32),
            "is_first": True,
            "is_last": False,
            "is_terminal": False,
        }

    def step(self, action):
        return {
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "orientations": self._rng.normal(size=(6,)).astype(np.float32),
            "height": np.array([float(action[0])], dtype=np.float32),
            "is_first": False,
            "is_last": False,
            "is_terminal": False,
        }, float(np.sum(action)), False, {}


def _load_ref_wrappers():
    saved_tools = sys.modules.get("tools")
    try:
        spec_t = importlib.util.spec_from_file_location("pt_tools_env", str(REF_DIR / "tools.py"))
        pt_tools = importlib.util.module_from_spec(spec_t)
        spec_t.loader.exec_module(pt_tools)
        sys.modules["tools"] = pt_tools

        spec_w = importlib.util.spec_from_file_location("pt_wrappers_env", str(REF_DIR / "envs" / "wrappers.py"))
        pt_w = importlib.util.module_from_spec(spec_w)
        spec_w.loader.exec_module(pt_w)
    finally:
        if saved_tools is not None:
            sys.modules["tools"] = saved_tools
        else:
            sys.modules.pop("tools", None)
    return pt_w, pt_tools


def _parallel_factory(idx: int):
    e = _TinyContEnv(seed=idx)
    e = mx_envs.wrappers.NormalizeActions(e)
    e = mx_envs.wrappers.TimeLimit(e, 20)
    return mx_envs.wrappers.Dtype(e)


def test_wrappers_parity():
    pt_w, pt_tools = _load_ref_wrappers()
    mx_w = mx_envs.wrappers

    # tools.convert parity
    sample = {"a": np.array([1.5, -2.0], dtype=np.float64), "b": np.array([3], dtype=np.int64), "c": np.zeros((2, 2), dtype=np.uint8), "d": True}
    ca, cb = pt_tools.convert(sample), mx_tools.convert(sample)
    for k in sample:
        assert ca[k].dtype == cb[k].dtype and np.array_equal(ca[k], cb[k])
    print("  tools.convert parity                        OK")

    # NormalizeActions + TimeLimit + Dtype
    a_np = np.array([0.5, -1.0, 0.25], dtype=np.float32)
    e_pt = pt_w.Dtype(pt_w.TimeLimit(pt_w.NormalizeActions(_TinyContEnv(seed=1)), 5))
    e_mx = mx_w.Dtype(mx_w.TimeLimit(mx_w.NormalizeActions(_TinyContEnv(seed=1)), 5))
    o_pt, o_mx = e_pt.reset(), e_mx.reset()
    assert np.array_equal(o_pt["image"], o_mx["image"])
    for t in range(5):
        o_pt, r_pt, d_pt, _ = e_pt.step(a_np)
        o_mx, r_mx, d_mx, _ = e_mx.step(a_np)
        assert r_pt == r_mx and d_pt == d_mx
        assert o_pt["is_last"] == o_mx["is_last"] and o_pt["is_terminal"] == o_mx["is_terminal"]
    assert bool(d_mx) is True and bool(o_mx["is_last"]) is True
    print("  NormalizeActions + TimeLimit + Dtype        OK")

    # OneHotAction + RewardObs
    oh_pt = pt_w.Dtype(pt_w.RewardObs(pt_w.OneHotAction(_TinyDiscEnv(seed=2))))
    oh_mx = mx_w.Dtype(mx_w.RewardObs(mx_w.OneHotAction(_TinyDiscEnv(seed=2))))
    assert oh_mx.action_space.discrete is True
    oh_pt.reset()
    oh_mx.reset()
    act_oh = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    op, rp, _, _ = oh_pt.step(act_oh)
    om, rm, _, _ = oh_mx.step(act_oh)
    assert rp == rm and np.array_equal(op["obs_reward"], om["obs_reward"])
    print("  OneHotAction + RewardObs                    OK")

    # MultiOneHotAction pure NumPy parity vs PyTorch
    class _MDEnv(gym.Env):
        def __init__(self):
            self.action_space = gym.spaces.MultiDiscrete([3, 4])
            self.action_space.low = np.array([0, 0], dtype=np.int64)
            self.observation_space = gym.spaces.Dict({})

    import torch
    md_pt = pt_w.MultiOneHotAction(_MDEnv(), device="cpu")
    md_mx = mx_w.MultiOneHotAction(_MDEnv())
    x = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    assert np.array_equal(md_pt.convert(torch.tensor(x)).numpy(), md_mx.convert(x))
    print("  MultiOneHotAction (NumPy vs PyTorch)        OK")


def test_parallel_env():
    for n in (1, 2):
        pe = mx_envs.parallel.ParallelEnv(_parallel_factory, env_num=n)
        try:
            done = np.ones((n,), dtype=bool)
            acts = np.zeros((n, 3), dtype=np.float32)
            td, done = pe.step(acts, done)
            assert td["image"].shape == (n, 64, 64, 3) and td["image"].dtype == np.uint8
            assert td["reward"].shape == (n, 1) and td["is_first"].shape == (n, 1)
            assert np.all(td["is_first"])
            acts = np.full((n, 3), 0.2, dtype=np.float32)
            td, done = pe.step(acts, done)
            assert not np.any(td["is_first"])
        finally:
            pe.close()
        print(f"  ParallelEnv (env_num={n}, spawn)              OK")


def test_trainer_integration():
    # 1) Discrete vision (Atari/Crafter/MemoryMaze style)
    with tempfile.TemporaryDirectory() as tmp:
        raw_tr = mx_envs.wrappers.Dtype(mx_envs.wrappers.TimeLimit(mx_envs.wrappers.OneHotAction(_TinyDiscEnv(0)), 25))
        raw_ev = mx_envs.wrappers.Dtype(mx_envs.wrappers.TimeLimit(mx_envs.wrappers.OneHotAction(_TinyDiscEnv(1)), 25))
        tr = mx_envs.wrap_for_trainer(raw_tr)
        ev = mx_envs.wrap_for_trainer(raw_ev)
        cfg = configs.make_config("size12M", deter=64, hidden=32, stoch=4, discrete=4, depth=4, units=32, mults=(1, 2, 2, 2), blocks=4, imag_horizon=3)
        agent = dreamer.Dreamer(cfg, tr.observation_space, tr.action_space)
        assert agent.act_discrete is True
        buf = SSDReplayBuffer(Path(tmp) / "buf", batch_size=2, batch_length=8, as_mlx=True)
        res = OnlineTrainer(tr, ev, buf, JSONLLogger(tmp), tmp, steps=55, train_ratio=32.0, log_every=50, eval_every=50, eval_episodes=1, checkpoint_every=55).run(agent)
        assert res["update_count"] > 0
        print(f"  Discrete OneHot vision E2E (upd={res['update_count']})        OK")

    # 2) Proprio only (dmc_proprio style, skip_image=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_tr = mx_envs.wrappers.Dtype(mx_envs.wrappers.TimeLimit(mx_envs.wrappers.NormalizeActions(_TinyProprioEnv(0)), 25))
        raw_ev = mx_envs.wrappers.Dtype(mx_envs.wrappers.TimeLimit(mx_envs.wrappers.NormalizeActions(_TinyProprioEnv(1)), 25))
        tr = mx_envs.wrap_for_trainer(raw_tr, skip_image=True)
        ev = mx_envs.wrap_for_trainer(raw_ev, skip_image=True)
        spaces = {k: v for k, v in tr.observation_space.spaces.items() if k != "image"}
        cfg = configs.make_config("size12M", deter=64, hidden=32, stoch=4, discrete=4, depth=4, units=32, mults=(1, 2, 2, 2), blocks=4, imag_horizon=3, cnn_keys="$^", mlp_keys=".*")
        agent = dreamer.Dreamer(cfg, SimpleNamespace(spaces=spaces), tr.action_space)
        buf = SSDReplayBuffer(Path(tmp) / "buf", batch_size=2, batch_length=8, as_mlx=True)
        res = OnlineTrainer(tr, ev, buf, JSONLLogger(tmp), tmp, steps=55, train_ratio=32.0, log_every=50, eval_every=50, eval_episodes=1, checkpoint_every=55).run(agent)
        assert res["update_count"] > 0
        print(f"  Proprio (dmc_proprio) E2E (upd={res['update_count']})         OK")

    # 3) Continuous vision + log_success (MetaWorld style)
    with tempfile.TemporaryDirectory() as tmp:
        raw_tr = mx_envs.wrappers.Dtype(mx_envs.wrappers.TimeLimit(mx_envs.wrappers.NormalizeActions(_TinyContEnv(0)), 30))
        raw_ev = mx_envs.wrappers.Dtype(mx_envs.wrappers.TimeLimit(mx_envs.wrappers.NormalizeActions(_TinyContEnv(1)), 30))
        tr = mx_envs.wrap_for_trainer(raw_tr)
        ev = mx_envs.wrap_for_trainer(raw_ev)
        cfg = configs.make_config("size12M", deter=64, hidden=32, stoch=4, discrete=4, depth=4, units=32, mults=(1, 2, 2, 2), blocks=4, imag_horizon=3)
        agent = dreamer.Dreamer(cfg, tr.observation_space, tr.action_space)
        buf = SSDReplayBuffer(Path(tmp) / "buf", batch_size=2, batch_length=8, as_mlx=True)
        res = OnlineTrainer(tr, ev, buf, JSONLLogger(tmp), tmp, steps=55, train_ratio=32.0, log_every=50, eval_every=50, eval_episodes=1, checkpoint_every=55).run(agent)
        assert res["update_count"] > 0
        print(f"  Continuous + log_success E2E (upd={res['update_count']})      OK")


def test_optional_installed_envs():
    checks = [
        ("dm_control", "dmc_vision"),
        ("ale_py", "atari100k"),
        ("crafter", "crafter"),
        ("metaworld", "metaworld"),
        ("memory_maze", "memorymaze"),
    ]
    for pkg, env_name in checks:
        try:
            __import__(pkg)
        except ImportError:
            print(f"  [optional] {env_name:<12} skipped ({pkg} not installed)")
            continue
        ecfg = configs.make_env_config(env_name, seed=0)
        e = mx_envs.make_env(ecfg, idx=0)
        try:
            obs = e.reset()
            act = e.action_space.sample() if not getattr(e.action_space, "discrete", False) else e._sample_action()
            obs, r, d, _ = e.step(act)
            print(f"  [optional] {env_name:<12} LIVE SMOKE OK (obs keys={sorted(obs.keys())})")
        finally:
            if hasattr(e, "close"):
                e.close()


def test_env_configs_and_isaaclab_guard():
    assert set(configs.ENV_CONFIGS) == {"dmc_vision", "dmc_proprio", "atari100k", "crafter", "metaworld", "memorymaze"}
    try:
        mx_envs.make_env(SimpleNamespace(task="isaaclab_Isaac-Cartpole-Direct-v0"))
        raise AssertionError("Expected NotImplementedError for isaaclab")
    except NotImplementedError:
        pass
    print("  ENV_CONFIGS & isaaclab CUDA guard           OK")


def main():
    t0 = time.perf_counter()
    print("=" * 76)
    print("R2-Dreamer Environment Integration Tests")
    print("=" * 76)
    test_env_configs_and_isaaclab_guard()
    test_wrappers_parity()
    test_parallel_env()
    test_trainer_integration()
    test_optional_installed_envs()
    print("=" * 76)
    print(f"ALL ENV TESTS PASSED! | time = {time.perf_counter() - t0:.2f}s")
    print("=" * 76)


if __name__ == "__main__":
    main()
