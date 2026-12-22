"""End-to-end test for OnlineTrainer, SSDReplayBuffer, eval(), and checkpoint roundtrip."""

import json
import resource
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

PORT_DIR = Path(__file__).resolve().parent.parent
if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))

from buffer import SSDReplayBuffer
import configs
import dreamer
from trainer import DummyPixelEnv, JSONLLogger, OnlineTrainer, load_checkpoint, save_checkpoint


def _run_e2e(frame_stack: int, steps: int):
    mx.random.seed(0)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        logdir = Path(tmp)
        train_env = DummyPixelEnv(ep_len=50, seed=0)
        eval_env = DummyPixelEnv(ep_len=50, seed=100)
        obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3 * frame_stack))})
        act_space = SimpleNamespace(shape=train_env.action_shape)
        cfg = configs.make_config("size12M", imag_horizon=5)
        agent = dreamer.Dreamer(cfg, obs_space, act_space)

        buf = SSDReplayBuffer(
            directory=logdir / "buffer",
            batch_size=4,
            batch_length=16,
            max_size=10_000,
            max_cached_episodes=2,
            frame_stack=frame_stack,
            seed=0,
            as_mlx=True,
        )
        logger = JSONLLogger(logdir)
        trainer = OnlineTrainer(
            train_env=train_env,
            eval_env=eval_env,
            replay_buffer=buf,
            logger=logger,
            logdir=logdir,
            steps=steps,
            pretrain=2,
            train_ratio=64.0,
            log_every=100,
            eval_every=120,
            eval_episodes=2,
            checkpoint_every=150,
            seed=0,
        )
        res = trainer.run(agent)
        assert res["step"] == steps
        assert res["update_count"] > 0, "Expected at least 1 training update!"
        assert buf.cache_len <= 2

        # Verify metrics.jsonl contains finite train + eval entries
        lines = [json.loads(ln) for ln in (logdir / "metrics.jsonl").read_text().splitlines() if ln.strip()]
        has_train = any("train/opt/loss" in r for r in lines)
        has_eval = any("episode/eval_score" in r for r in lines)
        assert has_train and has_eval, f"Missing expected logs: has_train={has_train}, has_eval={has_eval}"
        for r in lines:
            for k, v in r.items():
                assert np.isfinite(v), f"Non-finite metric {k}={v}"

        # Exact bit-for-bit checkpoint roundtrip check
        ckpt_dir = Path(res["checkpoint"])
        agent2 = dreamer.Dreamer(configs.make_config("size12M", imag_horizon=5), obs_space, act_space)
        s_step, s_upd = load_checkpoint(agent2, ckpt_dir)
        assert s_step == res["step"] and s_upd == res["update_count"]

        max_d = 0.0
        for (_, a), (_, b) in zip(tree_flatten(agent.parameters()), tree_flatten(agent2.parameters())):
            max_d = max(max_d, float(np.max(np.abs(np.array(a) - np.array(b)))))
        for (_, a), (_, b) in zip(tree_flatten(agent._slow_value.parameters()), tree_flatten(agent2._slow_value.parameters())):
            max_d = max(max_d, float(np.max(np.abs(np.array(a) - np.array(b)))))
        max_d = max(max_d, float(np.max(np.abs(np.array(agent.return_ema.ema_vals) - np.array(agent2.return_ema.ema_vals)))))
        assert agent._sched_step == agent2._sched_step
        assert agent._slow_value_updates == agent2._slow_value_updates
        for pk, st in agent._optimizer.state.items():
            st2 = agent2._optimizer.state[pk]
            for sk, sv in st.items():
                if isinstance(sv, mx.array):
                    max_d = max(max_d, float(np.max(np.abs(np.array(sv) - np.array(st2[sk])))))
                else:
                    assert sv == st2[sk]
        assert max_d == 0.0, f"Checkpoint roundtrip diff = {max_d}"

    dt = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    mpk_mb = (mx.get_peak_memory() / (1024 * 1024)) if hasattr(mx, "get_peak_memory") else 0.0
    print(
        f"  [frame_stack={frame_stack}] OK | steps={steps}, updates={res['update_count']} | "
        f"ckpt_diff={max_d:.1e} | RSS={rss_mb:.1f} MB | MetalPk={mpk_mb:.1f} MB | time={dt:.2f}s"
    )


def main():
    print("=" * 76)
    print("Trainer End-to-End Tests (DummyPixelEnv + SSDReplayBuffer + Checkpointing)")
    print("=" * 76)
    _run_e2e(frame_stack=1, steps=250)
    _run_e2e(frame_stack=2, steps=150)
    print("=" * 76)
    print("ALL TRAINER E2E TESTS PASSED!")
    print("=" * 76)


if __name__ == "__main__":
    main()
