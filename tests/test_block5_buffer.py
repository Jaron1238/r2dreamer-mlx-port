"""Block 5 tests: SSDReplayBuffer (50 episodes, 20 batches, boundary continuity, RAM < 200 MB)."""

import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

PORT_DIR = Path(__file__).resolve().parent.parent
if str(PORT_DIR) not in sys.path:
    sys.path.insert(0, str(PORT_DIR))

from buffer import SSDReplayBuffer
import configs as mx_configs
import dreamer as mx_dreamer


def _make_episode(ep_id: int, ep_len: int, act_dim: int, stoch_shape, deter_dim: int):
    t_idx = np.arange(ep_len, dtype=np.int32)
    img = np.zeros((ep_len, 64, 64, 3), dtype=np.uint8)
    img[:, 0, 0, 0] = np.uint8(ep_id % 256)
    img[:, 0, 0, 1] = np.uint8(t_idx % 256)
    img[:, 0, 0, 2] = np.uint8(123)

    action = np.zeros((ep_len, act_dim), dtype=np.float32)
    action[:, 0] = float(ep_id)
    action[:, 1] = t_idx.astype(np.float32)

    reward = (ep_id * 1000.0 + t_idx.astype(np.float32))[:, None]
    is_first = np.zeros((ep_len, 1), dtype=bool)
    is_first[0, 0] = True
    is_last = np.zeros((ep_len, 1), dtype=bool)
    is_last[-1, 0] = True
    is_terminal = np.zeros((ep_len, 1), dtype=bool)
    if ep_id % 2 == 1:
        is_terminal[-1, 0] = True

    stoch = np.zeros((ep_len, *stoch_shape), dtype=np.float32)
    stoch[:, 0, 0] = ep_id * 1000.0 + t_idx.astype(np.float32)
    deter = np.zeros((ep_len, deter_dim), dtype=np.float32)
    deter[:, 0] = ep_id * 1000.0 + t_idx.astype(np.float32)

    return {
        "image": img,
        "action": action,
        "reward": reward,
        "is_first": is_first,
        "is_last": is_last,
        "is_terminal": is_terminal,
        "stoch": stoch,
        "deter": deter,
    }


def _verify_buffer(frame_stack: int, batch_size: int, batch_length: int):
    num_eps = 50
    ep_len = 64
    act_dim = 3
    stoch_shape = (32, 16)
    deter_dim = 2048

    tracemalloc.start()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        buf = SSDReplayBuffer(
            directory=tmp,
            batch_size=batch_size,
            batch_length=batch_length,
            max_size=100_000,
            max_cached_episodes=2,
            frame_stack=frame_stack,
            seed=7,
            as_mlx=False,
        )
        for ep_id in range(num_eps):
            ep = _make_episode(ep_id, ep_len, act_dim, stoch_shape, deter_dim)
            buf.add_episode(ep)
            del ep

        assert buf.num_episodes == num_eps
        assert buf.count() == num_eps * ep_len

        exp_ch = 3 * frame_stack
        for _ in range(20):
            data, indices, (init_s, init_d) = buf.sample()
            assert buf.cache_len <= 2, f"Cache exceeded max 2 entries: {buf.cache_len}"
            assert data["image"].dtype == np.uint8
            assert data["image"].shape == (batch_size, batch_length, 64, 64, exp_ch)
            assert data["action"].dtype == np.float32
            assert data["action"].shape == (batch_size, batch_length, act_dim)
            assert data["reward"].dtype == np.float32
            assert data["reward"].shape == (batch_size, batch_length, 1)
            assert data["is_first"].dtype == bool
            assert data["is_terminal"].dtype == bool

            for b in range(batch_size):
                ep_id, start = indices[b]
                assert init_s[b, 0, 0] == ep_id * 1000.0 + start
                assert init_d[b, 0] == ep_id * 1000.0 + start
                for t in range(batch_length):
                    obs_t = start + 1 + t
                    assert int(data["image"][b, t, 0, 0, -3]) == ep_id
                    assert int(data["image"][b, t, 0, 0, -2]) == obs_t
                    assert int(data["image"][b, t, 0, 0, -1]) == 123
                    if frame_stack == 2:
                        assert int(data["image"][b, t, 0, 0, 0]) == ep_id
                        assert int(data["image"][b, t, 0, 0, 1]) == obs_t - 1
                    assert data["action"][b, t, 0] == float(ep_id)
                    assert data["action"][b, t, 1] == float(obs_t - 1)
                    assert data["reward"][b, t, 0] == ep_id * 1000.0 + obs_t
                    assert not bool(data["is_first"][b, t, 0])
                    if t < batch_length - 1:
                        assert not bool(data["is_terminal"][b, t, 0])
                    else:
                        expected_term = (ep_id % 2 == 1) and (obs_t == ep_len - 1)
                        assert bool(data["is_terminal"][b, t, 0]) == expected_term

        buf_full = SSDReplayBuffer(
            directory=Path(tmp) / "full", batch_size=2, batch_length=63,
            max_cached_episodes=2, frame_stack=frame_stack, seed=1
        )
        buf_full.add_episode(_make_episode(1, ep_len, act_dim, stoch_shape, deter_dim))
        d_f, _, _ = buf_full.sample()
        assert bool(d_f["is_terminal"][0, -1, 0]) is True
        assert bool(np.any(d_f["is_terminal"][0, :-1, 0])) is False

        if frame_stack == 1:
            buf_mlx = SSDReplayBuffer(
                directory=tmp, batch_size=2, batch_length=4,
                max_cached_episodes=2, frame_stack=1, seed=3, as_mlx=True
            )
            buf_mlx.add_episode(_make_episode(0, 8, act_dim, stoch_shape, deter_dim))
            obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3))})
            act_space = SimpleNamespace(shape=(act_dim,))
            agent = mx_dreamer.Dreamer(mx_configs.make_config("size12M"), obs_space, act_space)
            mets = agent.train_step(buf_mlx, key=mx.random.key(0))
            assert np.isfinite(float(mets["opt/loss"].item()))

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dt = time.perf_counter() - t0
    peak_mb = peak_bytes / (1024 * 1024)
    print(f"  frame_stack={frame_stack}: 50 eps + 20 batches OK | peak_tracemalloc={peak_mb:.2f} MB | time={dt:.2f}s")
    assert peak_mb < 200.0, f"Peak RAM {peak_mb:.2f} MB >= 200 MB!"


def main():
    print("=" * 72)
    print("Block 5 Tests: SSDReplayBuffer (pure NumPy + SSD mmap, < 200 MB RAM)")
    print("=" * 72)
    _verify_buffer(frame_stack=1, batch_size=4, batch_length=16)
    _verify_buffer(frame_stack=2, batch_size=4, batch_length=16)
    print("\n" + "=" * 72)
    print("ALL BLOCK 5 TESTS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
