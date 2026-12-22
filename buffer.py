"""SSD-backed Replay Buffer for 8 GB Unified Memory (pure NumPy + SSD mmap).

Stores each episode as uncompressed .npy files on disk so slices can be read via
np.load(..., mmap_mode="r") without loading full episodes into RAM. Keeps a
bounded FIFO/LRU in-RAM cache list (default max 2 episode windows of length
batch_length + 1). No PyTorch / torchrl dependency.
"""

from pathlib import Path
import shutil

import numpy as np


class SSDReplayBuffer:
    def __init__(
        self,
        directory: str | Path,
        batch_size: int = 16,
        batch_length: int = 64,
        max_size: int = 500_000,
        max_cached_episodes: int = 2,
        frame_stack: int = 1,
        update_latents: bool = False,
        seed: int = 0,
        as_mlx: bool = False,
    ):
        assert frame_stack in (1, 2), f"frame_stack must be 1 or 2, got {frame_stack}"
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.batch_size = int(batch_size)
        self.batch_length = int(batch_length)
        self.max_size = int(max_size)
        self.max_cached_episodes = int(max_cached_episodes)
        self.frame_stack = int(frame_stack)
        self.update_latents = bool(update_latents)
        self.as_mlx = bool(as_mlx)
        self._rng = np.random.default_rng(seed)

        self._episodes: list[dict] = []
        self._next_ep_id = 0
        self._total_steps = 0
        self._pending: dict[str, list] = {}
        self._cache: list[tuple[tuple[int, int], dict[str, np.ndarray]]] = []

    def count(self) -> int:
        return self._total_steps

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def cache_len(self) -> int:
        return len(self._cache)

    def _evict_if_needed(self) -> None:
        while self._total_steps > self.max_size and self._episodes:
            oldest = self._episodes.pop(0)
            self._total_steps -= oldest["length"]
            self._cache = [(k, v) for k, v in self._cache if k[0] != oldest["id"]]
            shutil.rmtree(oldest["path"], ignore_errors=True)

    def add_episode(self, episode: dict[str, np.ndarray]) -> int:
        ep_len = int(episode["action"].shape[0])
        if ep_len < self.batch_length + 1:
            raise ValueError(f"Episode length {ep_len} < batch_length + 1 ({self.batch_length + 1}).")

        ep_id = self._next_ep_id
        self._next_ep_id += 1
        ep_dir = self.directory / f"ep_{ep_id:06d}"
        ep_dir.mkdir(parents=True, exist_ok=True)

        saved_keys = []
        for k, v in episode.items():
            arr = np.asarray(v)
            if k == "image":
                arr = arr.astype(np.uint8, copy=False)
            elif k in ("is_first", "is_last", "is_terminal"):
                arr = arr.astype(bool, copy=False)
            else:
                arr = arr.astype(np.float32, copy=False)
            if arr.shape[0] != ep_len:
                raise ValueError(f"Key {k!r} length {arr.shape[0]} != episode length {ep_len}")
            np.save(ep_dir / f"{k}.npy", arr, allow_pickle=False)
            saved_keys.append(k)

        self._episodes.append({"id": ep_id, "path": ep_dir, "length": ep_len, "keys": tuple(saved_keys)})
        self._total_steps += ep_len
        self._evict_if_needed()
        return ep_id

    def add_step(self, step_data: dict[str, np.ndarray]) -> int | None:
        for k, v in step_data.items():
            self._pending.setdefault(k, []).append(np.asarray(v).copy())
        is_last = bool(np.asarray(step_data["is_last"]).reshape(-1)[0])
        if is_last:
            ep = {k: np.stack(vs, axis=0) for k, vs in self._pending.items()}
            self._pending.clear()
            if ep["action"].shape[0] >= self.batch_length + 1:
                return self.add_episode(ep)
        return None

    def _read_window(self, ep_meta: dict, start: int) -> dict[str, np.ndarray]:
        win_len = self.batch_length + 1
        cache_key = (ep_meta["id"], start)
        for idx, (k, win) in enumerate(self._cache):
            if k == cache_key:
                self._cache.append(self._cache.pop(idx))
                return win

        ep_dir = ep_meta["path"]
        end = start + win_len
        win: dict[str, np.ndarray] = {}
        for key in ep_meta["keys"]:
            mm = np.load(ep_dir / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            if key == "image" and self.frame_stack == 2:
                curr = np.array(mm[start:end], dtype=np.uint8, copy=True)
                prev_indices = np.maximum(np.arange(start, end) - 1, 0)
                prev = np.array(mm[prev_indices], dtype=np.uint8, copy=True)
                if "is_first" in ep_meta["keys"]:
                    is_first_mm = np.load(ep_dir / "is_first.npy", mmap_mode="r", allow_pickle=False)
                    first_mask = np.asarray(is_first_mm[start:end], dtype=bool).reshape(-1)
                    if np.any(first_mask):
                        prev[first_mask] = curr[first_mask]
                win[key] = np.concatenate([prev, curr], axis=-1)
            else:
                target_dtype = np.uint8 if key == "image" else (bool if key in ("is_first", "is_last", "is_terminal") else np.float32)
                win[key] = np.array(mm[start:end], dtype=target_dtype, copy=True)

        self._cache.append((cache_key, win))
        while len(self._cache) > self.max_cached_episodes:
            self._cache.pop(0)
        return win

    def sample(self):
        if not self._episodes:
            raise RuntimeError("Cannot sample from empty SSDReplayBuffer.")

        win_len = self.batch_length + 1
        ep_choices = self._rng.integers(0, len(self._episodes), size=self.batch_size)
        windows = []
        indices = []
        for ep_idx in ep_choices:
            ep_meta = self._episodes[int(ep_idx)]
            max_start = ep_meta["length"] - win_len
            start = int(self._rng.integers(0, max_start + 1)) if max_start > 0 else 0
            windows.append(self._read_window(ep_meta, start))
            indices.append((ep_meta["id"], start))

        keys = windows[0].keys()
        data: dict[str, np.ndarray] = {}
        for k in keys:
            if k in ("stoch", "deter"):
                continue
            if k == "action":
                data[k] = np.stack([w[k][:-1] for w in windows], axis=0).astype(np.float32, copy=False)
            elif k == "image":
                data[k] = np.stack([w[k][1:] for w in windows], axis=0).astype(np.uint8, copy=False)
            elif k in ("is_first", "is_last", "is_terminal"):
                data[k] = np.stack([w[k][1:] for w in windows], axis=0).astype(bool, copy=False)
            else:
                data[k] = np.stack([w[k][1:] for w in windows], axis=0).astype(np.float32, copy=False)

        init_stoch = np.stack([w["stoch"][0] for w in windows], axis=0).astype(np.float32, copy=False)
        init_deter = np.stack([w["deter"][0] for w in windows], axis=0).astype(np.float32, copy=False)
        initial = (init_stoch, init_deter)

        if self.as_mlx:
            import mlx.core as mx
            data = {k: mx.array(v) for k, v in data.items()}
            initial = (mx.array(init_stoch), mx.array(init_deter))

        return data, indices, initial

    def update(self, index, stoch, deter) -> None:
        if not self.update_latents:
            return
        stoch_np = np.asarray(stoch, dtype=np.float32)
        deter_np = np.asarray(deter, dtype=np.float32)
        ep_map = {e["id"]: e for e in self._episodes}
        for b, (ep_id, start) in enumerate(index):
            ep_meta = ep_map.get(ep_id)
            if ep_meta is None:
                continue
            for key, arr in (("stoch", stoch_np[b]), ("deter", deter_np[b])):
                fpath = ep_meta["path"] / f"{key}.npy"
                mm = np.load(fpath, mmap_mode="r+", allow_pickle=False)
                mm[start + 1 : start + 1 + self.batch_length] = arr
                mm.flush()
