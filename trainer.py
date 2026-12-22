"""Online training loop for MLX R2-Dreamer + SSDReplayBuffer (8 GB RAM friendly)."""

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

import tools


class JSONLLogger:
    def __init__(self, logdir: str | Path, filename: str = "metrics.jsonl"):
        self.logdir = Path(logdir)
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.path = self.logdir / filename
        self._scalars: dict[str, float] = {}
        self._last_step: int | None = None
        self._last_time: float | None = None

    def scalar(self, name: str, value) -> None:
        if isinstance(value, mx.array):
            value = float(value.item())
        self._scalars[name] = float(value)

    def _compute_fps(self, step: int) -> float:
        now = time.perf_counter()
        if self._last_step is None or self._last_time is None:
            self._last_step = step
            self._last_time = now
            return 0.0
        dt = max(now - self._last_time, 1e-8)
        ds = step - self._last_step
        self._last_step = step
        self._last_time = now
        return ds / dt

    def write(self, step: int, fps: bool = False) -> None:
        if fps:
            self._scalars["fps/fps"] = self._compute_fps(step)
        record = {"step": int(step), **self._scalars}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        summary = " | ".join(
            f"{k} {v:.4f}" if abs(v) < 10.0 else f"{k} {v:.1f}"
            for k, v in self._scalars.items()
            if k.startswith(("episode/", "train/loss/", "train/opt/loss", "fps/"))
        )
        print(f"[{step:>7}] {summary}")
        self._scalars.clear()


class MetricAccumulator:
    """Host-side interval mean accumulator matching r2dreamer-main/tools.py semantics."""

    def __init__(self):
        self._sums: dict[str, float] = {}
        self._count = 0

    def add(self, metrics: dict) -> None:
        for k, v in metrics.items():
            val = float(v.item()) if isinstance(v, mx.array) else float(v)
            self._sums[k] = self._sums.get(k, 0.0) + val
        self._count += 1

    def mean(self) -> dict[str, float]:
        if self._count == 0:
            return {}
        out = {k: v / self._count for k, v in self._sums.items()}
        self._sums.clear()
        self._count = 0
        return out


def save_checkpoint(agent, ckpt_dir: str | Path, step: int, update_count: int) -> Path:
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    agent.save_weights(str(ckpt_path / "model.safetensors"))
    agent._slow_value.save_weights(str(ckpt_path / "slow_value.safetensors"))

    opt_arrays = {}
    opt_scalars = {}
    for p_key, st in agent._optimizer.state.items():
        opt_scalars[p_key] = {}
        for sk, sv in st.items():
            if isinstance(sv, mx.array):
                opt_arrays[f"{p_key}::{sk}"] = sv
            else:
                opt_scalars[p_key][sk] = sv
    if opt_arrays:
        mx.save_safetensors(str(ckpt_path / "optim_state.safetensors"), opt_arrays)

    mx.eval(agent.return_ema.ema_vals)
    meta = {
        "step": int(step),
        "update_count": int(update_count),
        "sched_step": int(agent._sched_step),
        "slow_value_updates": int(agent._slow_value_updates),
        "ema_vals": np.array(agent.return_ema.ema_vals, dtype=np.float32).tolist(),
        "nf_tensors": int(agent._nf_tensors),
        "nf_skipped": int(agent._nf_skipped),
        "nf_streak": int(agent._nf_streak),
        "optim_scalars": opt_scalars,
    }
    (ckpt_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt_path


def load_checkpoint(agent, ckpt_dir: str | Path) -> tuple[int, int]:
    ckpt_path = Path(ckpt_dir)
    agent.load_weights(str(ckpt_path / "model.safetensors"))
    agent._slow_value.load_weights(str(ckpt_path / "slow_value.safetensors"))
    agent._slow_value.freeze()

    meta = json.loads((ckpt_path / "meta.json").read_text(encoding="utf-8"))
    agent._sched_step = int(meta["sched_step"])
    agent._slow_value_updates = int(meta["slow_value_updates"])
    agent.return_ema.ema_vals = mx.array(meta["ema_vals"], dtype=mx.float32)
    agent._nf_tensors = int(meta.get("nf_tensors", 0))
    agent._nf_skipped = int(meta.get("nf_skipped", 0))
    agent._nf_streak = int(meta.get("nf_streak", 0))

    opt_file = ckpt_path / "optim_state.safetensors"
    agent._optimizer.state = {}
    for p_key, scalars in meta.get("optim_scalars", {}).items():
        agent._optimizer.state[p_key] = dict(scalars)
    if opt_file.exists():
        loaded_opt = mx.load(str(opt_file))
        for full_k, arr in loaded_opt.items():
            p_key, sk = full_k.rsplit("::", 1)
            agent._optimizer.state.setdefault(p_key, {})[sk] = arr

    mx.eval(agent.parameters(), agent._slow_value.parameters(), agent.return_ema.ema_vals)
    return int(meta["step"]), int(meta["update_count"])


class DummyPixelEnv:
    """Minimal learnable 64x64x3 uint8 environment (green agent -> red target).

    Provides an instant zero-dependency smoke/training target on MacBook Neo.
    """

    def __init__(self, size: tuple[int, int] = (64, 64), ep_len: int = 50, action_repeat: int = 1, seed: int = 0):
        self.h, self.w = int(size[0]), int(size[1])
        self.ep_len = int(ep_len)
        self.action_repeat = int(action_repeat)
        self._rng = np.random.default_rng(seed)
        self._pos = np.zeros(2, dtype=np.float32)
        self._goal = np.zeros(2, dtype=np.float32)
        self._t = 0
        self.action_shape = (2,)
        self.action_discrete = False
        self.obs_shapes = {"image": (self.h, self.w, 3)}

    def _render(self) -> np.ndarray:
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        def draw(xy, ch):
            cx = int(np.clip((xy[0] + 1.0) * 0.5 * (self.w - 1), 0, self.w - 1))
            cy = int(np.clip((xy[1] + 1.0) * 0.5 * (self.h - 1), 0, self.h - 1))
            img[max(0, cy - 3):min(self.h, cy + 4), max(0, cx - 3):min(self.w, cx + 4), ch] = 255
        draw(self._goal, 0)
        draw(self._pos, 1)
        return img

    def reset(self) -> dict[str, np.ndarray]:
        self._pos = self._rng.uniform(-0.8, 0.8, size=(2,)).astype(np.float32)
        self._goal = self._rng.uniform(-0.8, 0.8, size=(2,)).astype(np.float32)
        self._t = 0
        return {"image": self._render()}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        total_rew = 0.0
        truncated = False
        for _ in range(self.action_repeat):
            self._pos = np.clip(self._pos + 0.15 * act, -1.0, 1.0)
            dist = float(np.linalg.norm(self._pos - self._goal))
            total_rew += 1.0 - dist
            self._t += 1
            if self._t >= self.ep_len:
                truncated = True
                break
        return {"image": self._render()}, total_rew, False, truncated


class OnlineTrainer:
    def __init__(
        self,
        train_env,
        eval_env,
        replay_buffer,
        logger: JSONLLogger,
        logdir: str | Path,
        steps: int = 10_000,
        pretrain: int = 0,
        train_ratio: float = 64.0,
        action_repeat: int = 1,
        log_every: int = 500,
        eval_every: int = 1000,
        eval_episodes: int = 3,
        checkpoint_every: int = 2000,
        seed: int = 0,
    ):
        self.train_env = train_env
        self.eval_env = eval_env
        self.replay_buffer = replay_buffer
        self.logger = logger
        self.logdir = Path(logdir)
        self.steps = int(steps)
        self.pretrain = int(pretrain)
        self.action_repeat = int(action_repeat)
        self.eval_episodes = int(eval_episodes)
        self.frame_stack = int(replay_buffer.frame_stack)
        self._min_buffer_steps = int(replay_buffer.batch_length) + 1
        batch_steps = int(replay_buffer.batch_size * replay_buffer.batch_length)
        self._updates_needed = tools.Every(batch_steps / float(train_ratio) * self.action_repeat)
        self._should_pretrain = tools.Once()
        self._should_log = tools.Every(log_every)
        self._should_eval = tools.Every(eval_every)
        self._should_ckpt = tools.Every(checkpoint_every)
        self._rng_key = mx.random.key(seed)

    def _next_key(self) -> mx.array:
        k, self._rng_key = mx.random.split(self._rng_key)
        return k

    def _stack_image(self, curr_img: np.ndarray, prev_img: np.ndarray | None, is_first: bool) -> np.ndarray:
        if self.frame_stack == 1:
            return curr_img
        if is_first or prev_img is None:
            prev_img = curr_img
        return np.concatenate([prev_img, curr_img], axis=-1)

    def _to_agent_obs(self, raw_obs: dict, prev_img: np.ndarray | None, is_first: bool) -> dict:
        out = {}
        for k, v in raw_obs.items():
            if k == "image":
                stacked = self._stack_image(v, prev_img, is_first)
                out[k] = mx.array(stacked[None])
            else:
                out[k] = mx.array(np.asarray(v, dtype=np.float32)[None])
        out["is_first"] = mx.array([[bool(is_first)]], dtype=mx.bool_)
        return out

    def _make_buffer_step(self, raw_obs: dict, action: np.ndarray, reward: float, is_first: bool, is_last: bool, is_terminal: bool, agent_state: dict) -> dict:
        step = {}
        for k, v in raw_obs.items():
            if k == "image":
                step[k] = np.asarray(v, dtype=np.uint8)
            else:
                step[k] = np.asarray(v, dtype=np.float32)
        step["action"] = np.asarray(action, dtype=np.float32)
        step["reward"] = np.array([reward], dtype=np.float32)
        step["is_first"] = np.array([bool(is_first)], dtype=bool)
        step["is_last"] = np.array([bool(is_last)], dtype=bool)
        step["is_terminal"] = np.array([bool(is_terminal)], dtype=bool)
        step["stoch"] = np.array(agent_state["stoch"][0], dtype=np.float32)
        step["deter"] = np.array(agent_state["deter"][0], dtype=np.float32)
        return step

    def eval(self, agent, train_step: int) -> dict[str, float]:
        if self.eval_env is None or self.eval_episodes <= 0:
            return {}
        scores = []
        lengths = []
        for _ in range(self.eval_episodes):
            raw_obs = self.eval_env.reset()
            prev_img = raw_obs.get("image")
            state = agent.get_initial_state(1)
            obs_mx = self._to_agent_obs(raw_obs, prev_img, is_first=True)
            act_mx, state = agent.act(obs_mx, state, eval=True, key=self._next_key())
            mx.eval(act_mx, state)
            ep_ret = 0.0
            ep_len = 0
            done = False
            while not done:
                act_np = np.array(act_mx[0], dtype=np.float32)
                raw_obs, rew, term, trunc = self.eval_env.step(act_np)
                ep_ret += float(rew)
                ep_len += 1
                done = bool(term or trunc)
                if not done:
                    obs_mx = self._to_agent_obs(raw_obs, prev_img, is_first=False)
                    prev_img = raw_obs.get("image")
                    act_mx, state = agent.act(obs_mx, state, eval=True, key=self._next_key())
                    mx.eval(act_mx, state)
            scores.append(ep_ret)
            lengths.append(ep_len)
        mean_score = float(np.mean(scores))
        mean_len = float(np.mean(lengths))
        self.logger.scalar("episode/eval_score", mean_score)
        self.logger.scalar("episode/eval_length", mean_len)
        self.logger.write(train_step)
        return {"eval_score": mean_score, "eval_length": mean_len}

    def run(self, agent, start_step: int = 0, start_update_count: int = 0) -> dict:
        step = int(start_step)
        update_count = int(start_update_count)
        train_metrics = MetricAccumulator()
        ckpt_dir = self.logdir / "checkpoint"

        raw_obs = self.train_env.reset()
        prev_img = raw_obs.get("image")
        is_first = True
        agent_state = agent.get_initial_state(1)
        ep_ret = 0.0
        ep_len = 0

        # Push initial reset observation
        obs_mx = self._to_agent_obs(raw_obs, prev_img, is_first=True)
        act_mx, agent_state = agent.act(obs_mx, agent_state, eval=False, key=self._next_key())
        mx.eval(act_mx, agent_state)
        act_np = np.array(act_mx[0], dtype=np.float32)
        self.replay_buffer.add_step(
            self._make_buffer_step(raw_obs, act_np, 0.0, True, False, False, agent_state)
        )
        prev_img = raw_obs.get("image")
        is_first = False

        while step < self.steps:
            if self._should_eval(step):
                self.eval(agent, step)

            raw_obs, rew, term, trunc = self.train_env.step(act_np)
            done = bool(term or trunc)
            step += self.action_repeat
            ep_ret += float(rew)
            ep_len += 1

            obs_mx = self._to_agent_obs(raw_obs, prev_img, is_first=False)
            act_mx, agent_state = agent.act(obs_mx, agent_state, eval=False, key=self._next_key())
            mx.eval(act_mx, agent_state)
            next_act_np = np.array(act_mx[0], dtype=np.float32)
            stored_act = np.zeros_like(next_act_np) if done else next_act_np
            self.replay_buffer.add_step(
                self._make_buffer_step(raw_obs, stored_act, float(rew), False, done, bool(term), agent_state)
            )
            prev_img = raw_obs.get("image")
            act_np = next_act_np

            if done:
                self.logger.scalar("episode/score", ep_ret)
                self.logger.scalar("episode/length", ep_len)
                self.logger.write(step)
                ep_ret = 0.0
                ep_len = 0

                # Reset env & push t=0 of new episode immediately
                raw_obs = self.train_env.reset()
                prev_img = raw_obs.get("image")
                agent_state = agent.get_initial_state(1)
                obs_mx = self._to_agent_obs(raw_obs, prev_img, is_first=True)
                act_mx, agent_state = agent.act(obs_mx, agent_state, eval=False, key=self._next_key())
                mx.eval(act_mx, agent_state)
                act_np = np.array(act_mx[0], dtype=np.float32)
                self.replay_buffer.add_step(
                    self._make_buffer_step(raw_obs, act_np, 0.0, True, False, False, agent_state)
                )
                prev_img = raw_obs.get("image")

            # Model updates once at least one full episode (>= batch_length + 1) is on SSD
            if self.replay_buffer.count() >= self._min_buffer_steps and self.replay_buffer.num_episodes > 0:
                if self._should_pretrain():
                    n_updates = self.pretrain
                else:
                    n_updates = self._updates_needed(step)
                for _ in range(n_updates):
                    mets = agent.train_step(self.replay_buffer, key=self._next_key())
                    train_metrics.add(mets)
                update_count += n_updates

                if self._should_log(step) and train_metrics._count > 0:
                    for k, v in train_metrics.mean().items():
                        self.logger.scalar(f"train/{k}", v)
                    self.logger.scalar("train/opt/updates", update_count)
                    self.logger.write(step, fps=True)

            if self._should_ckpt(step):
                save_checkpoint(agent, ckpt_dir, step, update_count)

        save_checkpoint(agent, ckpt_dir, step, update_count)
        return {"step": step, "update_count": update_count, "checkpoint": str(ckpt_dir)}
