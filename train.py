"""CLI entrypoint for training MLX R2-Dreamer with official base configs & r2dreamer envs."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from buffer import SSDReplayBuffer
import configs
import dreamer
import envs as r2envs
from trainer import DummyPixelEnv, JSONLLogger, OnlineTrainer, load_checkpoint


class GymPixelAdapter:
    """Thin optional wrapper around any standard Gymnasium rgb_array environment (64x64x3)."""

    def __init__(self, env_id: str, size=(64, 64), action_repeat: int = 2, time_limit: int = 1000, seed: int = 0):
        import gymnasium as gym
        from PIL import Image

        self._Image = Image
        self._env = gym.make(env_id, render_mode="rgb_array")
        self._size = tuple(size)
        self._action_repeat = int(action_repeat)
        self._time_limit = int(time_limit)
        self._seed = int(seed)
        self._steps = 0

        space = self._env.action_space
        self.observation_space = gym.spaces.Dict({"image": gym.spaces.Box(0, 255, (*self._size, 3), dtype=np.uint8)})
        if hasattr(space, "n"):
            act_space = gym.spaces.Box(low=0, high=1, shape=(int(space.n),), dtype=np.float32)
            act_space.discrete = True
            self.action_space = act_space
            self.action_discrete = True
            self.action_shape = (int(space.n),)
            self._low = None
            self._high = None
        else:
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=tuple(int(d) for d in space.shape), dtype=np.float32)
            self.action_discrete = False
            self.action_shape = tuple(int(d) for d in space.shape)
            self._low = np.asarray(space.low, dtype=np.float32)
            self._high = np.asarray(space.high, dtype=np.float32)
        self.obs_shapes = {"image": (*self._size, 3)}

    def _render(self) -> np.ndarray:
        frame = self._env.render()
        if frame.shape[:2] != self._size:
            frame = np.asarray(self._Image.fromarray(frame).resize((self._size[1], self._size[0]), self._Image.BILINEAR))
        return frame.astype(np.uint8, copy=False)

    def reset(self) -> dict[str, np.ndarray]:
        self._env.reset(seed=self._seed)
        self._seed += 1
        self._steps = 0
        return {"image": self._render()}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool]:
        if self.action_discrete:
            env_act = int(np.argmax(action))
        else:
            act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
            finite = np.isfinite(self._low) & np.isfinite(self._high)
            env_act = np.where(finite, (act + 1.0) * 0.5 * (self._high - self._low) + self._low, act)
        total_rew = 0.0
        term = False
        trunc = False
        for _ in range(self._action_repeat):
            _, rew, term, trunc, _ = self._env.step(env_act)
            total_rew += float(rew)
            self._steps += 1
            if term or trunc or self._steps >= self._time_limit:
                trunc = trunc or (self._steps >= self._time_limit and not term)
                break
        return {"image": self._render()}, total_rew, bool(term), bool(trunc)

    def close(self):
        self._env.close()


def main():
    parser = argparse.ArgumentParser(description="Train MLX R2-Dreamer (official base configs & envs)")
    parser.add_argument("--model", type=str, default="size12M", choices=list(configs.MODEL_SIZES))
    parser.add_argument(
        "--env",
        type=str,
        default="dummy",
        help=f"'dummy', 'gym:<EnvID>', or one of {list(configs.ENV_CONFIGS)}",
    )
    parser.add_argument("--task", type=str, default=None, help="Override preset task (e.g. dmc_walker_walk, atari_pong)")
    parser.add_argument("--logdir", type=str, default="./runs/r2dreamer_size12M")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--ep-len", type=int, default=50, help="Episode length for dummy env")
    parser.add_argument("--action-repeat", type=int, default=None)
    parser.add_argument("--time-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=configs.BASE_TRAIN_CONFIG["batch_size"])
    parser.add_argument("--batch-length", type=int, default=configs.BASE_TRAIN_CONFIG["batch_length"])
    parser.add_argument("--imag-horizon", type=int, default=configs.BASE_TRAIN_CONFIG["imag_horizon"])
    parser.add_argument("--frame-stack", type=int, default=1, choices=[1, 2])
    parser.add_argument("--train-ratio", type=float, default=None)
    parser.add_argument("--pretrain", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--max-buffer-steps", type=int, default=configs.BASE_TRAIN_CONFIG["max_size"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--compile", action="store_true", help="Enable mx.compile for training updates (float32)")
    args = parser.parse_args()

    mx.random.seed(args.seed)
    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    if args.env == "dummy":
        action_repeat = args.action_repeat or 1
        train_ratio = args.train_ratio or 64.0
        steps = args.steps or 2000
        cnn_keys, mlp_keys = "image", "$^"
        train_env = DummyPixelEnv(ep_len=args.ep_len, action_repeat=action_repeat, seed=args.seed)
        eval_env = DummyPixelEnv(ep_len=args.ep_len, action_repeat=action_repeat, seed=args.seed + 1000)
        obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3 * args.frame_stack))})
        act_space = SimpleNamespace(shape=train_env.action_shape)
    elif args.env.startswith("gym:"):
        env_id = args.env.split(":", 1)[1]
        action_repeat = args.action_repeat or configs.BASE_TRAIN_CONFIG["action_repeat"]
        train_ratio = args.train_ratio or configs.BASE_TRAIN_CONFIG["train_ratio"]
        steps = args.steps or 100_000
        time_limit = args.time_limit or 1000
        cnn_keys, mlp_keys = "image", "$^"
        train_env = GymPixelAdapter(env_id, action_repeat=action_repeat, time_limit=time_limit, seed=args.seed)
        eval_env = GymPixelAdapter(env_id, action_repeat=action_repeat, time_limit=time_limit, seed=args.seed + 1000)
        obs_space = SimpleNamespace(spaces={"image": SimpleNamespace(shape=(64, 64, 3 * args.frame_stack))})
        act_space = train_env.action_space
    elif args.env in configs.ENV_CONFIGS:
        env_cfg = configs.make_env_config(
            args.env,
            seed=args.seed,
            task=args.task,
            action_repeat=args.action_repeat,
            time_limit=args.time_limit,
        )
        action_repeat = int(env_cfg.action_repeat)
        train_ratio = float(args.train_ratio if args.train_ratio is not None else env_cfg.train_ratio)
        steps = int(args.steps if args.steps is not None else env_cfg.steps)
        cnn_keys, mlp_keys = env_cfg.cnn_keys, env_cfg.mlp_keys
        skip_image = (cnn_keys == "$^")
        if skip_image and args.frame_stack != 1:
            raise ValueError("frame_stack=2 is only valid for vision envs (cnn_keys != '$^').")

        raw_train = r2envs.make_env(env_cfg, idx=0)
        raw_eval = r2envs.make_env(env_cfg, idx=1000)
        train_env = r2envs.wrap_for_trainer(raw_train, skip_image=skip_image)
        eval_env = r2envs.wrap_for_trainer(raw_eval, skip_image=skip_image)

        spaces = dict(train_env.observation_space.spaces)
        if skip_image:
            spaces.pop("image", None)
        elif args.frame_stack == 2 and "image" in spaces:
            h, w, c = spaces["image"].shape
            spaces["image"] = SimpleNamespace(shape=(h, w, c * 2))
        obs_space = SimpleNamespace(spaces=spaces)
        act_space = train_env.action_space
    else:
        raise ValueError(f"Unknown --env {args.env!r}. Choose 'dummy', 'gym:<EnvID>', or {list(configs.ENV_CONFIGS)}.")

    cfg = configs.make_config(
        args.model,
        imag_horizon=args.imag_horizon,
        cnn_keys=cnn_keys,
        mlp_keys=mlp_keys,
    )
    cfg.compile = bool(args.compile)
    agent = dreamer.Dreamer(cfg, obs_space, act_space)

    start_step, start_updates = 0, 0
    if args.resume:
        start_step, start_updates = load_checkpoint(agent, args.resume)
        print(f"Resumed from {args.resume} at step={start_step}, updates={start_updates}")

    replay_buffer = SSDReplayBuffer(
        directory=logdir / "buffer",
        batch_size=args.batch_size,
        batch_length=args.batch_length,
        max_size=args.max_buffer_steps,
        max_cached_episodes=2,
        frame_stack=args.frame_stack,
        seed=args.seed,
        as_mlx=True,
    )

    logger = JSONLLogger(logdir)
    trainer = OnlineTrainer(
        train_env=train_env,
        eval_env=eval_env,
        replay_buffer=replay_buffer,
        logger=logger,
        logdir=logdir,
        steps=steps,
        pretrain=args.pretrain,
        train_ratio=train_ratio,
        action_repeat=action_repeat,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )
    try:
        result = trainer.run(agent, start_step=start_step, start_update_count=start_updates)
        print(f"Training finished: {result}")
    finally:
        for e in (train_env, eval_env):
            if hasattr(e, "close"):
                e.close()


if __name__ == "__main__":
    main()
