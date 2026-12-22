"""Environment factory matching r2dreamer-main/envs/__init__.py (Apple Silicon compatible)."""

import os
from types import SimpleNamespace

import numpy as np

from . import parallel, wrappers


class TrainerEnvAdapter:
    """Adapt an r2dreamer-style env (reset()->obs, step(a)->(obs,r,done,info))
    to OnlineTrainer's (obs, r, term, trunc) contract.
    """

    def __init__(self, env, skip_image: bool = False):
        self._env = env
        self._skip_image = bool(skip_image)
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.action_shape = tuple(int(d) for d in self.action_space.shape)
        self.action_discrete = bool(getattr(self.action_space, "discrete", False))
        self.obs_shapes = {
            k: tuple(v.shape)
            for k, v in self.observation_space.spaces.items()
            if not (self._skip_image and k == "image")
        }

    def _clean(self, obs: dict) -> dict[str, np.ndarray]:
        out = {}
        for k, v in obs.items():
            if k in ("is_first", "is_last", "is_terminal"):
                continue
            if self._skip_image and k == "image":
                continue
            if k == "image":
                out[k] = np.asarray(v, dtype=np.uint8)
            else:
                out[k] = np.atleast_1d(np.asarray(v, dtype=np.float32))
        return out

    def reset(self) -> dict[str, np.ndarray]:
        return self._clean(self._env.reset())

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool]:
        obs, reward, done, _ = self._env.step(action)
        term = bool(np.asarray(obs.get("is_terminal", False)).reshape(-1)[0])
        is_last = bool(np.asarray(obs.get("is_last", done)).reshape(-1)[0])
        trunc = is_last and not term
        return self._clean(obs), float(reward), term, trunc

    def close(self):
        if hasattr(self._env, "close"):
            self._env.close()


def _config_dict_to_ns(cfg):
    return SimpleNamespace(**cfg) if isinstance(cfg, dict) else cfg


def make_env(config, idx: int = 0):
    """Exact port of r2dreamer-main/envs/__init__.py:make_env (without CUDA-only IsaacLab)."""
    config = _config_dict_to_ns(config)
    suite, task = config.task.split("_", 1)
    if suite == "isaaclab":
        raise NotImplementedError("IsaacLab requires NVIDIA CUDA/RTX and is not supported on Apple Silicon.")
    if suite == "dmc":
        if os.environ.get("MUJOCO_GL") == "egl":
            os.environ.pop("MUJOCO_GL", None)
        from . import dmc

        env = dmc.DeepMindControl(task, config.action_repeat, tuple(config.size), seed=config.seed + idx)
        env = wrappers.NormalizeActions(env)
    elif suite == "atari":
        from . import atari

        env = atari.Atari(
            task,
            config.action_repeat,
            tuple(config.size),
            gray=config.gray,
            noops=config.noops,
            lives=config.lives,
            sticky=config.sticky,
            actions=config.actions,
            length=config.time_limit,
            pooling=config.pooling,
            aggregate=config.aggregate,
            resize=config.resize,
            autostart=config.autostart,
            clip_reward=config.clip_reward,
            seed=config.seed + idx,
        )
        env = wrappers.OneHotAction(env)
    elif suite == "memorymaze":
        from .memorymaze import MemoryMaze

        env = MemoryMaze(task, seed=config.seed + idx)
        env = wrappers.OneHotAction(env)
    elif suite == "crafter":
        from . import crafter

        env = crafter.Crafter(task, tuple(config.size), seed=config.seed + idx)
        env = wrappers.OneHotAction(env)
    elif suite == "metaworld":
        from . import metaworld

        env = metaworld.MetaWorld(
            task,
            config.action_repeat,
            tuple(config.size),
            config.camera,
            config.seed + idx,
        )
    else:
        raise NotImplementedError(f"Unsupported env suite: {suite!r}")

    env = wrappers.TimeLimit(env, config.time_limit // config.action_repeat)
    return wrappers.Dtype(env)


def _env_factory(cfg_dict: dict, idx: int):
    return make_env(SimpleNamespace(**cfg_dict), idx)


def make_envs(config):
    """Port of r2dreamer-main/envs/__init__.py:make_envs using pure-NumPy ParallelEnv."""
    config = _config_dict_to_ns(config)
    cfg_dict = dict(vars(config))
    train_envs = parallel.ParallelEnv(
        _env_factory,
        config.env_num,
        factory_args_fn=lambda i: ((cfg_dict, i), {}),
    )
    eval_envs = (
        parallel.ParallelEnv(
            _env_factory,
            config.eval_episode_num,
            factory_args_fn=lambda i: ((cfg_dict, i), {}),
        )
        if config.eval_episode_num > 0
        else None
    )
    return train_envs, eval_envs, train_envs.observation_space, train_envs.action_space


def wrap_for_trainer(env, skip_image: bool = False) -> TrainerEnvAdapter:
    return TrainerEnvAdapter(env, skip_image=skip_image)
