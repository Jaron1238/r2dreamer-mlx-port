"""Pure-NumPy vectorized environment runner (no PyTorch / TensorDict / cloudpickle)."""

import atexit
import multiprocessing as mp
import traceback

import numpy as np


def _worker_loop(conn, factory, args, kwargs):
    try:
        env = factory(*args, **kwargs)
        while True:
            cmd, payload = conn.recv()
            if cmd == "stop":
                if hasattr(env, "close"):
                    env.close()
                conn.send(("ok", None))
                return
            if cmd == "reset":
                conn.send(("ok", env.reset()))
            elif cmd == "step":
                conn.send(("ok", env.step(payload)))
            elif cmd == "getattr":
                conn.send(("ok", getattr(env, payload)))
            else:
                raise KeyError(f"Unknown worker command: {cmd!r}")
    except Exception:
        conn.send(("err", traceback.format_exc()))
    finally:
        conn.close()


class _SubprocessEnv:
    def __init__(self, factory, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        ctx = mp.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        self._proc = ctx.Process(target=_worker_loop, args=(child_conn, factory, args, kwargs), daemon=True)
        self._proc.start()
        child_conn.close()
        self._closed = False
        atexit.register(self.close)

    def _call(self, cmd, payload=None):
        self._conn.send((cmd, payload))
        status, res = self._conn.recv()
        if status == "err":
            raise RuntimeError(f"SubprocessEnv error:\n{res}")
        return res

    def reset(self):
        return self._call("reset")

    def step(self, action):
        return self._call("step", action)

    @property
    def observation_space(self):
        return self._call("getattr", "observation_space")

    @property
    def action_space(self):
        return self._call("getattr", "action_space")

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._conn.send(("stop", None))
            self._conn.recv()
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass
        try:
            self._proc.join(timeout=1.0)
            if self._proc.exitcode is None:
                self._proc.terminate()
        except Exception:
            pass


class ParallelEnv:
    """Pure-NumPy counterpart to r2dreamer-main/envs/parallel.py:ParallelEnv."""

    def __init__(self, factory, env_num: int, factory_args_fn=None):
        self._env_num = int(env_num)
        if factory_args_fn is None:
            factory_args_fn = lambda idx: ((idx,), {})
        if self._env_num == 1:
            args, kwargs = factory_args_fn(0)
            self._envs = [factory(*args, **kwargs)]
            self._is_subproc = False
        else:
            self._envs = []
            for idx in range(self._env_num):
                args, kwargs = factory_args_fn(idx)
                self._envs.append(_SubprocessEnv(factory, args=args, kwargs=kwargs))
            self._is_subproc = True
        self._obs_space = self._envs[0].observation_space
        self._act_space = self._envs[0].action_space

    @property
    def observation_space(self):
        return self._obs_space

    @property
    def action_space(self):
        return self._act_space

    @property
    def env_num(self) -> int:
        return self._env_num

    def step(self, action: np.ndarray, done: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        action_np = np.asarray(action, dtype=np.float32)
        done_np = np.asarray(done, dtype=bool)
        new_o, new_r, new_d = [], [], []
        for e, a, d in zip(self._envs, action_np, done_np):
            if d:
                new_o.append(e.reset())
                new_r.append(0.0)
                new_d.append(False)
            else:
                o, r, ed, _ = e.step(a)
                new_o.append(o)
                new_r.append(float(r))
                new_d.append(bool(ed))

        stacked = {}
        for k in new_o[0].keys():
            arr = np.stack([o[k] for o in new_o], axis=0)
            if arr.ndim == 1:
                arr = arr[:, None]
            stacked[k] = arr
        stacked["reward"] = np.asarray(new_r, dtype=np.float32)[:, None]
        return stacked, np.asarray(new_d, dtype=bool)

    def close(self):
        for e in self._envs:
            if hasattr(e, "close"):
                e.close()
