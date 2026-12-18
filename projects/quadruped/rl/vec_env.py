"""複数の環境をいくつかのプロセスに分けて同時に動かす VecEnv（Stable-Baselines3 互換）。

SB3 の SubprocVecEnv は 1 プロセス 1 環境なので、環境が軽いとプロセス間の通信が律速になる。
ここでは各プロセスが DummyVecEnv（K 個の環境）を持ち、1 回の通信で K 個まとめて進める。
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv


def _worker(remote, parent, fns_wrapper):
    parent.close()
    venv = DummyVecEnv(fns_wrapper.var)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(venv.step(data))
            elif cmd == "reset":
                remote.send(venv.reset())
            elif cmd == "get_attr":
                remote.send(venv.get_attr(*data))
            elif cmd == "set_attr":
                remote.send(venv.set_attr(*data))
            elif cmd == "env_method":
                name, args, kwargs, idx = data
                remote.send(venv.env_method(name, *args, indices=idx, **kwargs))
            elif cmd == "env_is_wrapped":
                remote.send(venv.env_is_wrapped(*data))
            elif cmd == "seed":
                remote.send(venv.seed(data))
            elif cmd == "spaces":
                remote.send((venv.observation_space, venv.action_space, venv.num_envs))
            elif cmd == "close":
                venv.close()
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class MultiDummyVecEnv(VecEnv):
    def __init__(self, env_fns, n_procs=2, start_method=None):
        n_procs = max(1, min(n_procs, len(env_fns)))
        chunks = [list(c) for c in np.array_split(np.arange(len(env_fns)), n_procs)]
        ctx = mp.get_context(start_method or ("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"))
        self.remotes, self.procs, self.sizes = [], [], []
        for idx in chunks:
            local, remote = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(remote, local, CloudpickleWrapper([env_fns[i] for i in idx])), daemon=True)
            p.start()
            remote.close()
            self.remotes.append(local)
            self.procs.append(p)
            self.sizes.append(len(idx))
        self.remotes[0].send(("spaces", None))
        obs_space, act_space, _ = self.remotes[0].recv()
        self.offsets = np.cumsum([0] + self.sizes)
        super().__init__(len(env_fns), obs_space, act_space)

    def _split(self, a):
        return [a[self.offsets[i]:self.offsets[i + 1]] for i in range(len(self.remotes))]

    def step_async(self, actions):
        for r, a in zip(self.remotes, self._split(actions)):
            r.send(("step", a))

    def step_wait(self):
        res = [r.recv() for r in self.remotes]
        obs = np.concatenate([x[0] for x in res])
        rew = np.concatenate([x[1] for x in res])
        done = np.concatenate([x[2] for x in res])
        infos = [i for x in res for i in x[3]]
        return obs, rew, done, infos

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)

    def _targets(self, indices):
        if indices is None:
            indices = range(self.num_envs)
        elif isinstance(indices, int):
            indices = [indices]
        out = {}
        for i in indices:
            w = int(np.searchsorted(self.offsets, i, side="right") - 1)
            out.setdefault(w, []).append(i - self.offsets[w])
        return out

    def get_attr(self, attr_name, indices=None):
        res = []
        for w, loc in self._targets(indices).items():
            self.remotes[w].send(("get_attr", (attr_name, loc)))
            res += self.remotes[w].recv()
        return res

    def set_attr(self, attr_name, value, indices=None):
        for w, loc in self._targets(indices).items():
            self.remotes[w].send(("set_attr", (attr_name, value, loc)))
            self.remotes[w].recv()

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        res = []
        for w, loc in self._targets(indices).items():
            self.remotes[w].send(("env_method", (method_name, method_args, method_kwargs, loc)))
            res += self.remotes[w].recv()
        return res

    def env_is_wrapped(self, wrapper_class, indices=None):
        res = []
        for w, loc in self._targets(indices).items():
            self.remotes[w].send(("env_is_wrapped", (wrapper_class, loc)))
            res += self.remotes[w].recv()
        return res

    def seed(self, seed=None):
        res = []
        for k, r in enumerate(self.remotes):
            r.send(("seed", None if seed is None else seed + int(self.offsets[k])))
            res += r.recv() or []
        return res
