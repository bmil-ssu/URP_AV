"""병렬 환경 (SubprocVecEnv) — 환경 여러 개를 각자 별도 프로세스에서 동시에 돌린다.

SUMO 시뮬레이션은 CPU 를 많이 쓰고 한 프로세스에 하나만 띄울 수 있다 (libsumo).
환경을 n 개 띄우면 같은 시간에 경험을 n 배 모을 수 있다 (PPO 처럼 매번 새 경험이 필요한 알고리즘에 유리).

    venv = SubprocVecEnv([make_fn(i) for i in range(8)])   # make_fn(i)() → 환경 (pickle 가능한 함수)
    obs = venv.reset()                                      # (n, obs_dim)
    obs, rew, term, trunc, infos = venv.step(actions)       # actions: (n, act_dim)

에피소드가 끝난 환경은 그 자리에서 바로 리셋된다. 이때
    infos[i]["final_obs"]  : 끝나기 직전 마지막 관측 (시간초과일 때 이후 가치를 부트스트랩하는 데 쓴다)
    infos[i]["ep_return"], infos[i]["ep_length"] : 끝난 에피소드의 보상 합, 길이
가 담기고, 돌려받는 obs[i] 는 새 에피소드의 첫 관측이다.
"""
import multiprocessing as mp

import numpy as np


def _worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()
    ret, length = 0.0, 0
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, r, term, trunc, info = env.step(data)
                ret += r
                length += 1
                if term or trunc:
                    info = dict(info, final_obs=obs, ep_return=ret, ep_length=length)
                    obs, _ = env.reset()
                    ret, length = 0.0, 0
                remote.send((obs, r, term, trunc, info))
            elif cmd == "reset":
                obs, _ = env.reset(**(data or {}))       # data = {"options": {...}} 이면 그 사례로 리셋
                ret, length = 0.0, 0
                remote.send(obs)
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class SubprocVecEnv:
    def __init__(self, env_fns, start_method="spawn"):
        ctx = mp.get_context(start_method)    # spawn: 부모의 SUMO 상태를 물려받지 않음
        self.num_envs = len(env_fns)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.procs = []
        for wr, r, fn in zip(work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker, args=(wr, r, fn), daemon=True)
            p.start()
            self.procs.append(p)
            wr.close()

    def reset(self, options=None):
        """options 를 주면 모든 환경을 같은 옵션으로 리셋 (예: {"case": 사례 dict} → 같은 교통에서 출발)"""
        for r in self.remotes:
            r.send(("reset", {"options": options} if options is not None else None))
        return np.stack([r.recv() for r in self.remotes])

    def step_subset(self, idx, actions):
        """idx 의 환경만 한 스텝 진행 (GRPO: 끝난 에피소드는 그대로 두고 나머지만 진행)"""
        for i, a in zip(idx, actions):
            self.remotes[i].send(("step", a))
        return [self.remotes[i].recv() for i in idx]

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        obs, rew, term, trunc, infos = zip(*[r.recv() for r in self.remotes])
        return (np.stack(obs), np.asarray(rew, np.float32), np.asarray(term, bool),
                np.asarray(trunc, bool), list(infos))

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=10)
