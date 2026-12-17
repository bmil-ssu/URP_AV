"""K-City 평가 · 학습 중 에피소드 기록.

evaluate_kcity(policy, env, n_cases)
    고정된 평가 사례 0..n_cases-1 을 결정적 행동으로 주행 → 지표 dict.
    사례 번호가 같으면 교통도 같으므로, 서로 다른 학습 결과를 공정하게 비교할 수 있다.

EpisodeMonitor(env, logger)
    학습 중 끝난 에피소드마다 결과(충돌/신호위반/도착/시간초과, 통과시간, 대기시간)를
    logger 에 남기고, 최근 100개 이동평균(머지보틀넥의 running_* 지표와 같은 방식)도 함께 기록한다.
"""
from collections import deque

import gymnasium as gym
import numpy as np

ENDINGS = ("collision", "red_light", "arrival", "timeout")


def evaluate_kcity(policy, env, n_cases=20, first_case=0, deterministic=True):
    ends, rets, lens, speeds, gaps = [], [], [], [], []
    travel, w_u4, w_rb, w_tls, lcs, inv, yv = [], [], [], [], [], [], []
    idle, ft, fd, qg, qt, da, nd, yel = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0, []
    fb, stop, terms = [], [], {}
    for c in range(first_case, first_case + n_cases):
        obs, _ = env.reset(options={"case": c})
        done, R, n = False, 0.0, 0
        while not done:
            obs, r, te, tr, info = env.step(policy.predict(obs, deterministic=deterministic))
            R += r; n += 1; done = te or tr
            if info.get("speed") is not None:
                speeds.append(info["speed"])
            if info.get("gap") is not None:
                gaps.append(info["gap"])
        s = info["episode_stats"]
        ends.append(info["ended_by"]); rets.append(R); lens.append(n)
        if info["ended_by"] == "arrival":
            travel.append(s["travel_time"])
        w_u4.append(s["wait_u4"]); w_rb.append(s["wait_roundabout"]); w_tls.append(s["wait_tls"])
        lcs.append(s["lane_changes"]); inv.append(s["invalid_lc"]); yv.append(s.get("yield_violations", 0))
        idle.append(s.get("idle_time", 0.0)); ft += s.get("free_time", 0.0); fd += s.get("free_dist", 0.0)
        qg += s.get("queue_gap_sum", 0.0); qt += s.get("queue_time", 0.0)
        da += s.get("abs_da", 0.0); nd += s.get("n_dec", 0); yel.append(s.get("yellow_violations", 0))
        fb.append(s.get("forced_brake_steps", 0)); stop.append(s.get("stopped_time", 0.0))
        for k, v in s.items():
            if k.startswith("r_"):
                terms.setdefault(k, []).append(v)
    m = {f"{e}_rate": ends.count(e) / n_cases for e in ENDINGS}
    m["success_rate"] = m.pop("arrival_rate")
    m.update({
        "fail_rate": 1.0 - m["success_rate"],
        "ep_return": float(np.mean(rets)), "ep_length": float(np.mean(lens)),
        "travel_time": float(np.mean(travel)) if travel else float("nan"),
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "min_gap": float(np.min(gaps)) if gaps else float("nan"),
        "wait_u4": float(np.mean(w_u4)), "wait_roundabout": float(np.mean(w_rb)),
        "wait_tls": float(np.mean(w_tls)),
        "lane_changes": float(np.mean(lcs)), "invalid_lc": float(np.mean(inv)),
        "yield_violation_rate": float(np.mean([y > 0 for y in yv])),   # 양보 위반이 있었던 에피소드 비율
        "idle_time": float(np.mean(idle)),          # 이유 없이 멈춰 있던 시간 (s/에피소드)
        "free_speed": fd / ft if ft > 0 else float("nan"),   # 앞이 빈 구간의 평균 속도 (m/s)
        "queue_gap": qg / qt if qt > 0 else float("nan"),    # 정지 줄에서 멈춘 앞차와의 평균 간격 (m)
        "yellow_violation_rate": float(np.mean([y > 0 for y in yel])),  # 설 수 있었는데 노란불에 통과한 에피소드 비율
        "accel_change": da / nd if nd > 0 else float("nan"),  # 결정마다 가속도 변화 |Δa| 평균 (m/s², 승차감)
        # 우선권 있는 차를 서게 만들며 교차로에 들어간 에피소드 비율 (보상의 yield_penalty 판정과 같음)
        "forced_yield_rate": float(np.mean([x > 0 for x in fb])),
        "stopped_time": float(np.mean(stop)),       # 서 있던 시간 (s/에피소드)
    })
    m.update({k: float(np.mean(v)) for k, v in terms.items()})   # 보상 항목별 에피소드 평균 (r_*)
    return m


def eval_summary(m):
    return (f"충돌 {m['collision_rate']:.0%}  신호위반 {m['red_light_rate']:.0%}  "
            f"완주 {m['success_rate']:.0%}  시간초과 {m['timeout_rate']:.0%}  "
            f"양보위반 {m.get('forced_yield_rate', m['yield_violation_rate']):.0%}  "
            f"공회전 {m['idle_time']:.1f}s  정지간격 {m['queue_gap']:.1f}m  가속변화 {m['accel_change']:.1f}  자유속도 {m['free_speed']*3.6:.0f}km/h  "
            f"통과 {m['travel_time']:.0f}s  정지 {m.get('stopped_time', 0):.0f}s  "
            f"보상 {m['ep_return']:.1f}")


class EpisodeRecorder:
    """끝난 에피소드 하나의 결과를 logger 에 남기고 최근 window 개 이동평균을 유지한다.
    (병렬 환경 학습에서는 PPO.learn(episode_callback=recorder.record) 로 직접 부른다)"""
    def __init__(self, logger=None, window=100):
        self.logger = logger
        self.recent = {k: deque(maxlen=window) for k in ("return", "length", "travel_time") + ENDINGS}

    def record(self, total_steps, ret, length, info):
        end = info["ended_by"]; s = info["episode_stats"]
        self.recent["return"].append(ret); self.recent["length"].append(length)
        if end == "arrival":
            self.recent["travel_time"].append(s["travel_time"])
        for e in ENDINGS:
            self.recent[e].append(float(end == e))
        if self.logger is not None:
            extra = {f"{e}": float(end == e) for e in ENDINGS}
            extra.update({k: float(v) for k, v in s.items()})
            extra.update({f"running_{k}": float(np.mean(v)) for k, v in self.recent.items() if v})
            self.logger.log_episode(total_steps, ret, length, extra)

    def running(self):
        return {f"running_{k}": float(np.mean(v)) for k, v in self.recent.items() if v}


class EpisodeMonitor(gym.Wrapper):
    def __init__(self, env, logger=None, window=100):
        super().__init__(env)
        self.recorder = EpisodeRecorder(logger, window)
        self.total_steps = 0
        self._ret, self._len = 0.0, 0

    def reset(self, **kw):
        self._ret, self._len = 0.0, 0
        return self.env.reset(**kw)

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        self.total_steps += 1
        self._ret += r; self._len += 1
        if te or tr:
            self.recorder.record(self.total_steps, self._ret, self._len, info)
        return obs, r, te, tr, info

    def running(self):
        return self.recorder.running()
