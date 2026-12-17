"""통합 보상 (Unified reward) — 여러 도로 유형(교차로·회전교차로·합류·신호)에 필요한 항목을 모두 모아 둔 보상.

각 항목은 계수로 켜고 끈다: 계수가 0 이면 그 항목은 꺼진다. 자기 도로에 없는 상황의 항목은 0 으로 둔다.
값은 모두 '결정 1 스텝(0.5 s)당' 이다.

    항목                  언제                                   크기
    default_reward        매 스텝                                 계수 그대로 (음수 → 오래 걸릴수록 손해 = 빠른 완주 유도)
    rl_desired_speed      매 스텝                                 v ≤ 목표속도: v/목표,  목표 < v: (규정 - v)/(규정 - 목표)  (규정속도 넘으면 음수)
    leader_uns_penalty    앞차와 거리가 안전거리 s* 보다 짧을 때    -계수 · min(3, (s*/gap)² - 1)
    uns4IDM_penalty       내가 차선을 바꿔 뒤차 안전거리를 침범할 때 -계수 · min(5, (s*/gap)² - 1)       (s*: 뒤차 기준)
    yield_penalty         교차로 진입 순간, 관측 범위 안의 우선권    -계수 · min(3, 필요 감속 / 3)
                          있는 차가 나 때문에 서려면 필요한 감속 v²/2d 가 yield_brake 를 넘을 때
    jerk_penalty          매 스텝                                 -계수 · |가속도 변화| / 최대가속
    lc_penalty            차선변경 1회 (실행 안 된 명령 포함)        -계수
    idle_penalty          이유 없이 서 있을 때                     -계수 · (그 스텝 중 서 있던 비율)
    rampWaiting_penalty   합류 차선(경로상 옮겨야 하는 차선)에서 서 있을 때  -계수 · (서 있던 비율)
    accident_penalty      충돌 → 종료                             -계수
    red_light_penalty     빨간불 통과 → 종료                       -계수
    success_reward        도착 → 종료                             +계수
    timeout_penalty       시간초과 → 종료                         -계수

주의 (default_reward 와 충돌): 매 스텝 손해가 쌓이면 '일찍 부딪혀 끝내기' 가 이득일 수 있다.
    학습은 할인된 보상을 최대화하므로, accident_penalty > |default_reward| / (1 - γ) 이면 일부러 부딪혀 얻는 것이 없다.
    (γ = 0.99 → 100 보다 커야 함. K-City 는 600: 빨리 가다 가끔 부딪히는 정책이 안전한 정책보다 낫지 않게)
"""
import numpy as np

TERMS = ("default_reward", "rl_desired_speed", "leader_uns_penalty", "uns4IDM_penalty", "yield_penalty",
         "jerk_penalty", "lc_penalty", "idle_penalty", "rampWaiting_penalty",
         "accident_penalty", "red_light_penalty", "success_reward", "timeout_penalty")


def safe_gap(v, v_other, s0, T, a, b):
    """IDM 안전거리 s* = s0 + max(0, v·T + v·(v - v_other) / (2·sqrt(a·b)))"""
    return s0 + max(0.0, v * T + v * (v - v_other) / (2.0 * np.sqrt(a * b)))


def compute(rw, s):
    """rw: 계수 dict (env/kcity_config.py REWARD),  s: 이번 스텝 상황 dict (kcity_env.step 이 채움).
    반환: (보상 합, {항목: 값})"""
    c = lambda k: float(rw.get(k, 0.0))
    t = {}
    t["default_reward"] = c("default_reward")
    if s["collided"]:
        t["accident_penalty"] = -c("accident_penalty")
        return sum(t.values()), t
    v = s["speed"]
    if v is not None:
        vt, vr = rw["target_velocity"], rw["regulation_speed"]
        t["rl_desired_speed"] = c("rl_desired_speed") * (v / vt if v <= vt else (vr - v) / (vr - vt))
        p = (rw["safe_s0"], rw["safe_T"], rw["safe_a"], rw["safe_b"])
        if s["lead_gap"] is not None and c("leader_uns_penalty"):
            ss = safe_gap(v, s["lead_speed"], *p)
            if s["lead_gap"] < ss:
                t["leader_uns_penalty"] = -c("leader_uns_penalty") * min(3.0, (ss / max(s["lead_gap"], 0.1)) ** 2 - 1)
        if s["lc_applied"] and s["fol_gap"] is not None and c("uns4IDM_penalty"):
            ss = safe_gap(s["fol_speed"], v, *p)
            if s["fol_gap"] < ss:
                t["uns4IDM_penalty"] = -c("uns4IDM_penalty") * min(5.0, (ss / max(s["fol_gap"], 0.1)) ** 2 - 1)
    if s["forced_brake"] > 0:
        t["yield_penalty"] = -c("yield_penalty") * min(3.0, s["forced_brake"] / 3.0)
    t["jerk_penalty"] = -c("jerk_penalty") * abs(s["acc"] - s["prev_acc"]) / s["max_accel"]
    t["lc_penalty"] = -c("lc_penalty") * (int(s["lc_applied"]) + int(s["lc_invalid"]))
    t["idle_penalty"] = -c("idle_penalty") * s["idle_frac"]
    t["rampWaiting_penalty"] = -c("rampWaiting_penalty") * s["ramp_wait_frac"]
    if s["red"]:
        t["red_light_penalty"] = -c("red_light_penalty")
    elif s["arrived"]:
        t["success_reward"] = c("success_reward")
    elif s["truncated"]:
        t["timeout_penalty"] = -c("timeout_penalty")
    t = {k: v for k, v in t.items() if v != 0.0}
    return sum(t.values()), t
