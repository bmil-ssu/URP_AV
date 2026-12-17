"""K-City 오프라인 데이터셋 만들기 (모방학습 · 오프라인 강화학습용).

    python collect_kcity_data.py --episodes 300

만드는 파일 (data/kcity/)
  expert.npz : 규칙 전문가 주행만                    → BC · DAgger · flow matching
  mixed.npz  : 전문가 40% + 노이즈 섞인 전문가 40%     → IQL · DDPG+BC
               + 밀어붙이는 주행 10% (상대가 4 m/s² 로 급제동하면 설 수 있으면 끼어듦)
               + 양보 안 하는 주행 10%  (충돌·실패 포함 → 가치를 배우는 데 필요)
  --part 로 나눠 모은 뒤 --merge 로 합칠 수 있다 (병렬 수집).
"""
import argparse
import os

import numpy as np

from env.kcity_env import KCityEnv
from env.kcity_expert import KCityExpert

ENDS = {"arrival": 0, "collision": 1, "red_light": 2, "timeout": 3}


def run(env, expert, n_ep, noise, rng, tag):
    keys = ("observation", "action_raw", "reward", "next_observation", "terminated", "truncated", "episode")
    buf = {k: [] for k in keys}
    ends = []
    for ep in range(n_ep):
        sigma = rng.uniform(*noise) if isinstance(noise, tuple) else noise
        obs, _ = env.reset()
        n, done = 0.0, False
        while not done:
            a = expert(obs, env)
            n = 0.9 * n + np.sqrt(1 - 0.81) * rng.normal() * sigma      # 시간 상관 노이즈 (≈1초 지속)
            a[0] = np.clip(a[0] + n, -1, 1)
            nobs, r, te, tr, info = env.step(a)
            for k, v in zip(keys, (obs, a, r, nobs, te, tr, ep)):
                buf[k].append(v)
            obs, done = nobs, te or tr
        ends.append(ENDS[info["ended_by"]])
    out = {k: np.asarray(v, np.float32) for k, v in buf.items()}
    out["ended_by"] = np.asarray(ends, np.int8)
    c = np.bincount(out["ended_by"], minlength=4)
    print(f"[{tag}] {n_ep} 에피소드 {len(out['reward']):,} 전이  도착 {c[0]}  충돌 {c[1]}  신호위반 {c[2]}  시간초과 {c[3]}")
    return out


def cat(parts):
    out, off = {}, 0
    for p in parts:
        p = dict(p)
        p["episode"] = p["episode"] + off
        off = p["episode"].max() + 1
        for k, v in p.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--out", default="data/kcity")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--part", choices=["expert", "noisy", "bully", "noyield"], help="이 그룹만 모아 <out>/part_<이름>.npz 로 저장")
    ap.add_argument("--merge", action="store_true", help="part_*.npz 를 합쳐 expert.npz · mixed.npz 를 만든다")
    args = ap.parse_args()
    if args.merge:
        P = {k: dict(np.load(os.path.join(args.out, f"part_{k}.npz"))) for k in ("expert", "noisy", "bully", "noyield")}
        np.savez_compressed(os.path.join(args.out, "expert.npz"), **P["expert"])
        np.savez_compressed(os.path.join(args.out, "mixed.npz"), **cat([P["expert"], P["noisy"], P["bully"], P["noyield"]]))
        print("merged", args.out)
        return
    if args.part:
        seeds = {"expert": 1, "noisy": 2, "bully": 3, "noyield": 4}
        rng = np.random.default_rng(args.seed + seeds[args.part])
        env = KCityEnv(seed=args.seed + seeds[args.part])
        n = args.episodes
        spec = {"expert": (KCityExpert(), n, 0.0), "noisy": (KCityExpert(), n, (0.2, 0.6)),
                "bully": (KCityExpert(ok_decel=4.0), n // 4, (0.1, 0.4)),
                "noyield": (KCityExpert(use_yield=False), n // 4, (0.1, 0.4))}[args.part]
        os.makedirs(args.out, exist_ok=True)
        np.savez_compressed(os.path.join(args.out, f"part_{args.part}.npz"), **run(env, spec[0], spec[1], spec[2], rng, args.part))
        env.close()
        return
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = KCityEnv(seed=args.seed)
    n = args.episodes
    expert = run(env, KCityExpert(), n, 0.0, rng, "expert")
    noisy = run(env, KCityExpert(), n, (0.2, 0.6), rng, "noisy")
    reckless = run(env, KCityExpert(ok_decel=4.0), n // 4, (0.1, 0.4), rng, "bully(ok_decel 4)")
    reckless2 = run(env, KCityExpert(use_yield=False), n // 4, (0.1, 0.4), rng, "noyield")
    np.savez_compressed(os.path.join(args.out, "expert.npz"), **expert)
    np.savez_compressed(os.path.join(args.out, "mixed.npz"), **cat([expert, noisy, reckless, reckless2]))
    print("saved", args.out)
    env.close()


if __name__ == "__main__":
    main()
