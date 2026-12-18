"""학습한 정책을 sumo-gui 창에 띄워서 본다 (화면 필요).

    python play_kcity.py --run results_kcity/<run 폴더> --cases 1011 1003 1041
    python play_kcity.py --expert --cases 1011

창 하나에서 사례를 차례로 돌린다. 빨간 차가 ego.
속도: KCITY_GUI_DELAY (ms/스텝, 기본 100 = 실시간), 확대: KCITY_GUI_ZOOM (기본 600).
KCITY_GUI_FULL=1 이면 ego 를 따라가지 않고 경로 전체를 고정 화면으로 보여준다.
"""
import argparse
import os
import time

os.environ["KCITY_GUI"] = "1"   # env 를 import 하기 전에 켜야 한다

from env.kcity_env import KCityEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--cases", type=int, nargs="+", default=[1011])
    ap.add_argument("--traffic-scale", type=float, default=1.0)
    args = ap.parse_args()

    from render_kcity import run_env_config
    cfg = run_env_config(args.run) if args.run else {}
    cfg.setdefault("traffic", {})["scale"] = args.traffic_scale
    env = KCityEnv(**cfg)
    if args.expert:
        from env.kcity_expert import KCityExpert
        pol = KCityExpert().bind(env)
    else:
        from render_kcity import load_policy
        pol, _ = load_policy(args.run, env)
    delay = float(os.environ.get("KCITY_GUI_DELAY", 100)) / 1000.0
    env.substep_callback = lambda: time.sleep(delay)    # ego 주행 중에만 속도 조절 (워밍업은 빨리)
    for c in args.cases:
        obs, _ = env.reset(options={"case": c})
        done = False
        while not done:
            obs, r, te, tr, info = env.step(pol.predict(obs, deterministic=True))
            done = te or tr
        s = info["episode_stats"]
        print(f"사례 {c}: {info['ended_by']}  {s['travel_time']:.1f}s  교차로 대기 {s['wait_u4']:.1f}s  "
              f"양보위반 {s['yield_violations']}")
    if os.isatty(0):
        input("엔터를 누르면 창을 닫습니다...")
    else:
        time.sleep(float(os.environ.get("KCITY_GUI_HOLD", 15)))   # 마지막 장면을 잠깐 보여 주고 닫기
    env.close()


if __name__ == "__main__":
    main()
