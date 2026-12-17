"""도로 환경 확인 — 새 도로를 넣은 뒤 학습 전에 실행한다.

    python check_kcity_env.py                 # ego 경로 확인 (연결, 교차로마다 회전 방향·우선권·비보호 좌회전)
    python check_kcity_env.py --expert 20     # 규칙 기반 전문가로 20 에피소드 주행 → 완주율·충돌률·교통 정체 확인
    python check_kcity_env.py --obs           # 전문가 1 에피소드 동안 Observation 값 범위 확인
    python check_kcity_env.py --obs-trace 10  # 전문가 1 에피소드 동안 10 스텝(5 초)마다 Observation 주요 값 출력

주행 화면은 play_kcity.py 로 본다:  python play_kcity.py --expert --cases 1000
"""
import argparse
import math

import numpy as np
import sumolib

from env import kcity_config as C

DIR = {"s": "직진", "l": "좌회전", "L": "좌회전", "r": "우회전", "R": "우회전", "t": "유턴"}


def angle(edge, end=True):
    s = edge.getShape()
    (x0, y0), (x1, y1) = (s[-2], s[-1]) if end else (s[0], s[1])
    return math.atan2(y1 - y0, x1 - x0)


def check_route():
    import os
    net = sumolib.net.readNet(os.path.join(C.ASSET_DIR, C.NET_FILE), withInternal=True)
    print(f"도로망: {C.NET_FILE}   ego 경로 Edge {len(C.ROUTE)}개   도착 Edge: {C.GOAL_EDGE}")
    ok, total = True, 0.0
    for e in C.ROUTE:
        if not net.hasEdge(e):
            print(f"  [오류] 도로망에 없는 Edge: {e}")
            ok = False
    if not ok:
        return
    print(f"\n{'교차로':>8s}  {'진입 Edge':>10s} → {'진출 Edge':<10s} {'회전':5s} {'우선권':6s} {'신호':4s}  비고")
    n_ul = 0
    for a, b in zip(C.ROUTE[:-1], C.ROUTE[1:]):
        ea, eb = net.getEdge(a), net.getEdge(b)
        total += ea.getLength()
        cs = ea.getOutgoing().get(eb)
        if not cs:
            print(f"  [오류] {a} 에서 {b} 로 가는 연결(Connection)이 없음 — ROUTE 순서나 도로망 연결을 확인")
            ok = False
            continue
        c, j = cs[0], ea.getToNode()
        tls = "있음" if j.getType() == "traffic_light" else ""
        prio = "양보" if c.getState() in "msw" else "우선"
        note = ""
        if c.getDirection() in "lL":          # 맞은편에서 직진해 오는 우선 차량과 만나면 비보호 좌회전
            for e in j.getIncoming():
                if e.getID().startswith(":") or e == ea:
                    continue
                opp = abs((angle(e) - angle(ea) + math.pi) % (2 * math.pi) - math.pi) > 2.4
                if opp and any(x.getDirection() == "s" and j.areFoes(c.getJunctionIndex(), x.getJunctionIndex())
                               for xs in e.getOutgoing().values() for x in xs):
                    note = "비보호 좌회전"
                    n_ul += 1
                    break
        if j.getID() in {n for r in net.getRoundabouts() for n in r.getNodes()}:
            note = (note + " " if note else "") + "회전교차로"
        if len(j.getIncoming()) > 2 or note:     # 단순 연결점(도로가 이어지기만 하는 곳)은 생략
            print(f"{j.getID():>8s}  {a:>10s} → {b:<10s} {DIR.get(c.getDirection(), c.getDirection()):5s} {prio:6s} {tls:4s}  {note}")
    total += net.getEdge(C.ROUTE[-1]).getLength()
    print(f"\n경로 길이 약 {total:.0f} m,  비보호 좌회전 {n_ul}곳")
    print("경로 연결 정상" if ok else "경로에 오류가 있음 — 위 [오류] 를 먼저 고칠 것")


def obs_line(o, t, nf, k=2, jd=False):
    """Observation 한 스텝을 사람이 읽기 쉬운 한 줄로 (정규화를 되돌려 m, km/h 로)"""
    W, Rj, vmax = C.OBSERVATION["visibility"], C.OBSERVATION["junction_range"], C.OBSERVATION["vmax"]
    jd_txt = "없음" if o[35] >= 1.0 else f"{o[35] * Rj:5.1f} m" + (" (교차로 안)" if o[37] > 0.5 else "") + (" 회전교차로" if o[36] > 0.5 else "")
    foes = []
    for i in range(nf):
        d, v = o[38 + k * i], o[39 + k * i]
        if d >= 1.0 and v == 0.0:
            continue
        foes.append(f"교차로 안 {v * vmax * 3.6:3.0f}km/h" if d < 0 else f"{d * Rj:4.0f}m {v * vmax * 3.6:3.0f}km/h")
    lead = "없음" if o[9] >= 1.0 else f"{o[9] * W:4.1f} m"     # 현재 차선 블록 [9..12] = 앞차 거리, 앞차 상대속도, 뒤차 거리, 뒤차 상대속도
    if jd:   # 다음 교차로의 내 진행 방향, 교차로 통과 거리
        tv, cl = o[38 + k * nf], o[39 + k * nf]
        jd_s = {1.0: "좌회전", 0.0: "직진", -1.0: "우회전"}.get(round(float(tv)), "?") + f" {cl * 50:.0f}m"
        jd = f"  진행 {jd_s}"
    else:
        jd = ""
    return (f"t={t:6.1f}s  속도 {o[0] * vmax * 3.6:4.0f} km/h  앞차 {lead:>7s}  옮길 차선 {o[31] * 2:+.0f}  "
            f"다음 교차로 {jd_txt:>12s}{jd}  상대 차량 [{', '.join(foes)}]")


CELLS = ["앞좌", "앞중", "앞우", "뒤좌", "뒤중", "뒤우"]


def box_line(o, t):
    """직사각형 관측(37차원) 한 스텝을 한 줄로: 칸마다 가장 가까운 차의 거리와 상대속도"""
    B = C.OBSERVATION["box"]
    cells = []
    for i, nm in enumerate(CELLS):
        d, rvx, rvy = o[4 + 5 * i: 7 + 5 * i]
        if d == 0.0 and rvx == 0.0 and rvy == 0.0:
            continue
        cells.append(f"{nm} {d * B['radius']:4.1f}m {rvx * B['vmax'] * 3.6:+4.0f}km/h")
    lc = {1.0: "왼쪽", -1.0: "오른쪽"}.get(float(o[34]), "유지")
    lc = lc if lc == "유지" else f"{lc} {o[35] * 3:.0f}칸"
    return (f"t={t:6.1f}s  속도 {o[0] * B['vmax'] * 3.6:4.0f} km/h  진행 {o[1]:4.0%}  차선 {lc:7s}  "
            f"신호등 {'있음' if o[36] > 0.5 else '없음'}  주변 [{', '.join(cells)}]")


def run_expert(n, show_obs=False, trace=0):
    from env.kcity_env import KCityEnv, traci, EGO
    from env.kcity_expert import KCityExpert
    env = KCityEnv()
    ends, tts, stops, bg_stop = [], [], [], []
    obs_all = []
    # 교통량 지표용 차선: ego 경로 차선(도착 Edge 제외), ego 가 양보하는 교차로로 들어오는 상대 진입 차선(교차로 120 m 안), 전체 차선
    route_l = [l.getID() for e in C.ROUTE[:-1] for l in env.net.getEdge(e).getLanes()]
    appr_e = {e for J in env.junctions.values() if J["yield"] for ap in J["approach"] for e, off, *k in ap["chain"]
              if not k and not e.startswith(":") and e not in C.ROUTE}
    appr_l = [l.getID() for e in appr_e for l in env.net.getEdge(e).getLanes()]
    all_l = [l.getID() for e in env.net.getEdges() if e.allows("passenger") for l in e.getLanes()]
    L = {l: env.net.getLane(l).getLength() for l in set(route_l + appr_l + all_l)}
    occ = {"경로": [], "교차로 진입로": [], "전체 도로망": []}
    dens = []
    for c in range(1000, 1000 + n):
        pol = KCityExpert().bind(env)
        obs, info = env.reset(options={"case": c})
        done, stop = False, 0.0
        while not done:
            if show_obs:
                obs_all.append(obs)
            if trace and env.stats["n_dec"] % trace == 0:
                t = traci.simulation.getTime() - env.t0
                print("   ", box_line(obs, t) if env.obs_type == "box"
                      else obs_line(obs, t, int(C.OBSERVATION["n_foes"]), env.k_foe, env.jd))
            obs, r, te, tr, info = env.step(pol.predict(obs))
            done = te or tr
            if EGO in traci.vehicle.getIDList() and traci.vehicle.getSpeed(EGO) < 0.3:
                stop += env.dt * env.repeat
            ids = [v for v in traci.vehicle.getIDList() if v != EGO]
            if ids:
                bg_stop.append(np.mean([traci.vehicle.getSpeed(v) < 0.3 for v in ids]))
            for k, ls in (("경로", route_l), ("교차로 진입로", appr_l), ("전체 도로망", all_l)):
                if ls:
                    occ[k].append(sum(traci.lane.getLastStepOccupancy(l) * L[l] for l in ls) / sum(L[l] for l in ls))
            dens.append(len(ids) / (sum(L[l] for l in all_l) / 1000.0))
        e = info["ended_by"]
        ends.append(e)
        stops.append(stop)
        if e == "arrival":
            tts.append(info["episode_stats"]["travel_time"])
        print(f"  사례 {c}: {e:9s} 통과 {info['episode_stats']['travel_time']:5.0f} s  정지 {stop:5.0f} s", flush=True)
    print(f"\n전문가 {n} 에피소드: 완주 {ends.count('arrival') / n:.0%}  충돌 {ends.count('collision') / n:.0%}  "
          f"시간초과 {ends.count('timeout') / n:.0%}  통과 시간 {np.mean(tts) if tts else float('nan'):.0f} s  "
          f"ego 정지 {np.mean(stops):.0f} s  일반 차량 중 서 있는 비율 {np.mean(bg_stop):.0%}")
    print("교통량: 점유율(차가 차선 길이를 덮는 비율) " + ",  ".join(f"{k} {np.mean(v) * 100:.1f}%" for k, v in occ.items() if v)
          + f",  차량 밀도 {np.mean(dens):.1f} 대/차선 km")
    print("  · 전문가 완주율이 90% 아래면 교통이 너무 막힌 것 → TRAFFIC 의 n_veh 를 줄이거나 막히는 교차로를 확인")
    print("  · 일반 차량 중 서 있는 비율이 60% 를 넘으면 도로망 어딘가가 정체 (play_kcity.py 로 화면 확인)")
    if show_obs:
        O = np.array(obs_all)
        if env.obs_type == "box":
            names = [("ego 속도", 0, 1), ("경로 진행률", 1, 2), ("heading sin·cos", 2, 4)] \
                + [(f"{nm} 칸 차량", 4 + 5 * i, 9 + 5 * i) for i, nm in enumerate(CELLS)] \
                + [("목표 차선", 34, 36), ("신호등 유무", 36, 37)]
        else:
            names = [("ego 속도", 0, 1), ("차선별 앞뒤 차량", 1, 21), ("차선 연결성", 21, 26), ("차선 밀도", 26, 31),
                     ("옮길 차선 수", 31, 32), ("신호", 32, 35), ("다음 교차로", 35, 38), ("교차로 상대 차량·추가 정보", 38, O.shape[1] - 1),
                     ("경과 시간", O.shape[1] - 1, O.shape[1])]
        print(f"\nObservation {O.shape[1]}차원, {len(O)} 스텝")
        for nm, a, b in names:
            print(f"  [{a:2d}:{b:2d}] {nm:12s} 최소 {O[:, a:b].min():6.2f}  최대 {O[:, a:b].max():6.2f}  평균 {O[:, a:b].mean():6.2f}")
    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", type=int, default=0, help="규칙 기반 전문가로 이 수만큼 에피소드 주행")
    ap.add_argument("--obs", action="store_true", help="전문가 1 에피소드 동안 Observation 범위 출력")
    ap.add_argument("--obs-trace", type=int, default=0, help="이 스텝 수마다 Observation 주요 값 출력 (예: 10 = 5 초마다)")
    a = ap.parse_args()
    check_route()
    if a.expert or a.obs or a.obs_trace:
        print()
        run_expert(max(a.expert, 1), show_obs=a.obs, trace=a.obs_trace)
