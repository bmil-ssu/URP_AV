"""K-City 과제 환경 — 신호 없는 K-City 에서 비보호 좌회전 5곳을 포함한 약 1 km 구간 (env/kcity_config.py).

    env = KCityEnv()
    obs, info = env.reset()                    # 무작위 교통
    obs, info = env.reset(options={"case": 3}) # 평가 사례 3번 (항상 같은 교통)
    obs, r, terminated, truncated, info = env.step(action)

관측·행동 정의는 env/kcity_config.py, 보상은 env/reward_unified.py (계수는 kcity_config.REWARD).
배경 교통은 env/kcity_traffic.py (닫힌 순환 교통, 화면에서 차가 생기거나 사라지지 않음).
"""
import copy
import os
import sys
import tempfile

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from env import kcity_config as C
from env import kcity_traffic, reward_unified

if "SUMO_HOME" not in os.environ:
    for _p in ["/usr/share/sumo", "/opt/homebrew/opt/sumo/share/sumo",
               r"C:\Program Files (x86)\Eclipse\Sumo", r"C:\Program Files\Eclipse\Sumo"]:
        if os.path.isdir(_p):
            os.environ["SUMO_HOME"] = _p
            break
sys.path.append(os.path.join(os.environ.get("SUMO_HOME", ""), "tools"))

# KCITY_GUI=1 이면 sumo-gui 로 띄워서 본다 (libsumo 는 GUI 불가 → TraCI 사용)
GUI = bool(os.environ.get("KCITY_GUI"))
if C.SIMULATION.get("use_libsumo", True) and not GUI:
    try:
        import libsumo as traci          # 같은 API, 별도 프로세스 없이 직접 호출
        _LIBSUMO = True
    except ImportError:
        import traci
        _LIBSUMO = False
else:
    import traci
    _LIBSUMO = False
import sumolib

EGO = "ego"


def _merge(base, override):
    out = copy.deepcopy(base)
    if override:
        out.update(override)
    return out


class KCityEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim=None, traffic=None, action=None, observation=None, reward=None,
                 seed=0):
        self.sim = _merge(C.SIMULATION, sim)
        self.traffic = _merge(C.TRAFFIC, traffic)
        self.act_cfg = _merge(C.ACTION, action)
        self.obs_cfg = _merge(C.OBSERVATION, observation)
        self.rw = _merge(C.REWARD, reward)

        self.dt = float(self.sim["step_length"])
        self.repeat = int(self.sim["action_repeat"])
        self.W = float(self.obs_cfg["visibility"])
        self.vmax = float(self.obs_cfg["vmax"])
        self.Rj = float(self.obs_cfg["junction_range"])
        self.Rt = float(self.obs_cfg["tls_range"])
        self.visibility = self.W          # evaluator 호환
        self.max_accel = float(self.act_cfg["max_accel"])

        # 상대 차 한 대당 원소: (거리, 속도) [+ 나보다 우선인가 (foe_priority)] [+ 도착까지 남은 시간 (junction_detail)]
        self.jd = bool(self.obs_cfg.get("junction_detail", False))
        self.k_foe = 2 + int(bool(self.obs_cfg.get("foe_priority", False))) + int(self.jd)
        # junction_detail: 다음 교차로에서 내 진행 방향, 교차로 통과 거리 2 칸을 경과 시간 앞에 덧붙임
        self._rdim = 38 + self.k_foe * int(self.obs_cfg["n_foes"]) + (2 if self.jd else 0) + 1   # 도로 기반 관측 길이
        self.obs_type = self.obs_cfg.get("type", "box")
        if self.obs_type == "box":
            # ego 4 + 격자 6칸 × 5 + 목표 차선 2 + 신호등 유무 1 = 37
            self.box = self.obs_cfg["box"]
            self.obs_dim = 4 + 6 * 5 + 2 + 1
        else:
            self.obs_dim = self._rdim
        self.observation_space = spaces.Box(-1.0, 1.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.net_file = os.path.join(C.ASSET_DIR, C.NET_FILE)
        self.add_files = [os.path.join(C.ASSET_DIR, f) for f in C.ADD_FILES]
        self.net = sumolib.net.readNet(self.net_file, withInternal=True)
        self._build_junction_info()
        self.fleet = None             # 배경 차 경로 생성기 (처음 reset 때 만든다)

        self._tmp = tempfile.mkdtemp(prefix="kcity_")
        self._rou = os.path.join(self._tmp, "episode.rou.xml")
        self._started = False
        self._route_cache = {}
        self.rng = np.random.default_rng([int(seed), 7])     # 평가 사례(default_rng(10000 + 번호))와 겹치지 않는 학습용 난수
        self.substep_callback = None   # 녹화용: SUMO 1스텝마다 호출

    # ------------------------------------------------------------------
    # 경로 위 비신호 교차로와 그 충돌 상대 이동(foe movement) 미리 계산
    # ------------------------------------------------------------------
    def _build_junction_info(self):
        self.junctions = {}       # node -> dict
        self.ego_edge_to_j = {}   # ego 가 이 edge 끝에서 만나는 비신호 교차로
        for a, b in zip(C.ROUTE, C.ROUTE[1:]):
            ea, eb = self.net.getEdge(a), self.net.getEdge(b)
            J = ea.getToNode()
            if J.getType() == "traffic_light":
                continue
            ce = ea.getConnections(eb)[0]
            ie = J.getLinkIndex(ce)
            foes = []
            for inc in J.getIncoming():
                if inc.getID() == a or inc.getFunction():
                    continue
                for out in inc.getOutgoing():
                    for c in inc.getConnections(out):
                        if J.areFoes(ie, J.getLinkIndex(c)):
                            # 상대가 나보다 우선: 내 연결은 양보(소문자 m 등), 상대 연결은 우선(대문자 M 등)
                            prio = float(ce.getState() in "msw" and c.getState() in "MGO")
                            foes.append((inc.getID(), out.getID(), c.getViaLaneID(), prio))
            if not foes:
                continue
            # 상대 진입로 상류 edge 까지 (교차로로부터 거리 offset 포함)
            approach = []
            for f, t, via, prio in foes:
                chain = [(f, 0.0)]
                frontier = [(self.net.getEdge(f), 0.0)]
                while frontier:
                    e, off = frontier.pop()
                    off2 = off + e.getLength()
                    if off2 >= self.Rj:
                        continue
                    for p in e.getIncoming():
                        if p.getFunction() or p.getID() in C.ROUTE[:C.ROUTE.index(a) + 1]:
                            continue
                        # 상류 교차로 내부 차선 (p → e 연결부). 길면(예: 265 의 13 m) 그 위의 차가 안 보였다.
                        off3 = off2
                        for c in p.getConnections(e):
                            via = c.getViaLaneID()
                            if via:
                                li = self.net.getLane(via).getLength()
                                chain.append((via.rsplit("_", 1)[0], off2, "internal"))
                                off3 = max(off3, off2 + li)
                        chain.append((p.getID(), off3))
                        frontier.append((p, off3))
                approach.append({"from": f, "to": t, "via": via, "chain": chain, "prio": prio})
            internal = set()
            for f, t, via, prio in foes:
                internal.add(via.rsplit("_", 1)[0])  # ":333_4"
            # 내 진행 방향 (좌회전 +1, 직진 0, 우회전 -1) 과 교차로 안 내 경로 길이 (빠져나가는 데 필요한 거리)
            turn = 1.0 if ce.getDirection() in "lLt" else (-1.0 if ce.getDirection() in "rR" else 0.0)
            cross_len, lid, seen = 0.0, ce.getViaLaneID(), set()
            while lid and lid not in seen:
                seen.add(lid)
                cross_len += self.net.getLane(lid).getLength()
                nxt = [o.getViaLaneID() or o.getToLane().getID() for o in self.net.getLane(lid).getOutgoing()]
                nxt = [x for x in nxt if x and x.startswith(":")]
                lid = nxt[0] if nxt else None
            info = {"node": J.getID(), "ego_from": a, "yield": ce.getState().islower(),
                    "roundabout": J.getID() in self._roundabout_nodes(),
                    "approach": approach, "foe_internal": internal, "turn": turn, "cross_len": cross_len}
            self.junctions[J.getID()] = info
            self.ego_edge_to_j[a] = J.getID()

    def _roundabout_nodes(self):
        nodes = set()
        for r in self.net.getRoundabouts():
            nodes.update(r.getNodes())
        return nodes

    # ------------------------------------------------------------------
    # 에피소드 교통 사례
    # ------------------------------------------------------------------
    def sample_case(self, rng):
        lo, hi = self.sim["warmup"]
        nr = int(self.traffic.get("n_range", 0))
        case = {
            "sumo_seed": int(rng.integers(1, 2**31 - 1)),
            "warmup": float(np.round(rng.uniform(lo, hi), 1)),
            "ego_speed": float(np.round(rng.uniform(4.0, 12.0) * 0.5, 1)),   # 출발 속도 2~6 m/s
            "n_veh": int(round((self.traffic["n_veh"] + int(rng.integers(-nr, nr + 1))) * float(self.traffic.get("scale", 1.0)))),
            "tls_phase": [int(rng.integers(12)) for _ in C.ROUTE_TLS],
            "tls_elapsed": [float(np.round(rng.uniform(0, 1), 2)) for _ in C.ROUTE_TLS],
        }
        return case

    def _write_routes(self, case):
        if self.fleet is None:
            T = self.traffic
            self.fleet = kcity_traffic.Fleet(self.net, C.ROUTE, w_opp=T["w_opp"], w_cross=T["w_cross"],
                                             route_cost=T["route_cost"], no_left_junctions=T["no_left_junctions"])
        end = float(self.sim["warmup"][1]) + self.sim["max_time"] + 30   # 가장 긴 에피소드 기준 (경로 묶음을 한 번만 만들게 고정)
        lines = ['<routes>',
                 '  <vType id="ego" length="4.5" minGap="0" accel="5.4" decel="5.4" emergencyDecel="9"'
                 ' sigma="0" maxSpeed="30" color="230,30,30" guiShape="passenger"/>']
        lines += kcity_traffic.background_lines(self.fleet, self.traffic, case, end)
        lines.append(f'  <route id="r_ego" edges="{" ".join(C.ROUTE)}"/>')
        lines.append(f'  <vehicle id="{EGO}" type="ego" route="r_ego" depart="{case["warmup"]}"'
                     f' departSpeed="{case["ego_speed"]}" departLane="best"/>')
        lines.append('</routes>')
        with open(self._rou, "w") as f:
            f.write("\n".join(lines) + "\n")

    def _sumo_args(self, case):
        adds = list(self.add_files)
        if GUI:   # 화면 장식 (가로수·건물) — GUI 에서만, 시뮬레이션 결과에는 영향 없음
            dec = os.path.join(C.ASSET_DIR, "decor.add.xml")
            if os.path.exists(dec):
                adds.append(dec)
        T = self.traffic
        return ["-n", self.net_file, "-r", self._rou] + (["-a", ",".join(adds)] if adds else []) + [
                "--step-length", str(self.dt), "--seed", str(case["sumo_seed"]),
                "--no-step-log", "true", "--no-warnings", "true",
                # 배경 차끼리 부딪혀도 지우지 않음 (화면에서 차가 사라지면 안 됨). ego 충돌은 step() 에서 판정해 종료
                "--collision.action", "warn", "--collision.check-junctions", "true",
                "--collision.mingap-factor", "0", "--time-to-teleport", "-1",
                "--ignore-junction-blocker", str(T["junction_blocker"]),
                "--time-to-impatience", str(T["time_to_impatience"])]

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng([int(seed), 7])     # 평가 사례(default_rng(10000 + 번호))와 겹치지 않는 학습용 난수
        options = options or {}
        if "case" in options:
            if isinstance(options["case"], dict):          # 사례 dict 를 직접 줌 (GRPO 그룹, 입구 막힘 재시도)
                case = options["case"]
            else:                                          # 평가 사례 번호
                self._case_rng = np.random.default_rng(10_000 + int(options["case"]))
                case = self.sample_case(self._case_rng)
        else:
            self._case_rng = None
            case = self.sample_case(self.rng)
        self.case = case
        self._write_routes(case)
        args = self._sumo_args(case)
        if GUI and self._started:       # sumo-gui 는 traci.load 때 연결이 끊겨서, 사례마다 창을 새로 연다
            traci.close()
            self._started = False
        if not self._started:
            traci.start([sumolib.checkBinary("sumo-gui" if GUI else "sumo")] + args
                        + (["--start", "--quit-on-end", "--window-size", os.environ.get("KCITY_GUI_SIZE", "1600,1000"), "--gui-settings-file",
                            os.path.join(C.ASSET_DIR, "gui.settings.xml")] if GUI else []))
            self._started = True
        else:
            traci.load(args)
        self._route_cache.clear()

        prog = self.traffic.get("tls_program")
        for tl in getattr(C, "OTHER_TLS", []):
            traci.trafficlight.setProgram(tl, self.traffic.get("other_tls_program", prog))
        for tl, ph, el in zip(C.ROUTE_TLS, case["tls_phase"], case["tls_elapsed"]):
            if prog:
                traci.trafficlight.setProgram(tl, prog)
            n_ph = len(next(l for l in traci.trafficlight.getAllProgramLogics(tl) if l.programID == traci.trafficlight.getProgram(tl)).phases)
            traci.trafficlight.setPhase(tl, ph % n_ph)
            dur = traci.trafficlight.getPhaseDuration(tl)
            traci.trafficlight.setPhaseDuration(tl, max(0.5, dur * (1 - el)))

        # ego 가 들어올 때까지 진행 (입구가 막혀 있으면 늦게 들어온다)
        while EGO not in traci.vehicle.getIDList():
            traci.simulationStep()
            if traci.simulation.getTime() > case["warmup"] + 60:
                # 입구가 막혀 ego 가 못 들어옴 → 다른 교통으로 다시. 평가 사례면 그 사례 전용 난수로 (학습 난수를 건드리지 않음)
                if getattr(self, "_case_rng", None) is not None:
                    rng = self._case_rng
                elif "case" in options:                     # 사례 dict 를 직접 받은 경우 (GRPO 그룹): 그 사례 시드로
                    rng = np.random.default_rng([int(case["sumo_seed"]), 11])
                else:
                    rng = self.rng
                return self.reset(options={"case": self.sample_case(rng)})
        if GUI:
            traci.vehicle.setColor(EGO, (230, 30, 30, 255))
            if os.environ.get("KCITY_GUI_FULL"):     # 경로 전체를 고정 화면으로 (밀도 확인용)
                pts = [p for e in C.ROUTE for p in traci.lane.getShape(f"{e}_0")]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                m = 40.0
                traci.gui.setBoundary("View #0", min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m)
            else:
                traci.gui.trackVehicle("View #0", EGO)
                traci.gui.setZoom("View #0", float(os.environ.get("KCITY_GUI_ZOOM", 600)))
        traci.vehicle.setSpeedMode(EGO, 0)
        traci.vehicle.setLaneChangeMode(EGO, int(self.act_cfg["lane_change_mode"]))
        self.t0 = traci.simulation.getTime()
        # 진행률 분모: 출발 위치에서 도착 Edge 시작점까지 경로를 따라 잰 거리 (교차로 안 포함)
        self.route_len = max(traci.vehicle.getDistance(EGO)
                             + traci.vehicle.getDrivingDistance(EGO, C.GOAL_EDGE, 0.0), 1.0)
        self.prev_acc = 0.0
        self.prev_road = traci.vehicle.getRoadID(EGO)
        self.last_tls = None        # (tls_id, state) 정지선 직전에 본 신호
        self.y_tls, self.y_can_stop, self._yellow_crossed = None, False, False
        self.stats = {"wait_u4": 0.0, "wait_roundabout": 0.0, "wait_tls": 0.0,
                      "lane_changes": 0, "invalid_lc": 0, "yield_violations": 0,
                      "idle_time": 0.0, "free_time": 0.0, "free_dist": 0.0,
                      "queue_gap_sum": 0.0, "queue_time": 0.0,
                      "abs_da": 0.0, "n_dec": 0, "yellow_violations": 0,
                      "forced_brake_steps": 0, "stopped_time": 0.0}
        self.stats.update({f"r_{k}": 0.0 for k in reward_unified.TERMS})   # 보상 항목별 에피소드 합
        obs = self._observe()
        return obs, {"case": case}

    # ------------------------------------------------------------------
    def step(self, action):
        a = np.clip(np.asarray(action, np.float32).reshape(-1), -1.0, 1.0)
        acc = float(a[0]) * self.max_accel
        thr = self.act_cfg["lane_change_threshold"]
        lc = 1 if a[1] >= thr else (-1 if a[1] <= -thr else 0)

        lc_applied, lc_invalid = False, False
        road = traci.vehicle.getRoadID(EGO)
        lane_idx = traci.vehicle.getLaneIndex(EGO)
        lc_road = traci.vehicle.getRoadID(EGO)
        if lc != 0:
            target = lane_idx + lc
            if road.startswith(":") or not (0 <= target < self.net.getEdge(road).getLaneNumber()):
                lc_invalid = True
            else:
                traci.vehicle.changeLane(EGO, target, self.dt * self.repeat)

        collided = arrived = red = yv = yel = False
        idle_s, forced = 0.0, 0.0
        for _ in range(self.repeat):
            v = traci.vehicle.getSpeed(EGO)
            traci.vehicle.setSpeed(EGO, max(0.0, v + acc * self.dt))
            self._remember_tls()
            traci.simulationStep()
            if self.substep_callback is not None:
                self.substep_callback()
            if EGO in traci.simulation.getCollidingVehiclesIDList() or \
                    (self.sim.get("geom_collision", True) and EGO in traci.vehicle.getIDList() and self._geom_collision()):
                collided = True
                break
            if EGO not in traci.vehicle.getIDList():     # 경로 끝까지 감
                arrived = True
                break
            new_road = traci.vehicle.getRoadID(EGO)
            if new_road == "":            # 순간이동(teleport) 중 — 거의 없지만 시간초과로 처리
                self.t0 = -1e9
                break
            red = red or self._crossed_on_red(self.prev_road, new_road)
            yel = yel or self._yellow_crossed
            self._yellow_crossed = False
            yv = yv or self._entered_without_yield(self.prev_road, new_road)
            self._prev_for_brake = self.prev_road
            self.prev_road = new_road
            if new_road == C.GOAL_EDGE:
                arrived = True
                break
            if red:
                break
            self._accumulate_wait()
            idle_s += self._accumulate_idle()
            forced = max(forced, self._entry_brake(self._prev_for_brake, new_road))

        if lc != 0 and not lc_invalid and not (collided or arrived):
            if traci.vehicle.getRoadID(EGO) == lc_road:        # 같은 도로에 있을 때만 차선 번호 비교
                lc_applied = traci.vehicle.getLaneIndex(EGO) != lane_idx
                lc_invalid = not lc_applied
        self.stats["yield_violations"] += int(yv)
        self.stats["lane_changes"] += int(lc_applied)
        self.stats["invalid_lc"] += int(lc_invalid)

        elapsed = traci.simulation.getTime() - self.t0
        terminated = collided or arrived or red
        truncated = (not terminated) and elapsed >= self.sim["max_time"]

        rw = self.rw
        if not (collided or arrived) and traci.vehicle.getRoadID(EGO) == "":
            collided_obs = np.zeros(self.obs_dim, np.float32)
            info = {"collided": False, "arrived": False, "red_violation": False, "timeout": True,
                    "speed": None, "gap": None, "lane_change": lc, "lane_change_applied": False,
                    "lane_change_invalid": False, "accel": acc, "time": self.sim["max_time"],
                    "ended_by": "timeout", "episode_stats": {**self.stats, "travel_time": self.sim["max_time"]}}
            return collided_obs, 0.0, True, False, info     # 종료로 처리 (관측이 없으므로 이후 가치를 잇지 않음)
        T = self.dt * self.repeat
        if collided:
            obs, speed, gap = np.zeros(self.obs_dim, np.float32), None, None
        else:
            obs = self._observe()
            speed = traci.vehicle.getSpeed(EGO) if not arrived else None
            gap = self._lead_gap if not arrived else None
            if speed is not None and speed < 0.5:
                self.stats["stopped_time"] += T
        forced = forced if forced > float(rw.get("yield_brake", 1.0)) else 0.0
        self.stats["forced_brake_steps"] += int(forced > 0)          # (지표) 교차로 진입 순간 우선권 차를 급제동시킴
        r, terms = reward_unified.compute(rw, {
            "collided": collided, "arrived": arrived, "red": red, "truncated": truncated,
            "speed": speed, "lead_gap": gap, "lead_speed": getattr(self, "_lead_speed", None),
            "fol_gap": getattr(self, "_fol_gap", None), "fol_speed": getattr(self, "_fol_speed", None),
            "lc_applied": lc_applied, "lc_invalid": lc_invalid, "acc": acc, "prev_acc": self.prev_acc,
            "max_accel": self.max_accel, "forced_brake": forced, "idle_frac": idle_s / T,
            "ramp_wait_frac": float(speed is not None and speed < 0.5 and not collided and self.lane_offset != 0)})
        for k, v in terms.items():
            self.stats[f"r_{k}"] += v
        if not collided:
            self.stats["abs_da"] += abs(acc - self.prev_acc); self.stats["n_dec"] += 1
        self.prev_acc = acc

        info = {"collided": collided, "arrived": arrived, "red_violation": red,
                "timeout": truncated, "speed": speed, "gap": gap,
                "lane_change": lc, "lane_change_applied": lc_applied,
                "lane_change_invalid": lc_invalid, "yield_violation": yv, "yellow_violation": yel, "accel": acc, "time": elapsed}
        if terminated or truncated:
            info["ended_by"] = ("collision" if collided else "red_light" if red
                                else "arrival" if arrived else "timeout")
            info["episode_stats"] = {**self.stats, "travel_time": elapsed}
        return obs, float(r), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # 신호 위반 판정: 정지선을 넘어 교차로 안으로 들어가는 순간의 신호가 빨강이면 위반
    # ------------------------------------------------------------------
    def _remember_tls(self):
        nt = traci.vehicle.getNextTLS(EGO)
        # 노란불 규칙: 노란불이 켜진 순간(처음 본 순간) 편안한 감속(b_comf)으로 정지선 앞에 설 수 있었으면
        # 정지해야 한다. 그런데도 노란불에 정지선을 넘으면 노란불 위반 (도로교통법: 황색 = 정지선 앞 정지)
        if nt and nt[0][2] <= self.Rt and nt[0][3] in "yY":
            if self.y_tls != nt[0][0]:
                v = traci.vehicle.getSpeed(EGO); b = self.rw.get("yellow_comf_decel", 3.0)
                self.y_tls, self.y_can_stop = nt[0][0], v * 0.5 + v * v / (2 * b) < nt[0][2] - 1.0
        elif not nt or nt[0][3] not in "rR":
            self.y_tls = None
        if nt and nt[0][2] < 20.0:
            self.last_tls = (nt[0][0], nt[0][3])

    def _crossed_on_red(self, prev, new):
        if self.last_tls is None or prev.startswith(":") or not new.startswith(":"):
            return False
        tl, state = self.last_tls
        if new[1:].rsplit("_", 1)[0] != tl:
            return False
        self.last_tls = None
        if state in "yY" and self.y_tls == tl and self.y_can_stop:
            self._yellow_crossed = True
            self.stats["yellow_violations"] += 1
        return state in "rR"

    # 양보 위반: 양보해야 하는 교차로에 들어가는 순간, 직전 관측의 상대차가
    # 이미 교차로 안이거나 도착시간(거리/속도)이 yield_gap 보다 짧으면 위반
    def _entered_without_yield(self, prev, new):
        if prev.startswith(":") or not new.startswith(":"):
            return False
        node = self.ego_edge_to_j.get(prev)
        if node is None or not self.junctions[node]["yield"] or new[1:].rsplit("_", 1)[0] != node:
            return False
        g = self.rw["yield_gap"]
        return any(d <= 0.0 or (v >= 0.5 and d / v < g) for d, v, *_ in self._foe_list)   # 서 있는 상대는 제외

    @staticmethod
    def _box(vid):
        """차 몸체 직사각형의 네 꼭짓점 (위치 = 앞 범퍼 중앙, 각도 = 북쪽 기준 시계방향)"""
        x, y = traci.vehicle.getPosition(vid)
        h = np.radians(traci.vehicle.getAngle(vid))
        L, W = traci.vehicle.getLength(vid), traci.vehicle.getWidth(vid)
        f, s = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
        c = np.array([x, y]) - f * L / 2
        return [c + f * L / 2 + s * W / 2, c + f * L / 2 - s * W / 2, c - f * L / 2 - s * W / 2, c - f * L / 2 + s * W / 2]

    def _geom_collision(self):
        """ego 몸체가 다른 차 몸체와 겹치는가 (분리축 정리).
        SUMO 충돌 판정은 교차로 안에서 서로 다른 내부 차선에 있는 차끼리 겹치는 것을 놓친다
        (예: 좌회전 대기 위치에 선 ego 를 맞은편 직진 차가 뚫고 지나감). 그래서 직접 확인한다."""
        ex, ey = traci.vehicle.getPosition(EGO)
        eb = None
        for v in traci.vehicle.getIDList():
            if v == EGO:
                continue
            x, y = traci.vehicle.getPosition(v)
            if (x - ex) ** 2 + (y - ey) ** 2 > 225.0:       # 15 m 밖은 겹칠 수 없음
                continue
            eb = eb if eb is not None else self._box(EGO)
            vb = self._box(v)
            sep = False
            for P in (eb, vb):
                for i in range(4):
                    e = P[(i + 1) % 4] - P[i]
                    n = np.array([-e[1], e[0]])
                    pa, pb = [float(np.dot(n, p)) for p in eb], [float(np.dot(n, p)) for p in vb]
                    if max(pa) < min(pb) or max(pb) < min(pa):
                        sep = True
                        break
                if sep:
                    break
            if not sep:
                return True
        return False

    def _entry_brake(self, prev, new):
        """교차로에 들어가는 순간, 우선권 있는 상대(내가 양보해야 하는 차)가 나 때문에 서려면 필요한 감속 (m/s²).
        상대가 내가 충돌 지점을 빠져나가기 전에(+1 s) 도착하면, 충돌 지점 1 m 앞에 서는 감속 v²/2d 가 필요하다.
        (상대는 지금 속도 유지, 나는 지금 속도에서 2.5 m/s² 로 가속한다고 본다)
        이미 서 있는 상대는 감속이 필요 없다 → 0. (실제 감속을 재면 상대가 회전·앞차 때문에 서는 것까지 섞인다)
        관측 범위(직사각형) 안의 상대만 본다 → 정책이 볼 수 없는 차 때문에 감점받지 않는다."""
        if prev.startswith(":") or not new.startswith(":"):
            return 0.0
        v_e, out = traci.vehicle.getSpeed(EGO), 0.0
        for fid, ego_d, foe_d, ego_exit, _, _, _, ego_resp, _ in traci.vehicle.getJunctionFoes(EGO, 60.0):
            if not ego_resp or ego_d > 35.0 or not self._in_box(fid):
                continue
            v_f = traci.vehicle.getSpeed(fid)
            if v_f < 0.5:
                continue
            a_e = 2.5     # 내가 교차로를 빠져나가는 시간: 지금 속도에서 2.5 m/s² 로 가속한다고 보고 계산 (서 있다 출발하는 경우)
            t_clear = (-v_e + np.sqrt(v_e * v_e + 2 * a_e * max(ego_exit, 0.0))) / a_e
            if foe_d / v_f < t_clear + 1.0:
                out = max(out, v_f * v_f / (2.0 * max(foe_d - 1.0, 0.5)))
        return out

    def _in_box(self, vid):
        """vid 가 ego 기준 관측 직사각형(앞뒤 ex_bound, 좌우 ey_outer) 안에 있는가"""
        B = self.obs_cfg["box"]
        x0, y0 = traci.vehicle.getPosition(EGO)
        x, y = traci.vehicle.getPosition(vid)
        h = np.pi / 2.0 - np.radians(traci.vehicle.getAngle(EGO))
        dx, dy = x - x0, y - y0
        ex, ey = np.cos(h) * dx + np.sin(h) * dy, -np.sin(h) * dx + np.cos(h) * dy
        return abs(ex) <= float(B["ex_bound"]) and abs(ey) <= float(B["ey_outer"])

    def _accumulate_wait(self):
        if traci.vehicle.getSpeed(EGO) > 0.5:
            return
        road = traci.vehicle.getRoadID(EGO)
        node = road[1:].rsplit("_", 1)[0] if road.startswith(":") else self.ego_edge_to_j.get(road)
        if node in self.junctions:
            key = "wait_roundabout" if self.junctions[node]["roundabout"] else "wait_u4"
            self.stats[key] += self.dt
            return
        nt = traci.vehicle.getNextTLS(EGO)
        if nt and nt[0][2] < 60.0:
            self.stats["wait_tls"] += self.dt

    def _stop_reason(self):
        """멈출 이유가 있는지와 '앞이 비었는지' 를 본다 (지표용).
        반환: (멈출 이유 있음, 자유 주행 구간)"""
        v_road = traci.vehicle.getRoadID(EGO)
        lead = traci.vehicle.getLeader(EGO, 60.0)
        gap = None if lead is None or lead[0] == "" else lead[1]
        nt = traci.vehicle.getNextTLS(EGO)
        tls_d = nt[0][2] if nt else 1e9
        tls_stop = bool(nt) and nt[0][3] in "rRyY" and tls_d < self.rw.get("idle_tls_dist", 8.0)
        if v_road.startswith(":"):
            j_d = 0.0 if v_road[1:].rsplit("_", 1)[0] in self.junctions else 1e9
        elif v_road in self.ego_edge_to_j:
            j_d = traci.lane.getLength(traci.vehicle.getLaneID(EGO)) - traci.vehicle.getLanePosition(EGO)
        else:
            j_d = 1e9
        # 사람 운전자 기준: 앞차 6m 안(정지 줄), 정지선 idle_tls_dist 안, 양보선 8m 안에서만 서 있어도 된다
        j_stop = j_d < 8.0
        cg = self.rw.get("idle_junction_clear_gap")
        if j_stop and cg is not None:
            # 양보선에서 기다려도 되는 건 상대차가 가까이 있거나(도착시간 < cg 초) 교차로 너머가 막혔을 때뿐
            foe_near = any(d <= 0.0 or d / max(v, 0.1) < cg for d, v, *_ in getattr(self, "_foe_list", []))
            exit_blocked = gap is not None and gap < j_d + 20.0 and traci.vehicle.getSpeed(lead[0]) < 1.0
            j_stop = foe_near or exit_blocked
        reason = (gap is not None and gap < 6.0) or tls_stop or j_stop
        free = (gap is None or gap > 50.0) and tls_d > 50.0 and j_d > 40.0
        return reason, free

    def _accumulate_idle(self):
        v = traci.vehicle.getSpeed(EGO)
        reason, free = self._stop_reason()
        if free:
            self.stats["free_time"] += self.dt          # 앞이 빈 구간에서의 속도 → 평균 자유주행 속도
            self.stats["free_dist"] += v * self.dt
        if v < 0.5:
            lead = traci.vehicle.getLeader(EGO, 30.0)
            if lead is not None and lead[0] and traci.vehicle.getSpeed(lead[0]) < 0.5:
                self.stats["queue_gap_sum"] += lead[1] * self.dt   # 정지 줄에서 앞차와의 간격
                self.stats["queue_time"] += self.dt
        if v < 0.5 and not reason:
            self.stats["idle_time"] += self.dt          # 이유 없이 서 있음
            return self.dt
        return 0.0

    # ------------------------------------------------------------------
    # 관측
    # ------------------------------------------------------------------
    def _route_of(self, vid):
        r = self._route_cache.get(vid)
        if r is None:
            r = traci.vehicle.getRoute(vid)
            self._route_cache[vid] = r
        return r

    def _observe(self):
        W, vmax = self.W, self.vmax
        o = np.zeros(self._rdim, np.float32)
        v = traci.vehicle.getSpeed(EGO)
        o[0] = v / vmax
        road = traci.vehicle.getRoadID(EGO)
        internal = road.startswith(":")
        pos = traci.vehicle.getLanePosition(EGO)
        idx = traci.vehicle.getLaneIndex(EGO)
        n_lanes = 1 if internal else self.net.getEdge(road).getLaneNumber()
        cap = W / self.obs_cfg["density_veh_length"]

        best = {}
        if not internal:
            for b in traci.vehicle.getBestLanes(EGO):
                best[b[0]] = b
        self._lead_gap, self._lead_speed, self._fol_gap, self._fol_speed = None, None, None, None
        for k, off in enumerate([2, 1, 0, -1, -2]):
            j = idx + off
            base = 1 + 4 * k
            if not (0 <= j < n_lanes):
                o[base:base + 4] = [1.0, 1.0, -1.0, -1.0]
                o[21 + k] = -1.0
                o[26 + k] = 1.0
                continue
            lead_d, lead_v, fol_d, fol_v, n_ahead = None, None, None, None, 0
            if off == 0:
                L = traci.vehicle.getLeader(EGO, W)
                if L and L[0]:
                    lead_d, lead_v = L[1], traci.vehicle.getSpeed(L[0])
                    self._lead_gap, self._lead_speed = L[1], lead_v
                F = traci.vehicle.getFollower(EGO, W)
                if F and F[0]:
                    fol_d, fol_v = F[1] + traci.vehicle.getMinGap(F[0]), traci.vehicle.getSpeed(F[0])   # 범퍼 간 간격
                self._fol_gap, self._fol_speed = fol_d, fol_v
            lane_id = traci.vehicle.getLaneID(EGO) if off == 0 else f"{road}_{j}"
            for vid in traci.lane.getLastStepVehicleIDs(lane_id):
                if vid == EGO:
                    continue
                d = traci.vehicle.getLanePosition(vid) - pos
                if 0 < d <= W:
                    n_ahead += 1
                if off != 0:
                    if d > 0 and (lead_d is None or d - 4.5 < lead_d):
                        lead_d, lead_v = max(d - 4.5, 0.0), traci.vehicle.getSpeed(vid)
                    elif d <= 0 and (fol_d is None or -d - 4.5 < fol_d):
                        fol_d, fol_v = max(-d - 4.5, 0.0), traci.vehicle.getSpeed(vid)
            o[base] = 1.0 if lead_d is None else min(lead_d, W) / W
            o[base + 1] = 1.0 if lead_v is None else np.clip((lead_v - v) / vmax, -1, 1)
            o[base + 2] = -1.0 if fol_d is None else -min(fol_d, W) / W
            o[base + 3] = -1.0 if fol_v is None else np.clip((fol_v - v) / vmax, -1, 1)
            if internal:
                o[21 + k] = 1.0
            else:
                b = best.get(lane_id)
                o[21 + k] = 0.0 if b is None else np.clip((b[1] - pos) / W, 0, 1)
            o[26 + k] = min(n_ahead / cap, 1.0)

        self.lane_offset = 0                      # 경로를 따라가려면 옮겨야 할 차선 수 (왼쪽 +), SUMO bestLanes
        if not internal:
            cur = best.get(traci.vehicle.getLaneID(EGO))
            self.lane_offset = 0 if cur is None else int(cur[3])
            o[31] = np.clip(self.lane_offset / 2.0, -1, 1)

        # 신호
        nt = traci.vehicle.getNextTLS(EGO)
        if nt and nt[0][2] <= self.Rt:
            st = nt[0][3]
            o[32] = nt[0][2] / self.Rt
            o[33] = float(st in "rR")
            if st in "yY" and self.obs_cfg.get("yellow_obs", "flag") == "remaining":
                # 노란불 남은 시간 비율 (사람도 노란불이 언제 켜졌는지 기억한다). 0 이면 노랑 아님
                rem = traci.trafficlight.getNextSwitch(nt[0][0]) - traci.simulation.getTime()
                o[34] = float(np.clip(rem / self.obs_cfg.get("yellow_time", 3.0), 0.05, 1.0))
            else:
                o[34] = float(st in "yY")
        else:
            o[32] = 1.0

        # 비신호 교차로와 충돌 상대
        node, dist = None, None
        if internal:
            nd = road[1:].rsplit("_", 1)[0]
            if nd in self.junctions:
                node, dist = nd, 0.0
        elif road in self.ego_edge_to_j:
            d = traci.lane.getLength(traci.vehicle.getLaneID(EGO)) - pos
            if d <= self.Rj:
                node, dist = self.ego_edge_to_j[road], d
        nf = int(self.obs_cfg["n_foes"])
        foes = []
        if node is None:
            o[35] = 1.0
        else:
            J = self.junctions[node]
            o[35] = dist / self.Rj
            o[36] = float(J["roundabout"])
            o[37] = float(internal)
            foes = self._foes(J)
        for i in range(nf):
            b = 38 + self.k_foe * i
            if i < len(foes):
                d = foes[i][0]
                # 교차로 밖: 교차로까지 거리 / W_j (0~1).  교차로 안: -0.2 ~ -1 (안으로 들어온 거리 20 m 에서 -1)
                #   → 정지선에서 기다리는 차(0 근처)와 교차로 안에서 내 길을 막고 선 차를 구분한다
                o[b] = d / self.Rj if d >= 0 else -(0.2 + 0.8 * min(-d / 20.0, 1.0))
                o[b + 1] = foes[i][1] / vmax
                k = 2
                if self.obs_cfg.get("foe_priority", False):
                    o[b + k] = foes[i][2]       # 1: 나보다 우선 (정지선에 서 있어도 곧 출발할 수 있음)
                    k += 1
                if self.jd:                     # 교차로까지 도착 시간 / 10 s (교차로 안이면 0)
                    o[b + k] = 0.0 if d < 0 else min(d / max(foes[i][1], 0.5) / 10.0, 1.0)
            else:
                o[b] = 1.0
                o[b + 1] = 0.0
                if self.jd:
                    o[b + self.k_foe - 1] = 1.0
        self._foe_list = foes
        self._junction = (node, dist)
        if self.jd:   # 다음 교차로: 내 진행 방향 (+1 좌 / 0 직 / -1 우), 교차로 통과 거리 / 50 m
            Jn = self.junctions.get(node) if node is not None else None
            o[38 + self.k_foe * nf] = Jn["turn"] if Jn else 0.0
            o[39 + self.k_foe * nf] = min(Jn["cross_len"] / 50.0, 1.0) if Jn else 0.0
        o[self._rdim - 1] = min((traci.simulation.getTime() - self.t0) / self.sim["max_time"], 1.0)
        o = np.clip(o, -1.0, 1.0)
        self._route_obs = o
        if self.obs_type == "box":
            return self._observe_box(v)
        return o

    def _observe_box(self, v):
        """직사각형 관측 (37차원). ego 좌표계(앞 +x, 왼쪽 +y)에서 앞뒤 ex_bound, 좌우 ey_outer 안의 차량만 본다.

          ego (4)        : 속도 / vmax,  경로 진행률 (주행 거리 / 경로 길이),  sin(heading),  cos(heading)
          격자 6칸 × 5    : 앞/뒤 × 좌/중/우 칸마다 가장 가까운 1대
                           [직선거리 / R,  상대속도 x / vmax,  상대속도 y / vmax,  sin(방위각),  cos(방위각)]
                           (차가 없는 칸은 0)
          목표 차선 (2)   : 경로를 따라가려면 옮길 방향 (+1 왼쪽, -1 오른쪽, 0 유지),  옮길 차선 수 / 3
          신호등 유무 (1) : 경로 위 다음 신호등이 앞쪽 관측 범위(ex_bound) 안에 있으면 1
        """
        B = self.box
        R, vmax = float(B["radius"]), float(B["vmax"])
        ey_mid, ey_out, ex_b = float(B["ey_mid"]), float(B["ey_outer"]), float(B["ex_bound"])
        ex0, ey0 = traci.vehicle.getPosition(EGO)
        h = np.pi / 2.0 - np.radians(traci.vehicle.getAngle(EGO))     # SUMO 각도(북 0, 시계) → 수학 각도(동 0, 반시계)
        ch, sh = np.cos(h), np.sin(h)
        evx, evy = v * ch, v * sh
        best = [None] * 6
        lim2 = ex_b * ex_b + ey_out * ey_out
        for vid in traci.vehicle.getIDList():
            if vid == EGO:
                continue
            x, y = traci.vehicle.getPosition(vid)
            dx, dy = x - ex0, y - ey0
            d2 = dx * dx + dy * dy
            if d2 > lim2:
                continue
            ex, ey = ch * dx + sh * dy, -sh * dx + ch * dy                # ego 좌표계 (앞 +x, 왼쪽 +y)
            if abs(ex) > ex_b or abs(ey) > ey_out:
                continue
            col = 0 if ey > ey_mid else (2 if ey < -ey_mid else 1)        # 좌 / 중 / 우
            sec = (0 if ex > 0 else 3) + col                               # 앞 0~2, 뒤 3~5
            dist = float(np.sqrt(d2))
            if best[sec] is None or dist < best[sec][0]:
                best[sec] = (dist, vid, ex, ey)
        o = np.zeros(self.obs_dim, np.float32)
        o[0] = v / vmax
        o[1] = min(traci.vehicle.getDistance(EGO) / self.route_len, 1.0)
        o[2], o[3] = np.sin(h), np.cos(h)
        for sec, b in enumerate(best):
            if b is None:
                continue
            dist, vid, ex, ey = b
            ov = traci.vehicle.getSpeed(vid)
            oh = np.pi / 2.0 - np.radians(traci.vehicle.getAngle(vid))
            rx, ry = ov * np.cos(oh) - evx, ov * np.sin(oh) - evy
            rvx, rvy = ch * rx + sh * ry, -sh * rx + ch * ry
            bear = np.arctan2(ey, ex)
            k = 4 + 5 * sec
            o[k:k + 5] = [min(dist / R, 1.0), rvx / vmax, rvy / vmax, np.sin(bear), np.cos(bear)]
        off = self.lane_offset
        o[34] = float(np.sign(off))
        o[35] = min(abs(off) / 3.0, 1.0)
        nt = traci.vehicle.getNextTLS(EGO)
        o[36] = float(bool(nt) and nt[0][2] <= ex_b)
        return np.clip(o, -1.0, 1.0)

    def _foes(self, J):
        """교차로 J 에서 ego 와 경로가 겹치는 차량: (교차로까지 거리, 속도) 가까운 순."""
        out = {}
        for ap in J["approach"]:
            for e, off, *kind in ap["chain"]:
                for vid in traci.edge.getLastStepVehicleIDs(e):
                    if vid == EGO:
                        continue
                    r = self._route_of(vid)
                    try:
                        i = traci.vehicle.getRouteIndex(vid)     # 경로에서 지금 지나는 위치 (경로가 같은 도로를 여러 번 지남)
                        k = r.index(ap["from"], i)
                    except ValueError:
                        continue
                    if k + 1 >= len(r) or r[k + 1] != ap["to"]:
                        continue
                    d = traci.lane.getLength(traci.vehicle.getLaneID(vid)) \
                        - traci.vehicle.getLanePosition(vid) + off
                    if d <= self.Rj and d < out.get(vid, (1e9,))[0]:
                        out[vid] = (d, traci.vehicle.getSpeed(vid), ap["prio"])
        for il in J["foe_internal"]:
            for vid in traci.edge.getLastStepVehicleIDs(il):
                if vid != EGO:     # 교차로 안: 거리 = -(안으로 들어온 거리) (음수)
                    out[vid] = (-max(traci.vehicle.getLanePosition(vid), 0.01), traci.vehicle.getSpeed(vid), 1.0)   # 교차로 안 = 먼저 보냄
        if self.obs_cfg.get("foe_sort", "distance") == "tta":
            return sorted(out.values(), key=lambda dv: dv[0] / max(dv[1], 0.5))
        return sorted(out.values(), key=lambda dv: (dv[0], dv[1]))

    # ------------------------------------------------------------------
    def close(self):
        if self._started:
            try:
                traci.close()
            except Exception:
                pass
            self._started = False
