"""규칙 기반 전문가 (IDM 없음) — BC·DAgger 정답 라벨과 오프라인 데이터셋을 만든다.
어느 SUMO 지도에서나 쓰도록 SUMO 가 주는 정보만 사용.

    expert = KCityExpert()        # = RuleExpert
    a = expert(obs, env)          # env 내부(SUMO) 정보를 직접 읽는다

규칙 (위에서부터 계산해서 가장 작은 가속도를 고른다)
  1. 목표속도 : 목표속도보다 느리면 가속, 빠르면 감속          a = clip((v_des - v) / 2, -b, a_acc)
  2. 앞차     : 원하는 간격 = 정지 간격 s_stop + 시간 간격 T × v
               a = k_gap × (간격 - 원하는 간격) + k_vel × (앞차속도 - v)
               간격이 정지 간격보다 좁으면 최대 감속
  3. 정지선   : 서야 하는 선(빨간불·노란불·양보)까지 거리 d 에서 필요한 감속 v² / 2d 로 감속
  4. 양보     : SUMO 의 통행 우선권(getJunctionFoes) 으로 '내가 양보해야 하는 차' 만 본다.
               그 차가 이미 충돌 지점에 있거나, '내가 충돌 지점을 빠져나가는 시간 + margin' 안에 오면 정지선에 선다.
               (상대는 a_foe 로, 나는 a_acc 로 가속한다고 보고 계산)
               이미 교차로 안에서 충돌 지점 10 m 안에 있는 차, 그리고 내 경로와 만나는 교차로 내부 차선 위의 차는
               우선권과 상관없이 먼저 보낸다 (getJunctionFoes 가 교차로 안의 차를 빠뜨리는 경우 보완).
               getJunctionFoes 가 상대를 빠뜨리는 경우가 있어, 지도에서 '내 연결과 만나는 연결' 의 진입 차선(상류 look m)도
               직접 본다. 내가 우선(M)·상대가 양보(m) 인 경우만 빼고 모두 양보 대상.
               양보 표지(m) 교차로에 다가갈 때는 항상 설 수 있는 속도 sqrt(v_app² + 2·b·d) 이하로.
  5. 교착 풀기: wait_max 초 넘게 기다렸고 기다리는 상대가 모두 서 있으면 천천히(creep_v) 들어간다.
  6. 출구 막힘: 교차로 바로 너머 앞차가 서 있어 빠져나갈 자리가 없으면 들어가지 않는다.
  7. 차선     : 경로를 따라가려면 옮겨야 할 때만 (env.lane_offset, SUMO bestLanes). 옮겨 갈 차선의 앞차·뒤차 간격이 충분할 때만 옮기고,
               앞차가 가까우면 그 차에 맞춰 속도를 줄이며 기다린다.
  8. 딜레마 구간: 최대 감속으로도 정지선 앞에 못 서면 멈추지 않고 그대로 통과한다.
  10. 회전 속도: 교차로 안 내 차선의 제한속도(회전 반경으로 정해짐)에 맞춰 미리 감속하고, 교차로 안에서도 지킨다.
  11. 가벼운 감속 허용: 상대가 ok_decel(1.5 m/s²) 이하의 감속으로 충돌 지점 앞에 설 수 있으면 들어간다
      (천천히 기어오는 줄 앞에서 머리를 들이미는 실제 운전. 보상의 양보 위반 판정 기준과 같은 생각)
  9. 교차로 안에 서 있는 차의 몸체가 내 궤적에서 3 m 안이면 (SUMO 연결 정보와 상관없이) 기다리고, 교착 풀기로도 들어가지 않는다.
"""
import numpy as np

from env.kcity_env import EGO, traci


class RuleExpert:
    def __init__(self, v_des=17.0, a_acc=3.0, b=3.0, b_max=5.4, s_stop=4.0, T=1.2, k_gap=0.25, k_vel=0.6,
                 gap_accept=1.5, a_foe=0.3, margin=0.5, look=100.0, v_app=12.0, wait_max=2.0, creep_v=2.0,
                 cap_always=False, clear_check=True, commit=True, turn_fac=1.0, noise=0.0, seed=0, use_yield=True, ok_decel=1.5):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.rng = np.random.default_rng(seed)
        self.waited = 0.0

    # ---- 규칙 1, 2 ----
    def _follow(self, v, gap, v_l):
        a = np.clip((self.v_des - v) / 2.0, -self.b, self.a_acc)
        if gap is not None:
            if gap < self.s_stop and v > 0.1:
                return -self.b_max
            a_l = self.k_gap * (gap - self.s_stop - self.T * v) + self.k_vel * (v_l - v)
            a = min(a, a_l)
        return a

    def _my_conn(self, env, road):
        route = traci.vehicle.getRoute(EGO)
        if road not in route or route.index(road) + 1 >= len(route):
            return None
        a, b = env.net.getEdge(road), env.net.getEdge(route[route.index(road) + 1])
        c = a.getConnections(b)
        return c[0] if c else None

    def _approach_lanes(self, env, road):
        """내 연결과 만나는 연결로 들어오는 차선들 (상류 look m 까지): [(lane id, 교차로까지 남은 거리 보정)].
        내가 우선(M) 이고 상대가 양보(m) 인 연결은 뺀다 → 나머지는 모두 양보 대상."""
        cache = self.__dict__.setdefault("_appr_cache", {})
        if road in cache:
            return cache[road]
        out = []
        me = self._my_conn(env, road)
        if me is not None:
            j = me.getFrom().getToNode()
            for e in j.getIncoming():
                if e.getID().startswith(":") or e == me.getFrom():
                    continue
                for l in e.getLanes():
                    foes = [c for c in l.getOutgoing() if c.getViaLaneID() and j.areFoes(me.getJunctionIndex(), c.getJunctionIndex())
                            and not (me.getState() in "MGO" and c.getState() in "msw")]
                    if not foes:
                        continue
                    major = me.getState() in "msw" and any(c.getState() in "MGO" for c in foes)   # 상대가 나보다 우선
                    to = frozenset(c.getTo().getID() for c in foes)    # 이 진입 차선에서 나와 만나는 진행 방향(다음 edge)
                    key = (e.getID(), to)
                    stack = [(l, 0.0)]
                    while stack:                          # 상류로 look m 까지 거슬러 올라감
                        ln, off = stack.pop()
                        out.append((ln.getID(), off, major, key))
                        if off + ln.getLength() < self.look:
                            for inc in ln.getIncoming():
                                if not inc.getID().startswith(":") and inc.getEdge().getToNode() != j:
                                    stack.append((inc, off + ln.getLength()))
                                    # 상류 교차로 안(내부 차선)에 있는 차도 본다: 일반 도로만 보면 교차로를 지나는 1~2 초 동안 안 보임
                                    for c in inc.getOutgoing():
                                        if c.getToLane() == ln and c.getViaLaneID():
                                            via = env.net.getLane(c.getViaLaneID())
                                            out.append((via.getID(), off + ln.getLength(), major, key))
        cache[road] = out
        return out

    def _foe_lanes(self, env, road):
        """지금 edge 에서 경로의 다음 edge 로 가는 연결과 서로 만나는(foe) 연결들의 (내부 차선 조각 전부, 출구 차선들)."""
        cache = self.__dict__.setdefault("_foe_cache", {})
        if road in cache:
            return cache[road]
        out, outs = [], set()
        route = traci.vehicle.getRoute(EGO)
        net = env.net
        if road in route and route.index(road) + 1 < len(route):
            a, b = net.getEdge(road), net.getEdge(route[route.index(road) + 1])
            mine = a.getConnections(b)
            j = a.getToNode()
            if mine:
                me = mine[0]
                for e in j.getIncoming():
                    if e.getID().startswith(":") or e == a:
                        continue
                    for l in e.getLanes():
                        for c in l.getOutgoing():
                            if c.getViaLaneID() and j.areFoes(me.getJunctionIndex(), c.getJunctionIndex()):
                                outs.add(c.getToLane().getID())
                                lid = c.getViaLaneID()
                                while lid:
                                    out.append(lid)
                                    # 좌회전 등은 교차로 안에서 여러 조각(내부 정지 위치)으로 나뉜다: 다음 조각 = 내부 차선 연결의 via
                                    nxt = [o.getViaLaneID() or o.getToLane().getID() for o in net.getLane(lid).getOutgoing()]
                                    nxt = [x for x in nxt if x and x.startswith(":") and x not in out]
                                    lid = nxt[0] if nxt else None
        cache[road] = (sorted(set(out)), sorted(outs - {l.getID() for l in net.getEdge(route[route.index(road) + 1]).getLanes()}
                                               if road in route and route.index(road) + 1 < len(route) else outs))
        return cache[road]

    @staticmethod
    def _heads_to(vid, e_in, to):
        """상대가 e_in 으로 교차로에 들어와 내 연결과 만나는 방향(to)으로 가는가 (방향지시등에 해당하는 정보).
        같은 진입 차선이라도 나와 안 만나는 쪽으로 도는 차는 기다리지 않는다 (예: 내가 우회전할 때 왼쪽 도로에서 좌회전하는 차)."""
        R, k = traci.vehicle.getRoute(vid), max(traci.vehicle.getRouteIndex(vid), 0)
        for i in range(k, len(R) - 1):
            if R[i] == e_in:
                return R[i + 1] in to
        return False

    def _t(self, v, a, d):
        """속도 v 에서 가속도 a 로 d m 가는 시간"""
        return (-v + np.sqrt(v * v + 2 * a * max(d, 0.0))) / a

    def _conflict(self, t_f, t_fc, t_ea, t_ee):
        """상대가 (가장 이르게) t_f 에 도착해 t_fc 에 빠져나가고, 내가 (가장 이르게) t_ea 에 도착해 t_ee 에 빠져나갈 때 겹치는가"""
        if self.clear_check and t_fc + self.margin < t_ea:      # 내가 닿기 전에 상대가 지나감
            return False
        return t_f < max(self.gap_accept, t_ee + self.margin)

    def _upcoming(self, env):
        """경로를 따라 look m 안에 있는 교차로들: [(교차로로 들어가는 edge, 그 edge 끝 정지선까지 거리)]"""
        route, k = traci.vehicle.getRoute(EGO), traci.vehicle.getRouteIndex(EGO)
        road = traci.vehicle.getRoadID(EGO)
        out = []
        if not road.startswith(":"):
            out.append((road, traci.lane.getLength(traci.vehicle.getLaneID(EGO)) - traci.vehicle.getLanePosition(EGO)))
        for e in route[k + 1:len(route) - 1]:       # 마지막 edge(도착) 끝은 교차로가 아님
            if out and out[-1][1] >= self.look:
                break
            d = traci.vehicle.getDrivingDistance(EGO, e, env.net.getEdge(e).getLength())
            if d < 0:
                break
            out.append((e, d))
        if out and road == route[-1]:
            out = []
        return [x for x in out if x[1] < self.look]

    def _path_pts(self, env, a, b):
        """a → b 연결이 교차로 안에서 지나는 궤적 점들 (1 m 간격), 그리고 그 내부 차선 id 들"""
        cache = self.__dict__.setdefault("_pp_cache", {})
        if (a, b) not in cache:
            net = env.net; ea, eb = net.getEdge(a), net.getEdge(b)
            cs = ea.getOutgoing().get(eb)
            pts, lanes = [], []
            if cs:
                lid = cs[0].getViaLaneID()
                while lid:
                    lanes.append(lid)
                    sh = net.getLane(lid).getShape()
                    for (x0, y0), (x1, y1) in zip(sh[:-1], sh[1:]):
                        k = max(int(np.hypot(x1 - x0, y1 - y0)), 1)
                        pts += [(x0 + (x1 - x0) * t / k, y0 + (y1 - y0) * t / k) for t in range(k + 1)]
                    nxt = [o.getViaLaneID() or o.getToLane().getID() for o in net.getLane(lid).getOutgoing()]
                    nxt = [x for x in nxt if x and x.startswith(":") and x not in lanes]
                    lid = nxt[0] if nxt else None
            cache[(a, b)] = (np.array(pts) if pts else np.zeros((0, 2)), set(lanes), ea.getToNode().getInternal(), lanes[0] if lanes else None,
                             sum(net.getLane(l).getLength() for l in lanes))
        return cache[(a, b)]

    def _blockers(self, env, a, b):
        """교차로 안에 서 있거나 느린 차 중 몸체가 내 궤적에서 3 m 안에 걸친 차들의 위치 (SUMO 연결 정보가 아니라 실제 위치로 판단:
        맞은편 좌회전 차의 교차로 안 대기 위치가 내 좌회전 궤적과 겹치는데 SUMO 는 서로 만나지 않는 연결로 보는 경우가 있다)"""
        pts, mine, internal, _, _ = self._path_pts(env, a, b)
        out = []
        if not len(pts):
            return out
        for lid in internal:
            if lid in mine:
                continue
            for vid in traci.lane.getLastStepVehicleIDs(lid):
                if vid == EGO or traci.vehicle.getSpeed(vid) > 2.0:
                    continue
                x, y = traci.vehicle.getPosition(vid)
                h = np.radians(traci.vehicle.getAngle(vid)); L = traci.vehicle.getLength(vid)
                body = np.array([(x - np.sin(h) * L * f, y - np.cos(h) * L * f) for f in (0.0, 0.5, 1.0)])   # 앞·가운데·뒤
                if np.min(np.linalg.norm(pts[None, :, :] - body[:, None, :], axis=2)) < 3.0:
                    out.append((x, y))
        return out

    def _check(self, env, road, d_line, v, jfs):
        """교차로 하나(road 끝)에서 내가 기다려야 할 상대들의 속도 목록과, 움직이는 상대가 보이는지"""
        waiting_for, seen = [], False
        self._why = []
        for f in jfs:
            fid, ego_d, foe_d, ego_exit, foe_exit, _, _, ego_resp, foe_resp = f
            v_f = traci.vehicle.getSpeed(fid)
            # 이미 교차로 안에 들어와 충돌 지점 가까이 있는 차는 우선권과 상관없이 먼저 보낸다
            if traci.vehicle.getRoadID(fid).startswith(":") and foe_d < 10.0:
                waiting_for.append(v_f); self._why.append(('jf_in', fid, round(foe_d, 1), round(v_f, 1)))
                continue
            if not ego_resp:            # 상대가 나에게 양보하는 관계 → 무시
                continue
            if self.ok_decel and v_f * v_f / (2 * self.ok_decel) < foe_d - 3.0:
                continue                # 상대가 가벼운 감속(ok_decel)으로 충돌 지점 앞에 설 수 있으면 들어간다 (기어오는 줄 앞 등)
            seen = seen or v_f > 0.3
            # 상대는 지금 속도에서 a_foe 로 가속한다고 본다 (서 있던 차가 출발하는 경우 대비), 빠져나가는 시간은 지금 속도 유지
            t_f, t_fc = self._t(v_f, self.a_foe, foe_d), (foe_exit + 1.0) / max(v_f, 0.5)
            # 나는 지금 속도에서 a_acc 로 가속한다고 본다 (가장 이른 시각)
            t_ea, t_ee = self._t(v, self.a_acc, ego_d), self._t(v, self.a_acc, ego_exit)
            if foe_d <= 0.5 or self._conflict(t_f, t_fc, t_ea, t_ee):
                waiting_for.append(v_f); self._why.append(('jf', fid, round(foe_d, 1), round(v_f, 1), round(t_f, 1), round(t_ee, 1)))
        # getJunctionFoes 가 다가오는 상대를 빠뜨릴 때가 있다 → 지도에서 구한 상대 진입 차선을 직접 본다
        # 교차로를 빠져나가는 거리 = 실제 교차로 안 궤적 길이 + 차 길이 (우회전은 짧고 좌회전은 길다)
        route_ = traci.vehicle.getRoute(EGO)
        L_cross = 15.0
        if road in route_ and route_.index(road) + 1 < len(route_):
            L_cross = self._path_pts(env, road, route_[route_.index(road) + 1])[4] + 4.5
        t_ea, t_ee = self._t(v, self.a_acc, d_line), self._t(v, self.a_acc, d_line + L_cross)
        for lid, off, major, (e_in, to) in self._approach_lanes(env, road):
            for vid in traci.lane.getLastStepVehicleIDs(lid):
                if vid == EGO or not self._heads_to(vid, e_in, to):
                    continue
                d_f = traci.lane.getLength(lid) - traci.vehicle.getLanePosition(vid) + off
                v_f = traci.vehicle.getSpeed(vid)
                if v_f <= 0.3:          # 서 있는 차: 나보다 우선이고 정지선 바로 앞일 때만 (곧 출발)
                    if major and d_f < 5.0:
                        waiting_for.append(v_f); self._why.append(('ap_stop', vid, lid, round(d_f, 1)))
                    continue
                seen = True
                if self.ok_decel and v_f * v_f / (2 * self.ok_decel) < d_f - 3.0:
                    continue
                t_f, t_fc = self._t(v_f, self.a_foe, d_f), (d_f + 15.0) / max(v_f, 0.5)
                if self._conflict(t_f, t_fc, t_ea, t_ee):
                    waiting_for.append(v_f); self._why.append(('ap', vid, lid, round(d_f, 1), round(v_f, 1), round(t_f, 1), round(t_ee, 1)))
        # getJunctionFoes 는 이미 교차로 안(내부 차선)에 들어간 차를 빠뜨릴 때가 있다 → 내 경로와 만나는 내부 차선 위의 차는 먼저 보낸다
        internal, outs = self._foe_lanes(env, road)
        for lid in internal:
            for vid in traci.lane.getLastStepVehicleIDs(lid):
                if vid != EGO:
                    waiting_for.append(traci.vehicle.getSpeed(vid)); self._why.append(('int', vid, lid))
        # 교차로를 막 빠져나간 상대가 출구에서 서면 꼬리가 아직 교차로 안에 걸쳐 있다 → 빠질 때까지 기다린다
        for lid in outs:
            for vid in traci.lane.getLastStepVehicleIDs(lid):
                if vid != EGO and traci.vehicle.getLanePosition(vid) < traci.vehicle.getLength(vid) + 1.0:
                    waiting_for.append(traci.vehicle.getSpeed(vid)); self._why.append(('out', vid, lid))
        # 교차로 안에 서 있는 차가 내 궤적을 막고 있으면 기다린다 (교착 풀기로도 들어가지 않음)
        route = traci.vehicle.getRoute(EGO)
        self._hard = 0
        if road in route and route.index(road) + 1 < len(route):
            blk = self._blockers(env, road, route[route.index(road) + 1])
            waiting_for += [0.0] * len(blk); self._hard = len(blk); self._why += [('blk',)] * len(blk)
        return waiting_for, seen

    # ---- 규칙 3 ----
    def _stop_at(self, v, d):
        d = d - 1.0
        if d <= 0.3:
            return -self.b_max if v > 0.01 else 0.0        # 정지선에서는 완전히 선다 (0.1 m/s 로 기어서 넘어가지 않게)
        v_ok = np.sqrt(2 * self.b * d)          # 이 속도 이하면 편안한 감속(b)으로 정지선 앞에 설 수 있음
        if v < v_ok - 0.5:                      # 정지선이 아직 멀면 그 속도까지는 다가간다
            return min(self.a_acc, v_ok - 0.5 - v)
        return -min(v * v / (2 * d), self.b_max)

    def __call__(self, obs, env):
        env = getattr(env, "unwrapped", env)
        if env.stats.get("n_dec", 0) == 0:          # 새 에피소드 첫 스텝: 이전 에피소드의 대기 시간 초기화
            self.waited = 0.0
        dt = env.dt * env.repeat
        v = traci.vehicle.getSpeed(EGO)
        L = traci.vehicle.getLeader(EGO, 100.0)
        gap, v_l = (L[1], traci.vehicle.getSpeed(L[0])) if L and L[0] else (None, None)
        a = self._follow(v, gap, v_l)

        # 신호 (신호 있는 지도용)
        nt = traci.vehicle.getNextTLS(EGO)
        if nt:
            _, _, d, st = nt[0]
            if st in "rR" or (st in "yY" and v * v / (2 * self.b) < d - 1.0):
                a = min(a, self._stop_at(v, d))

        # ---- 규칙 4, 5, 6, 8: 양보 — 경로를 따라 look m 안의 교차로를 모두 본다 (짧은 도로로 붙은 교차로 대비) ----
        lines = self._upcoming(env) if self.use_yield else []   # [(교차로로 들어가는 edge, 정지선까지 거리)]  (use_yield=False: 양보 안 함, 데이터 다양화용)
        jfs = traci.vehicle.getJunctionFoes(EGO, self.look) if lines else []
        stop_d, all_wait, hard = None, [], 0
        self.why = None
        for n, (road, d_line) in enumerate(lines):
            d_next = lines[n + 1][1] if n + 1 < len(lines) else 1e9
            mine = [f for f in jfs if d_line - 0.5 <= f[1] < d_next - 0.5]   # 이 교차로 안의 충돌 지점
            waiting_for, seen = self._check(env, road, d_line, v, mine)
            must_wait = bool(waiting_for)
            # 교차로 너머에 설 자리가 없으면 들어가지 않음 (가장 가까운 교차로만)
            if n == 0 and gap is not None and v_l < 1.0 and gap - d_line < 8.0 and d_line < 25.0:
                must_wait = True
            me = self._my_conn(env, road)
            minor = me is not None and me.getState() in "msw"
            # 회전 속도: 교차로 안 내 차선의 제한속도(회전 반경으로 정해짐)에 맞춰 미리 감속 (ego 는 SUMO 속도 제한이 꺼져 있음)
            if me is not None and me.getViaLaneID():
                v_turn = env.net.getLane(me.getViaLaneID()).getSpeed() * self.turn_fac
                if v_turn < self.v_des:
                    a = min(a, (np.sqrt(v_turn ** 2 + 2 * self.b * max(d_line - 1.0, 0.0)) - v) / 1.0)
            # 양보 교차로 접근 속도 제한: 기다릴 상대가 있거나, 양보 표지 교차로에 움직이는 상대가 보일 때
            if must_wait or (minor and (seen or self.cap_always)):
                a = min(a, (np.sqrt(self.v_app ** 2 + 2 * self.b * max(d_line - 2.0, 0.0)) - v) / 1.0)
            # 딜레마 구간: 최대 감속으로도 정지선 앞에 못 서면 교차로 안에서 멈칫하는 것보다 그대로 빠져나가는 게 안전
            if must_wait and self.commit and v * v / (2 * self.b_max) > d_line - 1.0 and v > 3.0:
                a = max(a, min(self._follow(v, gap, v_l), 0.0))
                continue
            if must_wait:
                stop_d, all_wait, hard = d_line, waiting_for, self._hard
                self.why = (road, self._why if waiting_for else 'exit_blocked')
                break
        self.last = (stop_d, [(r, round(d, 1)) for r, d in lines[:3]], all_wait[:4])
        # 교차로 안에 들어간 뒤에도 앞쪽 궤적을 막은 차가 있으면 그 앞에 선다
        road_now = traci.vehicle.getRoadID(EGO)
        if road_now.startswith(":"):     # 교차로 안: 내부 차선 제한속도(회전 속도) 지킴
            a = min(a, (traci.lane.getMaxSpeed(traci.vehicle.getLaneID(EGO)) * self.turn_fac - v) / 1.0)
        if road_now.startswith(":"):
            route, k = traci.vehicle.getRoute(EGO), traci.vehicle.getRouteIndex(EGO)
            # 막 들어간 상태(진입 3 m 안, 저속)면 이 교차로의 상대를 계속 확인하고, 기다려야 하면 그 자리에 선다
            if 0 <= k < len(route) - 1 and v < 4.0 and traci.vehicle.getLanePosition(EGO) < 3.0 \
                    and traci.vehicle.getLaneID(EGO) == self._path_pts(env, route[k], route[k + 1])[3]:
                jf_in = [f for f in traci.vehicle.getJunctionFoes(EGO, self.look) if f[1] < 30.0]
                w_in, _ = self._check(env, route[k], 0.0, v, jf_in)
                if [x for x in w_in if x > 0.3]:          # 움직이는 상대가 오면 선다 (서 있는 상대 때문에 교차로 안에 갇히지는 않게)
                    a = min(a, -self.b_max if v > 0.01 else 0.0)
            if 0 <= k < len(route) - 1:
                ex, ey = traci.vehicle.getPosition(EGO); h = np.radians(traci.vehicle.getAngle(EGO))
                for bx, by in self._blockers(env, route[k], route[k + 1]):
                    ahead = (bx - ex) * np.sin(h) + (by - ey) * np.cos(h)
                    if 0 < ahead < 20.0:
                        a = min(a, self._stop_at(v, np.hypot(bx - ex, by - ey) - 4.0))
        if stop_d is not None:
            stopped = v < 0.3
            self.waited = self.waited + dt if stopped else 0.0
            deadlock = self.waited > self.wait_max and all_wait and max(all_wait) < 0.3 and hard == 0
            if deadlock:
                a = min(a, (self.creep_v - v) / 1.0)
            else:
                a = min(a, self._stop_at(v, stop_d))
        else:
            self.waited = 0.0

        lc = float(np.sign(env.lane_offset))      # 경로를 따라가려면 옮겨야 할 방향 (SUMO bestLanes)
        # 차선 변경: 옮겨 갈 차선의 앞차·뒤차 간격이 충분할 때만. 앞차가 가까우면 그 차에 맞춰 속도를 줄이며 기다린다
        if lc != 0 and not traci.vehicle.getRoadID(EGO).startswith(":"):
            lead = traci.vehicle.getLeftLeaders(EGO) if lc > 0 else traci.vehicle.getRightLeaders(EGO)
            foll = traci.vehicle.getLeftFollowers(EGO) if lc > 0 else traci.vehicle.getRightFollowers(EGO)
            ok = True
            for vid, g in lead:
                v_t = traci.vehicle.getSpeed(vid)
                a = min(a, self._follow(v, g, v_t))
                if g < self.s_stop + 0.5 * v + max(v - v_t, 0.0) * 1.5:
                    ok = False
            for vid, g in foll:
                v_t = traci.vehicle.getSpeed(vid)
                if g < 3.0 + max(v_t - v, 0.0) * 1.5:
                    ok = False
            if not ok:
                lc = 0.0
        act = np.array([np.clip(a / env.max_accel, -1, 1), lc], np.float32)
        if self.noise > 0:
            act[0] = np.clip(act[0] + self.rng.normal(0, self.noise), -1, 1)
        return act

    def bind(self, env):
        self._env = env
        return self

    def predict(self, obs, deterministic=True):
        return self(obs, self._env)


KCityExpert = RuleExpert     # train_kcity.py, collect_kcity_data.py 등에서 쓰는 이름
