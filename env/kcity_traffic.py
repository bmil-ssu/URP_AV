"""K-City 배경 교통 — 닫힌 순환 교통 (입구·출구 없음).

- 모든 배경 차는 t = 0~spread 초 (ego 출발 전) 에 지도 곳곳에 깔리고, 에피소드가 끝날 때까지 끝나지 않는 긴 경로를 받는다
  → 화면에서 차가 갑자기 생기거나 사라지는 일이 없다.
- 차 수: n_veh ± n_range 에서 에피소드(시드)마다 뽑는다.
- 경유지 (차가 지나가도록 몰아주는 곳):
    · ego 가 비보호 좌회전하는 교차로의 '맞은편 진입로 → 직진 출구'   (w_opp)
    · ego 가 양보하는 교차로를 옆에서 가로지르는 이동                 (w_cross)
    · 아무 도로                                                        (나머지)
  ego 경로로 나가는 경유지는 두지 않고(ego 앞 같은 차선 줄 방지), ego 경로 도로는 길 찾기 비용을 route_cost 배로.
- ego 경로 위 교차로에서 ego 경로 도로를 타고 온 배경 차는 좌회전하지 않는다 (좌회전 대기 차가 1차로를 막아 갇힘).
  no_left_junctions 의 교차로에서도 배경 차는 좌회전하지 않는다 (SUMO 가 좌회전끼리 겹침을 못 막는 곳).
- 최근 window 개 교차로 안에서 같은 교차로를 또 지나는 경로(블록 빙빙 돌기)는 만들지 않는다 → 고리 막힘 방지.
- 운전자: 승용차 90% + 트럭 10%. jmTimegapMinor·impatience 로 '덜 양보' 정도를 정한다.
"""
import heapq
import math

import numpy as np

VTYPE_MIX = """  <vTypeDistribution id="{id}">
    <vType id="{id}_car" length="4.5" minGap="2.0" accel="2.6" decel="4.5" sigma="0.5" lcSpeedGain="0" color="120,160,220" guiShape="passenger" probability="0.90" {jm}/>
    <vType id="{id}_truck" length="7.5" minGap="2.5" accel="1.5" decel="4.0" sigma="0.4" maxSpeed="16.7" lcSpeedGain="0" color="200,170,90" guiShape="truck" probability="0.10" {jm}/>
  </vTypeDistribution>"""


def _ang(e, end=True):
    s = e.getShape()
    (x0, y0), (x1, y1) = (s[-2], s[-1]) if end else (s[0], s[1])
    return math.atan2(y1 - y0, x1 - x0)


class Fleet:
    """지도·ego 경로가 주어지면 배경 차 경로를 만든다 (지도에 맞춰 자동으로 경유지를 찾음)."""

    def __init__(self, net, route, w_opp=0.75, w_cross=0.15, route_cost=6.0, no_left_junctions=()):
        self.net, self.route_cost, self.route_set = net, route_cost, set(route)
        self.edges = [e for e in net.getEdges() if e.allows("passenger")]
        ids = {e.getID() for e in self.edges}
        self.opp, self.cross = [], []
        for a, b in zip(route[:-1], route[1:]):
            ea, eb = net.getEdge(a), net.getEdge(b)
            c = ea.getOutgoing()[eb][0]
            j = ea.getToNode()
            for e in j.getIncoming():
                if e.getID().startswith(":") or e == ea or e.getID() not in ids:
                    continue
                for t, cs in e.getOutgoing().items():
                    x = cs[0]
                    if not j.areFoes(c.getJunctionIndex(), x.getJunctionIndex()) or t.getID() not in ids:
                        continue
                    opposite = abs((_ang(e) - _ang(ea) + math.pi) % (2 * math.pi) - math.pi) > 2.4
                    if c.getDirection() in "lL" and opposite and x.getDirection() == "s":
                        self.opp.append((e.getID(), t.getID()))      # 맞은편 직진 (비보호 좌회전 상대)
                    elif c.getState() in "msw":
                        self.cross.append((e.getID(), t.getID()))    # 양보 교차로를 가로지르는 차
        rs = self.route_set
        self.opp = sorted({p for p in self.opp if p[1] not in rs})
        self.cross = sorted({p for p in self.cross if p[1] not in rs})
        rj = {net.getEdge(e).getToNode().getID() for e in route[:-1]}
        left = lambda e: [(e.getID(), t.getID()) for t, cs in e.getOutgoing().items() if cs[0].getDirection() in "lLt"]
        self.no_left = {p for e in self.edges if e.getToNode().getID() in rj and e.getID() in rs for p in left(e)}
        self.no_left |= {p for e in self.edges if e.getToNode().getID() in set(no_left_junctions) for p in left(e)}
        self.w_opp, self.w_cross = w_opp, w_cross
        w = np.array([0.0 if e.getID() in rs else e.getLength() * e.getLaneNumber() for e in self.edges])
        self.w_all = w / w.sum()
        self._succ = {e.getID(): [t.getID() for t in e.getOutgoing() if t.getID() in ids
                                  and (e.getID(), t.getID()) not in self.no_left] for e in self.edges}
        self._cost = {e.getID(): e.getLength() / max(e.getSpeed(), 1.0) * (route_cost if e.getID() in rs else 1.0)
                      for e in self.edges}
        self._sp = {}

    def _path(self, a, b):
        """a → b 최단(주행 시간) 경로. 금지된 좌회전은 지나지 않는다 (sumolib 최단 경로는 회전 금지를 모름)."""
        if (a, b) not in self._sp:
            dist, prev, pq = {a: 0.0}, {}, [(0.0, a)]
            while pq:
                d, u = heapq.heappop(pq)
                if u == b:
                    break
                if d > dist.get(u, 1e18):
                    continue
                for v in self._succ.get(u, []):
                    nd = d + self._cost[v]
                    if nd < dist.get(v, 1e18):
                        dist[v], prev[v] = nd, u
                        heapq.heappush(pq, (nd, v))
            if b not in dist:
                self._sp[(a, b)] = None
            else:
                p = [b]
                while p[-1] != a:
                    p.append(prev[p[-1]])
                self._sp[(a, b)] = p[::-1]
        return self._sp[(a, b)]

    def _waypoint(self, rng):
        u = rng.random()
        if u < self.w_opp and self.opp:
            return list(self.opp[int(rng.integers(len(self.opp)))])
        if u < self.w_opp + self.w_cross and self.cross:
            return list(self.cross[int(rng.integers(len(self.cross)))])
        return [self.edges[rng.choice(len(self.edges), p=self.w_all)].getID()]

    def pool(self, min_len, size, horizon, seed=12345):
        """배경 차 경로 묶음 (고정 시드로 한 번만 만든다): [(경로, 에피소드 동안 지날 edge 들)]"""
        key = (round(min_len), size, round(horizon))
        if getattr(self, "_pool_key", None) != key:
            rng = np.random.default_rng(seed)
            out, tries = [], 0
            while len(out) < size and tries < size * 3:
                tries += 1
                r = self.route(rng, min_len)
                if r:
                    out.append((r, _passes(self.net, r, horizon)))
            self._pool, self._pool_key = out, key
        return self._pool

    def route(self, rng, min_len, window=6):
        es = [self.edges[rng.choice(len(self.edges), p=self.w_all)].getID()]
        nodes = [self.net.getEdge(es[0]).getToNode().getID()]
        L, fails = self.net.getEdge(es[0]).getLength(), 0
        while L < min_len and fails < 200:
            seg, ok, cur = [], True, es[-1]
            for w in self._waypoint(rng):
                if w == cur:
                    continue
                p = self._path(cur, w)
                if not p:
                    ok = False
                    break
                seg += p[1:]
                cur = w
            if not ok or not seg or any((a, b) in self.no_left for a, b in zip([es[-1]] + seg[:-1], seg)):
                fails += 1
                continue
            new = nodes + [self.net.getEdge(e).getToNode().getID() for e in seg]
            k0 = max(0, len(nodes) - window)
            if any(len(set(new[i:i + window])) < len(new[i:i + window]) for i in range(k0, max(k0 + 1, len(new) - window + 1))):
                fails += 1
                continue
            es += seg
            nodes = new
            L += sum(self.net.getEdge(e).getLength() for e in seg)
        return es if L >= min_len else None


def _passes(net, route, horizon_m):
    """경로 앞부분 horizon_m 미터 안에서 지나는 edge 들 (에피소드 동안 실제로 지나갈 부분)"""
    out, L = [], 0.0
    for e in route:
        if L > horizon_m:
            break
        out.append(e)
        L += net.getEdge(e).getLength()
    return out


def background_lines(fleet, traffic, case, end_time):
    """배경 차 <vTypeDistribution> 과 <vehicle> 줄들 (사례 case 의 시드로 결정).
    도로마다 차선당 통행량 상한(lane_cap, 대/s/차선): 에피소드 동안 그 도로를 지날 차 수가 상한을 넘게 하는 경로는 뒤로 미루고
    상한을 지키는 경로부터 고른다 (모자라면 미룬 경로로 채움).
    (순환 교통이 큰 길목 하나에 몰리면 끊이지 않는 줄이 생겨 비보호 좌회전 틈이 아예 없어진다)"""
    rng = np.random.default_rng(case["sumo_seed"] + 7)
    min_len = end_time * 17.0                    # 제한속도로 계속 달려도 끝나지 않을 길이
    n = int(case["n_veh"])
    cap = traffic.get("lane_cap")
    horizon = end_time * float(traffic.get("cap_speed", 8.0))   # 에피소드 동안 배경 차가 가는 거리 (평균 속도 가정)
    pool = fleet.pool(min_len, int(traffic.get("pool_size", 2000)), horizon)
    load, chosen, skipped = {}, [], []
    for k in rng.permutation(len(pool)):          # 경로 묶음에서 시드에 따라 골라 쓴다 (에피소드마다 새로 만들면 리셋이 수 초 걸림)
        if len(chosen) >= n:
            break
        r, ps = pool[k]
        if cap and any(load.get(e, 0) + 1 > cap * end_time * fleet.net.getEdge(e).getLaneNumber() for e in ps):
            skipped.append(r)                     # 상한을 넘기는 경로는 뒤로 미룬다
            continue
        for e in ps:
            load[e] = load.get(e, 0) + 1
        chosen.append(r)
    chosen += skipped[:n - len(chosen)]           # 상한을 지키는 경로가 모자라면 나머지로 채운다 (상한은 '우선 고르기' 기준)
    if len(chosen) < n:
        raise RuntimeError(f"배경 차 경로가 모자람: {len(chosen)}/{n} (pool_size 를 늘릴 것)")
    veh = [(float(np.round(rng.uniform(0, traffic["spread"]), 1)), r) for r in chosen]
    veh.sort(key=lambda x: x[0])
    jm = f'jmTimegapMinor="{traffic["timegap_minor"]}" impatience="{traffic["impatience"]}"'
    lines = [VTYPE_MIX.format(id="car_f", jm=jm)]
    for i, (t, r) in enumerate(veh):
        lines.append(f'  <vehicle id="c{i}" type="car_f" depart="{t}" departPos="random_free" departLane="best"'
                     f' departSpeed="0"><route edges="{" ".join(r)}"/></vehicle>')
    return lines
