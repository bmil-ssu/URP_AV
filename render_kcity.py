"""학습한 정책의 주행을 화면 없이 mp4 로 녹화한다 (SUMO GUI 불필요).

    python render_kcity.py --run results_kcity/<run 폴더> --case 1000 --out drive.mp4
    python render_kcity.py --expert --case 1000 --out expert.mp4
    python render_kcity.py --expert --case 1000 --full --out full.mp4   # 카메라 고정: 경로 전체 + 점유율 표시

--run 폴더의 hparams.json 으로 같은 알고리즘·네트워크를 만들고 best.pt 를 불러온다.
"""
import argparse
import json
import math
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env import kcity_config as C
from env.kcity_env import EGO, KCityEnv, traci

S, PAD = 7.0, 120.0
VW, VH, BAR = 1280, 720, 112
FULL_S, FULL_MARGIN = 3.0, 50.0      # --full: 화면 배율(px/m), 경로 둘레 여백(m)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def load_font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


_DECOR, _TREES = None, {}


def _load_decor():
    """화면 장식 (env/sumo_kcity/decor.json: 건물, 가로수). 없으면 빈 장식."""
    global _DECOR
    if _DECOR is None:
        p = os.path.join(C.ASSET_DIR, "decor.json")
        _DECOR = json.load(open(p)) if os.path.exists(p) else {}
    return _DECOR


def _tree_img(k, px):
    if (k, px) not in _TREES:
        _TREES[(k, px)] = Image.open(os.path.join(C.ASSET_DIR, f"tree_{k}.png")).convert("RGBA").resize((px, px))
    return _TREES[(k, px)]


class Recorder:
    def __init__(self, env, out, title, fps=10, full=False):
        self.env, self.net, self.full = env, env.net, full
        (self.x0, self.y0), (self.x1, self.y1) = self.net.getBBoxXY()
        self.S = FULL_S if full else S
        if full:
            # 경로 전체(+여백)가 한 화면에 들어오도록 카메라 고정
            pts = [p for e in C.ROUTE for p in self.net.getEdge(e).getShape()]
            a = self.tf(min(p[0] for p in pts) - FULL_MARGIN, max(p[1] for p in pts) + FULL_MARGIN)
            b = self.tf(max(p[0] for p in pts) + FULL_MARGIN, min(p[1] for p in pts) - FULL_MARGIN)
            self.vw, self.vh = int(b[0] - a[0]) // 16 * 16, int(b[1] - a[1]) // 16 * 16
            self.fixed = (int(a[0]), int(a[1]))
        else:
            self.vw, self.vh, self.fixed = VW, VH, None
        self.route_lanes = [(l.getID(), l.getLength()) for e in C.ROUTE if e != C.GOAL_EDGE
                            for l in self.net.getEdge(e).getLanes()]
        self.route_len = sum(L for _, L in self.route_lanes)
        self.fT, self.fM = load_font(26), load_font(21)
        self.bg = self._background()
        self.wr = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=16)
        self.title, self.cam, self.last_info, self.frames = title, None, "", 0
        self.tls_pos = None
        self._tcol = {}

    def tf(self, x, y):
        return (x - self.x0 + PAD) * self.S, (self.y1 - y + PAD) * self.S

    def _background(self):
        S = self.S
        W = int((self.x1 - self.x0 + 2 * PAD) * S); H = int((self.y1 - self.y0 + 2 * PAD) * S)
        bg = Image.new("RGB", (W, H), (96, 146, 78)); d = ImageDraw.Draw(bg)
        asp = (66, 66, 70)
        decor = _load_decor()
        for b in decor.get("buildings", []):          # 건물 (그림자 + 지붕)
            pts = [self.tf(*p) for p in b["shape"]]
            d.polygon([(x + 0.8 * S, y + 0.8 * S) for x, y in pts], fill=(70, 110, 60))
            d.polygon(pts, fill=tuple(b["col"]), outline=tuple(int(c * 0.75) for c in b["col"]))
        for n in self.net.getNodes():
            if len(n.getShape()) >= 3:
                d.polygon([self.tf(*p) for p in n.getShape()], fill=asp)
        normal = [e for e in self.net.getEdges() if not e.getFunction()]
        for w, col in [(0.0, (225, 225, 225)), (-0.3, asp)]:
            for e in normal:
                for ln in e.getLanes():
                    d.line([self.tf(*p) for p in ln.getShape()], fill=col,
                           width=int((ln.getWidth() + w) * S), joint="curve")
        for t in decor.get("trees", []):              # 가로수 (decor.json, tree_*.png)
            im = _tree_img(t["k"], max(4, int(2 * t["r"] * S)))
            x, y = self.tf(t["x"], t["y"])
            bg.paste(im, (int(x - im.width / 2), int(y - im.height / 2)), im)
        ov = Image.new("RGBA", bg.size, (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
        for eid in C.ROUTE:
            do.line([self.tf(*p) for p in self.net.getEdge(eid).getShape()], fill=(255, 150, 0, 110),
                    width=int(S), joint="curve")
        return Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")

    def _car(self, dr, x, y, ang, col, cx, cy, L=4.5, Wd=1.9):
        a = math.radians(ang); dx, dy = math.sin(a), math.cos(a); px, py = -dy, dx
        bx, by = x - dx * L, y - dy * L
        pts = [(x + px * Wd / 2, y + py * Wd / 2), (x - px * Wd / 2, y - py * Wd / 2),
               (bx - px * Wd / 2, by - py * Wd / 2), (bx + px * Wd / 2, by + py * Wd / 2)]
        dr.polygon([(self.tf(*p)[0] - cx, self.tf(*p)[1] - cy) for p in pts], fill=col, outline=(20, 20, 20))

    def frame(self, status=""):
        if self.tls_pos is None:
            self.tls_pos = {}
            for tl in C.ROUTE_TLS:
                for i, links in enumerate(traci.trafficlight.getControlledLinks(tl)):
                    if links:
                        self.tls_pos.setdefault(tl, []).append((i, traci.lane.getShape(links[0][0])[-1]))
        ids = traci.vehicle.getIDList()
        if EGO in ids:
            ex, ey = traci.vehicle.getPosition(EGO)
            tx, ty = self.tf(ex, ey)
            self.cam = (tx, ty) if self.cam is None else \
                (self.cam[0] + 0.15 * (tx - self.cam[0]), self.cam[1] + 0.15 * (ty - self.cam[1]))
            v = traci.vehicle.getSpeed(EGO)
            self.last_info = f"t = {traci.simulation.getTime() - self.env.t0:5.1f} s   속도 {v * 3.6:4.1f} km/h"
        if self.cam is None:
            return
        VW, VH = self.vw, self.vh
        cx, cy = self.fixed if self.full else (int(self.cam[0] - VW / 2), int(self.cam[1] - VH / 2))
        view = self.bg.crop((cx, cy, cx + VW, cy + VH)); dv = ImageDraw.Draw(view)
        for tl, lst in self.tls_pos.items():
            st = traci.trafficlight.getRedYellowGreenState(tl)
            for i, p in lst:
                c = {"r": (230, 0, 0), "y": (255, 200, 0), "G": (0, 220, 0), "g": (0, 160, 0)}.get(st[i], (200, 200, 200))
                qx, qy = self.tf(*p)
                dv.ellipse([qx - cx - 6, qy - cy - 6, qx - cx + 6, qy - cy + 6], fill=c, outline=(0, 0, 0))
        for vid in ids:
            x, y = traci.vehicle.getPosition(vid)
            qx, qy = self.tf(x, y)
            if not (cx - 60 < qx < cx + VW + 60 and cy - 60 < qy < cy + VH + 60):
                continue
            if vid == EGO:
                col = (230, 30, 30)
            else:                                    # 차종 색 (승용 파랑 · 승합 초록 · 버스 노랑)
                tid = traci.vehicle.getTypeID(vid)
                if tid not in self._tcol:
                    self._tcol[tid] = tuple(traci.vehicletype.getColor(tid)[:3])
                col = self._tcol[tid]
            self._car(dv, x, y, traci.vehicle.getAngle(vid), col, cx, cy,
                      L=traci.vehicle.getLength(vid), Wd=traci.vehicle.getWidth(vid))
            if vid == EGO and self.full:   # 전체 화면에서는 ego 를 원으로 강조
                dv.ellipse([qx - cx - 16, qy - cy - 16, qx - cx + 16, qy - cy + 16], outline=(255, 40, 40), width=3)
        fr = Image.new("RGB", (VW, VH + BAR), (24, 24, 28)); fr.paste(view, (0, BAR)); df = ImageDraw.Draw(fr)
        df.text((16, 6), self.title, font=self.fT, fill=(255, 255, 255))
        occ = sum(traci.lane.getLastStepOccupancy(l) * L for l, L in self.route_lanes) / self.route_len
        df.text((16, 44), f"{self.last_info}   경로 점유율 {occ * 100:4.1f}%   차량 {len(ids)}대",
                font=self.fM, fill=(220, 220, 220))
        if status:
            df.text((16, 78), status, font=self.fM, fill=(255, 120, 80))
        self.wr.append_data(np.asarray(fr)); self.frames += 1

    def close(self, hold=None, n=20):
        for _ in range(n if hold else 0):
            self.frame(hold)
        self.wr.close()


def run_env_config(run):
    """학습 당시 환경 설정 (hparams.json 에 저장된 값)."""
    cfg0 = json.load(open(os.path.join(run, "hparams.json")))
    cfg = cfg0.get("env_config") or cfg0.get("env_override", {})
    cfg = {k: dict(v) for k, v in cfg.items()}
    cfg.setdefault("observation", {}).setdefault("yellow_obs", "flag")
    return cfg


def load_policy(run_dir, env):
    from train_kcity import build_agent
    cfg = json.load(open(os.path.join(run_dir, "hparams.json")))
    agent = build_agent(cfg["algo"], cfg["hparams"], env.observation_space.shape[0],
                        env.action_space.shape[0], cfg["seed"])
    path = os.path.join(run_dir, "best.pt")
    agent.load(path if os.path.exists(path) else os.path.join(run_dir, "final.pt"))
    return agent, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--case", type=int, default=1000)
    ap.add_argument("--out", default="drive.mp4")
    ap.add_argument("--full", action="store_true", help="카메라 고정, 경로 전체를 한 화면에")
    args = ap.parse_args()

    env = KCityEnv(**(run_env_config(args.run) if args.run else {}))
    if args.expert:
        from env.kcity_expert import KCityExpert
        pol, title = KCityExpert().bind(env), "규칙 전문가"
    else:
        pol, cfg = load_policy(args.run, env)
        title = f"{cfg['algo'].upper()}  ({os.path.basename(os.path.normpath(args.run))})"
    obs, _ = env.reset(options={"case": args.case})
    rec = Recorder(env, args.out, f"{title}   평가 사례 {args.case}", full=args.full)
    env.substep_callback = rec.frame
    done = False
    while not done:
        obs, r, te, tr, info = env.step(pol.predict(obs, deterministic=True))
        done = te or tr
    msg = {"arrival": "도착", "collision": "충돌!", "red_light": "신호 위반!", "timeout": "시간 초과"}[info["ended_by"]]
    rec.close(hold=f"결과: {msg}   ({info['episode_stats']['travel_time']:.1f} s)")
    env.close()
    print(args.out, msg, rec.frames, "frames")


if __name__ == "__main__":
    main()
