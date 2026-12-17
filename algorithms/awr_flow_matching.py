"""AWR Flow matching — 오프라인 데이터에서 "좋은 행동" 위주로 행동 분포를 배우는 flow matching.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Flow matching(flow_matching.py)은 데이터의 행동을 모두 똑같이 따라 한다.
데이터에 실수(충돌로 이어진 행동)가 섞여 있으면 그것까지 배운다.

AWR(Advantage Weighted Regression)은 행동마다 "얼마나 좋았나"(advantage)로 가중치를 준다.
    A(s, a) = Q(s, a) - V(s)          ← 평균보다 좋은 행동이면 양수
    w       = exp(β · A / std(A))      ← 좋은 행동일수록 크게 (상한 max_weight)
    L       = E[ w · ‖ v_θ(a_t, t | s) - (a₁ - a₀) ‖² ]

Q 와 V 는 IQL 과 같은 방식으로 데이터만으로 학습한다 (데이터에 없는 행동의 Q 를 묻지 않음).
    V(s)    : Q(s, a_data) 의 expectile 로 회귀
    Q(s, a) : r + γ · V(s')
행동을 뽑는 방법(추론)은 flow matching 과 같다.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import copy

import torch
import torch.nn.functional as F

from algorithms.common import soft_update
from algorithms.flow_matching import FlowMatchingActor
from utils.networks import QCritic, ValueNet


class AWRFlowMatching(FlowMatchingActor):
    algorithm = "awr_flow_matching"

    def __init__(self, obs_dim, act_dim,
                 lr=3e-4,
                 n_flow_steps=10,
                 zero_start=False,
                 critic_lr=3e-4,
                 gamma=0.99, tau=0.005,
                 expectile=0.7,             # V 를 Q 의 몇 번째 expectile 로 잡을지
                 beta=1.0,                  # advantage 에 얼마나 민감한지 (0 이면 그냥 flow matching)
                 max_weight=20.0,           # 가중치 상한
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, lr=lr, n_flow_steps=n_flow_steps, zero_start=zero_start,
                         hidden_sizes=hidden_sizes, activation=activation, seed=seed, device=device)
        self.q = QCritic(obs_dim, act_dim, hidden_sizes, activation, n_q=2).to(self.device)
        self.q_t = copy.deepcopy(self.q)
        self.vf = ValueNet(obs_dim, hidden_sizes, activation).to(self.device)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=critic_lr)
        self.vf_opt = torch.optim.Adam(self.vf.parameters(), lr=critic_lr)
        self.gamma, self.tau = gamma, tau
        self.expectile, self.beta, self.max_weight = expectile, beta, max_weight

    def modules(self):
        return {"v": self.v, "q": self.q, "vf": self.vf}

    def update(self, batch) -> dict:
        obs, act, rew, nobs, done = batch
        o, no = self.norm(obs), self.norm(nobs)

        # 1) V: expectile 회귀
        with torch.no_grad():
            q_data = self.q_t(o, act).min(0).values
        u = q_data - self.vf(o)
        v_loss = (torch.abs(self.expectile - (u < 0).float()) * u.pow(2)).mean()
        self.vf_opt.zero_grad(); v_loss.backward(); self.vf_opt.step()

        # 2) Q: r + γV(s')
        with torch.no_grad():
            y = rew + self.gamma * (1 - done) * self.vf(no)
        q_loss = sum(F.mse_loss(qi, y) for qi in self.q(o, act))
        self.q_opt.zero_grad(); q_loss.backward(); self.q_opt.step()
        soft_update(self.q_t, self.q, self.tau)

        # 3) advantage 가중 flow matching
        with torch.no_grad():
            adv = q_data - self.vf(o)
            w = torch.exp(self.beta * adv / (adv.std() + 1e-6)).clamp(max=self.max_weight)
        a0 = torch.randn_like(act)
        t = torch.rand(act.shape[0], device=self.device)
        a_t = (1 - t).unsqueeze(-1) * a0 + t.unsqueeze(-1) * act
        per = (self.v(o, a_t, t) - (act - a0)).pow(2).sum(-1)
        fm_loss = (w * per).mean() / w.mean()
        self.opt.zero_grad(); fm_loss.backward(); self.opt.step()
        return {"fm_loss": fm_loss.item(), "v_loss": v_loss.item(), "q_loss": q_loss.item(),
                "adv_mean": adv.mean().item(), "weight_mean": w.mean().item()}
