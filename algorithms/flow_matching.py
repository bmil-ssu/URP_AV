"""Flow-matching actor — 모방학습 (Lipman et al., 2023 의 flow matching 을 정책에 적용).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BC 는 관측마다 행동 "하나"(평균)를 회귀한다. 전문가가 같은 상황에서
"왼쪽으로 추월" 과 "오른쪽으로 추월" 을 반반 했다면 BC 는 그 평균인
"직진" 을 배워버린다. flow matching 은 행동의 "분포" 를 배워서 이를 피한다.

학습 (정답 행동 a₁, 노이즈 a₀ ~ N(0, I), 시간 t ~ U[0,1]):
    a_t = (1 - t)·a₀ + t·a₁                  ← 노이즈와 정답을 잇는 직선 위의 점
    L   = ‖ v_θ(a_t, t | s) - (a₁ - a₀) ‖²    ← 그 직선 방향(속도)을 회귀

추론: a₀ ~ N(0, I) 에서 시작해 속도장을 따라 적분 (Euler, n_flow_steps 번)
    a ← a + v_θ(a, t | s) · Δt,     t = 0 → 1
    zero_start=True 면 평가(deterministic) 때 a₀ = 0 에서 출발해 매번 같은 행동을 낸다.
    주의: a₀ = 0 은 여러 모드의 "가운데" 로 흘러가기 쉽다. K-City 에서는 U4 앞에서
    정지 모드에 갇혀 시간초과 30% (노이즈 출발이면 4%). 그래서 기본값은 False.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import torch
import torch.nn.functional as F

from algorithms.common import AgentBase
from utils.networks import FlowVelocityNet


class FlowMatchingActor(AgentBase):
    algorithm = "flow_matching"

    def __init__(self, obs_dim, act_dim,
                 lr=3e-4,
                 n_flow_steps=10,           # 추론 시 적분 단계 수 (많을수록 정확, 느림)
                 zero_start=False,          # True: 평가 때 a₀=0 에서 출발 (결정적)
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, seed, device)
        self.v = FlowVelocityNet(obs_dim, act_dim, hidden_sizes, activation).to(self.device)
        self.opt = torch.optim.Adam(self.v.parameters(), lr=lr)
        self.n_flow_steps = n_flow_steps
        self.zero_start = zero_start

    def modules(self):
        return {"v": self.v}

    def loss(self, obs, act):
        obs = self.norm(obs)
        a0 = torch.randn_like(act)
        t = torch.rand(act.shape[0], device=self.device)
        a_t = (1 - t).unsqueeze(-1) * a0 + t.unsqueeze(-1) * act
        return F.mse_loss(self.v(obs, a_t, t), act - a0)

    def update(self, batch) -> dict:
        obs, act = batch[0], batch[1]
        loss = self.loss(obs, act)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return {"fm_loss": loss.item()}

    def _policy_action(self, obs_t, deterministic):
        a = torch.zeros(obs_t.shape[0], self.act_dim, device=self.device)
        if not (deterministic and self.zero_start):
            a = torch.randn_like(a)
        dt = 1.0 / self.n_flow_steps
        for k in range(self.n_flow_steps):
            t = torch.full((obs_t.shape[0],), k * dt, device=self.device)
            a = a + self.v(obs_t, a, t) * dt
        return a
