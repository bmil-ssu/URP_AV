"""IQL (Implicit Q-Learning) — 오프라인 강화학습 (Kostrikov et al., 2022).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
핵심: 학습하는 동안 "데이터에 없는 행동"의 Q 를 한 번도 묻지 않는다.

1) V(s): Q(s, a_data) 의 상위 expectile 로 회귀
       L_V = E[ |τ - 1(u<0)| · u² ],   u = Q(s,a) - V(s)
       τ=0.5 면 평균, τ→1 이면 "데이터 안에서 가장 좋은 행동"의 값에 가까워진다.

2) Q(s,a): 다음 상태의 V 로 부트스트랩 (max 대신 V → 데이터 밖 행동 불필요)
       y = r + γ·(1-done)·V(s'),    L_Q = (Q(s,a) - y)²

3) 정책: advantage 가 큰 데이터 행동일수록 더 강하게 따라한다 (가중 BC)
       L_π = - E[ exp(β·(Q - V)) · log π(a_data | s) ]
       β 가 크면 좋은 행동만 골라 배우고, 0 이면 그냥 BC 가 된다.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import copy

import torch
import torch.nn.functional as F

from algorithms.common import AgentBase, soft_update
from utils.networks import QCritic, TanhGaussianActor, ValueNet


class IQL(AgentBase):
    algorithm = "iql"

    def __init__(self, obs_dim, act_dim,
                 actor_lr=3e-4, critic_lr=3e-4, value_lr=3e-4,
                 gamma=0.99, tau=0.005,
                 expectile=0.7,             # τ: V 를 얼마나 "낙관적"으로 잡을지
                 beta=3.0,                  # β: 정책이 advantage 에 얼마나 민감한지
                 max_weight=100.0,          # exp 가중치 상한 (폭주 방지)
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, seed, device)
        self.q = QCritic(obs_dim, act_dim, hidden_sizes, activation, n_q=2).to(self.device)
        self.q_t = copy.deepcopy(self.q)
        self.v = ValueNet(obs_dim, hidden_sizes, activation).to(self.device)
        self.actor = TanhGaussianActor(obs_dim, act_dim, hidden_sizes, activation).to(self.device)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=critic_lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=value_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.gamma, self.tau = gamma, tau
        self.expectile, self.beta, self.max_weight = expectile, beta, max_weight

    def _policy_action(self, obs_t, deterministic):
        return self.actor.deterministic(obs_t) if deterministic else self.actor.sample(obs_t)[0]

    def modules(self):
        return {"actor": self.actor, "q": self.q, "v": self.v}

    def update(self, batch) -> dict:
        obs, act, rew, nobs, done = batch
        obs, nobs = self.norm(obs), self.norm(nobs)

        # 1) V: expectile 회귀
        with torch.no_grad():
            q_data = self.q_t(obs, act).min(0).values
        u = q_data - self.v(obs)
        w = torch.abs(self.expectile - (u < 0).float())
        v_loss = (w * u.pow(2)).mean()
        self.v_opt.zero_grad(); v_loss.backward(); self.v_opt.step()

        # 2) Q: r + γV(s')
        with torch.no_grad():
            y = rew + self.gamma * (1 - done) * self.v(nobs)
        qs = self.q(obs, act)
        q_loss = sum(F.mse_loss(qi, y) for qi in qs)
        self.q_opt.zero_grad(); q_loss.backward(); self.q_opt.step()

        # 3) 정책: advantage 가중 BC
        with torch.no_grad():
            adv = q_data - self.v(obs)
            weight = torch.exp(self.beta * adv).clamp(max=self.max_weight)
        actor_loss = -(weight * self.actor.log_prob(obs, act)).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        soft_update(self.q_t, self.q, self.tau)
        return {"v_loss": v_loss.item(), "q_loss": q_loss.item(),
                "actor_loss": actor_loss.item(), "adv_mean": adv.mean().item(),
                "weight_mean": weight.mean().item()}
