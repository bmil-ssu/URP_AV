"""DDPG+BC — 오프라인 강화학습.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DDPG 의 actor 는 Q 를 키우는 쪽으로만 움직인다:  max_π  Q(s, π(s))
오프라인에서는 데이터에 없는 행동의 Q 가 엉터리로 크게 나오기 쉬워서,
actor 가 그 "가짜로 좋아 보이는" 행동으로 달아나 버린다.

해법 (Fujimoto & Gu, 2021 의 TD3+BC 와 같은 아이디어):
actor 손실에 "데이터 행동과 비슷하게" 라는 BC 항을 더한다.

    L_actor = - λ · Q(s, π(s))  +  (π(s) - a_data)²
              λ = α / mean|Q|        ← Q 크기와 무관하게 두 항의 비율을 α 로 고정

    α 가 크면 → Q 를 더 믿음 (RL 쪽),  작으면 → 데이터를 더 따라함 (BC 쪽)

critic 은 일반 DDPG 와 같다:
    y = r + γ·(1-done)·Q'(s', π'(s'))        (π', Q' 는 타깃 네트워크)
    L_critic = (Q(s, a) - y)²
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import copy

import torch
import torch.nn.functional as F

from algorithms.common import AgentBase, soft_update
from utils.networks import DeterministicActor, QCritic


class DDPGBC(AgentBase):
    algorithm = "ddpg_bc"

    def __init__(self, obs_dim, act_dim,
                 actor_lr=3e-4, critic_lr=3e-4,
                 gamma=0.99, tau=0.005,
                 alpha=2.5,                 # RL 항 비중 (TD3+BC 기본 2.5)
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, seed, device)
        self.actor = DeterministicActor(obs_dim, act_dim, hidden_sizes, activation).to(self.device)
        self.critic = QCritic(obs_dim, act_dim, hidden_sizes, activation, n_q=1).to(self.device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma, self.tau, self.alpha = gamma, tau, alpha

    def _policy_action(self, obs_t, deterministic):
        return self.actor(obs_t)

    def modules(self):
        return {"actor": self.actor, "critic": self.critic}

    def update(self, batch) -> dict:
        obs, act, rew, nobs, done = batch
        obs, nobs = self.norm(obs), self.norm(nobs)

        # ---- critic ----
        with torch.no_grad():
            y = rew + self.gamma * (1 - done) * self.critic_t(nobs, self.actor_t(nobs))[0]
        q = self.critic(obs, act)[0]
        critic_loss = F.mse_loss(q, y)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        # ---- actor: -λQ + BC ----
        pi = self.actor(obs)
        q_pi = self.critic(obs, pi)[0]
        lam = self.alpha / q_pi.abs().mean().detach()
        bc_loss = F.mse_loss(pi, act)
        actor_loss = -lam * q_pi.mean() + bc_loss
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        soft_update(self.actor_t, self.actor, self.tau)
        soft_update(self.critic_t, self.critic, self.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "bc_loss": bc_loss.item(), "q_mean": q.mean().item()}
