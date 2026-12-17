"""Diffusion actor — 모방학습 (DDPM, Ho et al. 2020 을 정책에 적용한 Diffusion Policy, Chi et al. 2023).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
flow matching 과 같은 목적: 행동 하나(평균)가 아니라 행동의 "분포" 를 배운다.
차이는 노이즈 → 행동으로 가는 길을 만드는 방식이다.

  flow matching : 노이즈와 정답을 잇는 "직선" 의 속도를 회귀 → 적분 (결정적 ODE)
  diffusion     : 정답에 노이즈를 단계적으로 섞은 뒤, "섞인 노이즈" 를 예측해 한 단계씩 걷어냄 (확률적)

학습 (정답 행동 a₀, 단계 k ~ U{1..K}, ε ~ N(0, I)):
    a_k = √ᾱ_k · a₀ + √(1-ᾱ_k) · ε          ← k 단계만큼 노이즈를 섞은 행동
    L   = ‖ ε_θ(a_k, k/K | s) - ε ‖²          ← 섞인 노이즈를 맞힌다

추론: a_K ~ N(0, I) 에서 시작해 K 번 노이즈를 걷어냄 (DDPM 역과정)
    a_{k-1} = (a_k - β_k/√(1-ᾱ_k) · ε_θ) / √α_k  + σ_k · z

n_diffusion_steps(K): 많을수록 노이즈를 잘게 걷어내 정확하지만 추론이 K 배 느려진다.
노이즈 일정(ᾱ_k)은 cosine schedule (Nichol & Dhariwal 2021).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import math

import torch
import torch.nn.functional as F

from algorithms.common import AgentBase
from utils.networks import FlowVelocityNet


def cosine_alpha_bar(K, s=0.008):
    """ᾱ_k (k = 0..K) — cosine schedule."""
    k = torch.arange(K + 1, dtype=torch.float64)
    f = torch.cos(((k / K) + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0)


class DiffusionActor(AgentBase):
    algorithm = "diffusion"

    def __init__(self, obs_dim, act_dim,
                 lr=3e-4,
                 n_diffusion_steps=20,      # 노이즈 단계 수 K (학습·추론 공통)
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, seed, device)
        # 노이즈 예측망 ε_θ(a_k, k/K | s) — 입력/출력 모양이 flow 의 속도장과 같아 같은 망을 쓴다
        self.eps = FlowVelocityNet(obs_dim, act_dim, hidden_sizes, activation).to(self.device)
        self.opt = torch.optim.Adam(self.eps.parameters(), lr=lr)
        self.K = int(n_diffusion_steps)
        ab = cosine_alpha_bar(self.K)
        alpha = (ab[1:] / ab[:-1]).clamp(1e-4, 1.0)              # α_k, k = 1..K
        self.ab = ab.float().to(self.device)                     # ᾱ_0..ᾱ_K
        self.alpha = alpha.float().to(self.device)
        self.beta = (1 - alpha).float().to(self.device)

    def modules(self):
        return {"eps": self.eps}

    def loss(self, obs, act):
        obs = self.norm(obs)
        B = act.shape[0]
        k = torch.randint(1, self.K + 1, (B,), device=self.device)
        ab = self.ab[k].unsqueeze(-1)
        noise = torch.randn_like(act)
        a_k = ab.sqrt() * act + (1 - ab).sqrt() * noise
        return F.mse_loss(self.eps(obs, a_k, k.float() / self.K), noise)

    def update(self, batch) -> dict:
        obs, act = batch[0], batch[1]
        loss = self.loss(obs, act)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return {"diff_loss": loss.item()}

    def _policy_action(self, obs_t, deterministic):
        B = obs_t.shape[0]
        a = torch.randn(B, self.act_dim, device=self.device)
        for k in range(self.K, 0, -1):
            kk = torch.full((B,), k / self.K, device=self.device)
            e = self.eps(obs_t, a, kk)
            # 예측한 깨끗한 행동을 [-1, 1] 로 잘라 두면 역과정이 행동 범위를 벗어나지 않는다
            a0 = ((a - (1 - self.ab[k]).sqrt() * e) / self.ab[k].sqrt()).clamp(-1, 1)
            if k > 1:
                ab_prev = self.ab[k - 1]
                # 사후분포 q(a_{k-1} | a_k, a0) 의 평균과 분산
                mean = (ab_prev.sqrt() * self.beta[k - 1] / (1 - self.ab[k])) * a0 \
                    + (self.alpha[k - 1].sqrt() * (1 - ab_prev) / (1 - self.ab[k])) * a
                var = self.beta[k - 1] * (1 - ab_prev) / (1 - self.ab[k])
                a = mean + var.clamp(min=1e-12).sqrt() * torch.randn_like(a)
            else:
                a = a0
        return a
