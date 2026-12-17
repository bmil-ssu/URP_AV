"""CQL (Conservative Q-Learning) — 오프라인 강화학습 (Kumar et al., 2020).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
바탕은 SAC (확률적 정책 + 엔트로피 보너스 + 두 개의 Q).
오프라인 문제(데이터 밖 행동의 Q 과대평가)를 critic 손실 하나로 막는다:

    L_Q = (Q(s,a) - y)²                                    ← 보통의 TD 손실
        + α_cql · ( logsumexp_a' Q(s, a')  -  Q(s, a_data) )
                    ─────────────────────     ──────────────
                    아무 행동이나 넣었을 때의     데이터 행동의 Q 는
                    Q 를 전체적으로 끌어내리고    끌어올린다

    → 데이터에 있는 행동은 상대적으로 높게, 없는 행동은 낮게 평가하는 "보수적" Q.
    logsumexp 는 무작위 행동 + 현재 정책 행동을 n_samples 개씩 뽑아 근사한다.

    α_cql 이 크면 보수적(=BC 에 가까움), 작으면 SAC 에 가까움.

정책은 SAC 와 같다:  L_π = E[ α_ent · log π(a|s) - min Q(s, a) ],  a ~ π
처음 bc_warmup 번의 업데이트 동안은 정책을 Q 대신 데이터 행동의 log π(a_data|s) 로 학습한다
(원 논문 코드의 policy_eval_start). Q 가 아직 엉망일 때 정책이 데이터 밖으로 달아나는 것을 막는다.
엔트로피 계수 α_ent 는 목표 엔트로피(-act_dim)에 맞춰 자동 조절하되, max_ent_alpha 를 넘지 않게 묶는다.
(데이터 행동이 거의 결정적이면 정책 엔트로피가 목표에 못 미쳐 α_ent 가 끝없이 커지고,
 TD 타깃의 -α_ent·log π 항 때문에 Q 가 발산한다 — 실제로 상한 없이 돌리면 α_ent≈5000, Q≈-2e5.)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import copy
import math

import torch
import torch.nn.functional as F

from algorithms.common import AgentBase, soft_update
from utils.networks import QCritic, TanhGaussianActor


class CQL(AgentBase):
    algorithm = "cql"

    def __init__(self, obs_dim, act_dim,
                 actor_lr=1e-4, critic_lr=3e-4, alpha_lr=1e-4,
                 gamma=0.99, tau=0.005,
                 cql_alpha=1.0,             # 보수성 가중치 α_cql
                 n_samples=10,              # logsumexp 근사용 행동 샘플 수
                 init_ent_alpha=0.1,
                 max_ent_alpha=0.1,         # α_ent 상한
                 bc_warmup=40_000,          # 처음 이만큼은 정책을 BC 로 학습
                 backup_entropy=False,      # TD 타깃에 -α_ent·log π 를 넣을지 (CORL 기본: 넣지 않음)
                 reward_scale=1.0,          # 보상에 곱하는 배율 (Q 크기 대비 CQL 항의 상대 크기 조절)
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, seed, device)
        self.q = QCritic(obs_dim, act_dim, hidden_sizes, activation, n_q=2).to(self.device)
        self.q_t = copy.deepcopy(self.q)
        self.actor = TanhGaussianActor(obs_dim, act_dim, hidden_sizes, activation).to(self.device)
        self.log_ent_alpha = torch.tensor(math.log(init_ent_alpha), device=self.device,
                                          requires_grad=True)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=critic_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.alpha_opt = torch.optim.Adam([self.log_ent_alpha], lr=alpha_lr)
        self.gamma, self.tau = gamma, tau
        self.cql_alpha, self.n_samples = cql_alpha, n_samples
        self.target_entropy = -float(act_dim)
        self.log_max_ent_alpha = math.log(max_ent_alpha)
        self.bc_warmup, self.n_updates = bc_warmup, 0
        self.backup_entropy, self.reward_scale = backup_entropy, reward_scale

    def _policy_action(self, obs_t, deterministic):
        return self.actor.deterministic(obs_t) if deterministic else self.actor.sample(obs_t)[0]

    def modules(self):
        return {"actor": self.actor, "q": self.q}

    def _repeat(self, x):
        """(B, d) → (B·N, d): 상태마다 N 개 행동을 붙여 보기 위해 복제."""
        return x.unsqueeze(1).expand(-1, self.n_samples, -1).reshape(-1, x.shape[-1])

    def update(self, batch) -> dict:
        obs, act, rew, nobs, done = batch
        obs, nobs = self.norm(obs), self.norm(nobs)
        rew = rew * self.reward_scale
        B, N = obs.shape[0], self.n_samples
        ent_alpha = self.log_ent_alpha.exp().detach()

        # ---- TD 타깃 (SAC) ----
        with torch.no_grad():
            na, nlogp = self.actor.sample(nobs)
            nq = self.q_t(nobs, na).min(0).values
            if self.backup_entropy:
                nq = nq - ent_alpha * nlogp
            y = rew + self.gamma * (1 - done) * nq
        qs = self.q(obs, act)
        td_loss = sum(F.mse_loss(qi, y) for qi in qs)

        # ---- CQL 보수성 항 ----
        o_rep, no_rep = self._repeat(obs), self._repeat(nobs)
        with torch.no_grad():
            a_rand = torch.empty(B * N, self.act_dim, device=self.device).uniform_(-1, 1)
            a_cur, logp_cur = self.actor.sample(o_rep)
            a_next, logp_next = self.actor.sample(no_rep)
        log_unif = math.log(0.5 ** self.act_dim)          # 균등분포 [-1,1]^d 의 log 밀도
        cat = []
        for a_s, logp in [(a_rand, torch.full((B * N,), log_unif, device=self.device)),
                          (a_cur, logp_cur), (a_next, logp_next)]:
            # 중요도 보정: 샘플을 뽑은 분포의 밀도로 나눠 logsumexp 를 적분 근사로 만든다
            cat.append((self.q(o_rep, a_s) - logp).view(2, B, N))
        lse = torch.logsumexp(torch.cat(cat, dim=2), dim=2)     # (2, B)
        cql_loss = self.cql_alpha * (lse - qs).mean(1).sum()

        q_loss = td_loss + cql_loss
        self.q_opt.zero_grad(); q_loss.backward(); self.q_opt.step()

        # ---- 정책 (SAC) ----
        a_pi, logp_pi = self.actor.sample(obs)
        if self.n_updates < self.bc_warmup:
            actor_loss = (ent_alpha * logp_pi - self.actor.log_prob(obs, act)).mean()
        else:
            actor_loss = (ent_alpha * logp_pi - self.q(obs, a_pi).min(0).values).mean()
        self.n_updates += 1
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        # ---- 엔트로피 계수 자동 조절 ----
        alpha_loss = -(self.log_ent_alpha * (logp_pi.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()
        with torch.no_grad():
            self.log_ent_alpha.clamp_(max=self.log_max_ent_alpha)

        soft_update(self.q_t, self.q, self.tau)
        return {"td_loss": td_loss.item(), "cql_loss": cql_loss.item(),
                "actor_loss": actor_loss.item(), "q_mean": qs.mean().item(),
                "ent_alpha": ent_alpha.item()}
