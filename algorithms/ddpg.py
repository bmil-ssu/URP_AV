"""DDPG (Deep Deterministic Policy Gradient) — 온라인 off-policy 강화학습 (Lillicrap et al., 2016).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PPO 와의 차이:
  - PPO 는 방금 모은 경험만 쓰고 버린다 (on-policy).
  - DDPG 는 경험을 replay buffer 에 계속 쌓아두고 무작위로 꺼내 재사용한다 (off-policy)
    → 같은 환경 스텝 수로 더 많이 배울 수 있지만, 학습이 불안정해지기 쉽다.

정책은 결정적 a = π(s).  탐험은 행동에 가우시안 노이즈를 더해서 한다.

    critic:  y = r + γ·(1-done)·Q'(s', π'(s')),    L_Q = (Q(s,a) - y)²
    actor:   L_π = - Q(s, π(s))           ← Q 가 커지는 방향으로 행동을 민다
    타깃 네트워크 π', Q' 는 τ 비율로 천천히 따라간다 (soft update).

학습 루프 (환경 1 스텝마다):
    1) a = π(s) + N(0, σ²)  (처음 learning_starts 스텝은 무작위 행동)
    2) (s, a, r, s', done) 를 버퍼에 저장
    3) 버퍼에서 batch 를 뽑아 critic → actor 업데이트 (updates_per_step 회)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import copy
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from algorithms.common import AgentBase, soft_update
from utils.buffer import ReplayBuffer
from utils.evaluator import evaluate_policy
from utils.networks import DeterministicActor, QCritic


class DDPG(AgentBase):
    algorithm = "ddpg"

    def __init__(self, obs_dim, act_dim,
                 actor_lr=1e-4, critic_lr=3e-4,
                 gamma=0.99, tau=0.005,
                 batch_size=256,
                 buffer_size=200_000,
                 learning_starts=5_000,     # 이 스텝까지는 무작위 행동으로 버퍼만 채움
                 updates_per_step=1,
                 explore_noise=0.2,         # 탐험 노이즈 σ (행동 범위 [-1,1] 기준). 차원별로 (가속, 차선) 튜플도 가능
                 explore_noise_final=None,  # 지정하면 σ 를 noise_decay_steps 동안 이 값까지 선형으로 줄인다
                 noise_decay_steps=500_000,
                 hidden_sizes=(256, 256), activation="relu",
                 seed=0, device="auto", buffer: ReplayBuffer = None):
        super().__init__(obs_dim, act_dim, seed, device)
        self.actor = DeterministicActor(obs_dim, act_dim, hidden_sizes, activation).to(self.device)
        self.critic = QCritic(obs_dim, act_dim, hidden_sizes, activation, n_q=1).to(self.device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma, self.tau, self.batch_size = gamma, tau, batch_size
        self.learning_starts, self.updates_per_step = learning_starts, updates_per_step
        self.noise0 = np.broadcast_to(np.asarray(explore_noise, np.float32), (act_dim,)).copy()
        self.noise1 = self.noise0 if explore_noise_final is None else \
            np.broadcast_to(np.asarray(explore_noise_final, np.float32), (act_dim,)).copy()
        self.noise_decay_steps = noise_decay_steps
        self.buffer = buffer if buffer is not None else ReplayBuffer(buffer_size, seed)
        self.rng = np.random.default_rng(seed)
        self.num_timesteps = 0

    def _policy_action(self, obs_t, deterministic):
        return self.actor(obs_t)

    def modules(self):
        return {"actor": self.actor, "critic": self.critic}

    def act(self, obs):
        """학습 중 행동: 결정적 행동 + 가우시안 노이즈."""
        if self.num_timesteps < self.learning_starts:
            return self.rng.uniform(-1, 1, self.act_dim).astype(np.float32)
        a = self.predict(obs) + self.rng.normal(0, 1, self.act_dim) * self.current_noise()
        return np.clip(a, -1, 1).astype(np.float32)

    def current_noise(self):
        f = min(1.0, max(0, self.num_timesteps - self.learning_starts) / max(1, self.noise_decay_steps))
        return self.noise0 + f * (self.noise1 - self.noise0)

    def update(self) -> dict:
        obs, act, rew, nobs, done = self.buffer.sample(self.batch_size, self.device)
        obs, nobs = self.norm(obs), self.norm(nobs)
        with torch.no_grad():
            y = rew + self.gamma * (1 - done) * self.critic_t(nobs, self.actor_t(nobs))[0]
        q = self.critic(obs, act)[0]
        critic_loss = F.mse_loss(q, y)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        actor_loss = -self.critic(obs, self.actor(obs))[0].mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        soft_update(self.actor_t, self.actor, self.tau)
        soft_update(self.critic_t, self.critic, self.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "q_mean": q.mean().item()}

    def learn(self, env, total_timesteps, logger=None, log_interval=2048,
              eval_interval=20_000, eval_episodes=5, eval_fn=None, save_fn=None):
        """eval_interval / log_interval 은 환경 스텝 단위 (PPO 는 업데이트 단위).
        eval_fn(agent) -> (지표 dict, 요약) 를 주면 그것으로 평가한다 (PPO.learn 과 같음)."""
        obs, _ = env.reset()
        ep_ret, recent = 0.0, deque(maxlen=20)
        stats = {}
        while self.num_timesteps < total_timesteps:
            a = self.act(obs)
            nobs, r, term, trunc, _ = env.step(a)
            # terminated 만 부트스트랩을 끊는다 (시간초과는 잘린 것)
            self.buffer.add(obs, a, r, nobs, term)
            obs, ep_ret = nobs, ep_ret + r
            self.num_timesteps += 1
            if term or trunc:
                recent.append(ep_ret); ep_ret = 0.0
                obs, _ = env.reset()

            if self.num_timesteps >= self.learning_starts:
                for _ in range(self.updates_per_step):
                    stats = self.update()

            if logger is not None and self.num_timesteps % log_interval == 0:
                logger.log_train(self.num_timesteps, {
                    "ep_rew_mean": float(np.mean(recent)) if recent else float("nan"),
                    "noise": float(self.current_noise()[0]), **stats})
            if eval_interval > 0 and self.num_timesteps % eval_interval == 0:
                if eval_fn is not None:
                    md, summ = eval_fn(self)
                else:
                    m = evaluate_policy(self, env, n_episodes=eval_episodes)
                    md, summ = m.as_dict(), m.summary()
                if logger is not None:
                    logger.log_eval(self.num_timesteps, md, summ, eval_episodes)
                if save_fn is not None:
                    save_fn(self, md)
                obs, _ = env.reset(); ep_ret = 0.0
