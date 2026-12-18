"""BC 와 DAgger — 모방학습.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BC (Behavior Cloning): 전문가 데이터 (관측, 행동) 을 지도학습  L = ‖π(s) - a_expert‖²

BC 의 약점 — 분포 이동(distribution shift):
  정책이 조금만 틀려도 전문가가 한 번도 가보지 않은 상태로 흘러가고,
  거기서는 배운 적이 없으니 더 크게 틀린다 → 오차가 쌓여 사고.

DAgger (Ross et al., 2011) 의 해법:
  "학생이 실제로 가게 되는 상태" 에서 전문가에게 정답을 물어 데이터에 추가한다.

    D ← 전문가 데이터,   π₀ ← BC(D)
    반복 i = 1..n_iters:
        β_i = beta0 · beta_decay^(i-1)
        매 스텝 확률 β_i 로 전문가 행동, 아니면 학생 행동으로 주행   ← 학생이 가는 상태를 방문
        방문한 상태마다 전문가 라벨 a* = expert(s) 를 기록              ← 정답은 항상 전문가
        D ← D ∪ {(s, a*)},   π_i ← BC(D)

  n_iters = 0 이면 그냥 BC 와 같다 (그래서 BC 도 이 파일의 BCAgent 로 학습한다).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import numpy as np
import torch
import torch.nn.functional as F

from algorithms.common import AgentBase
from utils.evaluator import evaluate_policy
from utils.networks import build_mlp


class BCAgent(AgentBase):
    """관측 → 행동 회귀 MLP (수업 BCPolicy 와 같은 구조: 출력에 tanh 없음)."""
    algorithm = "bc"

    def __init__(self, obs_dim, act_dim, lr=3e-4, weight_decay=0.0,
                 hidden_sizes=(256, 256), activation="relu", seed=0, device="auto"):
        super().__init__(obs_dim, act_dim, seed, device)
        self.pi = build_mlp(obs_dim, hidden_sizes, act_dim, activation).to(self.device)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=lr, weight_decay=weight_decay)

    def modules(self):
        return {"pi": self.pi}

    def _policy_action(self, obs_t, deterministic):
        return self.pi(obs_t)

    def update(self, batch) -> dict:
        obs, act = batch[0], batch[1]
        loss = F.mse_loss(self.pi(self.norm(obs)), act)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return {"bc_loss": loss.item()}


class DAgger:
    """BCAgent 를 DAgger 방식으로 반복 학습시키는 학습 루프."""

    def __init__(self, agent: BCAgent, expert_fn,
                 n_iters=5,                 # 데이터 수집-재학습 반복 횟수 (0 = BC)
                 episodes_per_iter=10,      # 반복마다 주행해서 라벨을 모을 에피소드 수
                 updates_per_iter=5_000,    # 반복마다 BC gradient step 수
                 batch_size=256,
                 beta0=0.5,                 # 첫 반복에서 전문가가 운전할 확률
                 beta_decay=0.5,            # 반복마다 β 에 곱하는 값
                 seed=0):
        self.agent, self.expert_fn = agent, expert_fn
        self.n_iters, self.episodes_per_iter = n_iters, episodes_per_iter
        self.updates_per_iter, self.batch_size = updates_per_iter, batch_size
        self.beta0, self.beta_decay = beta0, beta_decay
        self.rng = np.random.default_rng(seed)

    def _fit(self, dataset, n_updates, logger, it):
        st = {}
        for k in range(n_updates):
            st = self.agent.update(dataset.sample(self.batch_size, self.agent.device))
        if logger is not None:
            logger.log_train(it, {"dataset_size": len(dataset), **st})

    def _collect(self, env, beta):
        obs_buf, lab_buf = [], []
        for _ in range(self.episodes_per_iter):
            obs, _ = env.reset()
            done = False
            while not done:
                a_exp = np.asarray(self.expert_fn(obs, env), np.float32)
                obs_buf.append(obs); lab_buf.append(a_exp)
                a = a_exp if self.rng.random() < beta else self.agent.predict(obs)
                obs, _, term, trunc, _ = env.step(a)
                done = term or trunc
        return np.asarray(obs_buf), np.asarray(lab_buf)

    def learn(self, env, dataset, logger=None, eval_episodes=5, eval_fn=None, save_fn=None):
        def evaluate(it, beta):
            if eval_fn is not None or eval_episodes > 0:
                if eval_fn is not None:
                    md, summ = eval_fn(self.agent)
                else:
                    m = evaluate_policy(self.agent, env, n_episodes=eval_episodes)
                    md, summ = m.as_dict(), m.summary()
                if logger is not None:
                    logger.log_eval(it, md, f"[iter {it} β={beta:.2f}] " + summ, eval_episodes)
                if save_fn is not None:
                    save_fn(self.agent, md)

        self._fit(dataset, self.updates_per_iter, logger, 0)          # π₀ = BC
        evaluate(0, 1.0)                                              # π₀ 도 평가·저장 (반복 0)
        for it in range(1, self.n_iters + 1):
            beta = self.beta0 * self.beta_decay ** (it - 1)
            o, a = self._collect(env, beta)
            dataset.add(o, a)
            self._fit(dataset, self.updates_per_iter, logger, it)
            evaluate(it, beta)
