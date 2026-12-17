"""GRPO (Group Relative Policy Optimization) — critic 없는 온라인 강화학습 (Shao et al., 2024).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PPO 는 critic V(s) 로 "평균적으로 받을 보상" 을 예측하고, 그보다 잘했는지(advantage)로 정책을 고친다.
GRPO 는 critic 을 두지 않는다. 대신 **같은 상황에서 여러 번 주행해서 서로 비교** 한다.

    1) 같은 교통 사례(같은 시드)에서 에피소드를 G 개 동시에 주행 (그룹)
    2) 에피소드 i 의 각 시점 t 에서 '앞으로 받을 할인 보상' 을 계산
           R_i,t = r_i,t + γ r_i,t+1 + γ² r_i,t+2 + …
    3) 같은 시점 t 의 그룹 값들과 비교해 정규화 (그 시점에 아직 주행 중인 에피소드끼리)
           A_i,t = (R_i,t - mean_j R_j,t) / std_j R_j,t      ← 같은 시점의 다른 주행보다 잘하면 양수
    4) PPO 와 같은 clipped surrogate 로 정책 업데이트
           L = -E[ min( r(θ)·A,  clip(r(θ), 1-ε, 1+ε)·A ) ]  -  c_e · H[π]

같은 교통에서 시작하므로 결과 차이는 정책의 행동 차이에서 나온다 → critic 없이도 비교가 된다.
에피소드 합 하나만 비교하면(adv_mode="episode") 수백 스텝 중 어느 행동이 좋았는지 구분이 안 돼
처음의 '서 있기' 에서 벗어나지 못한다. 그래서 시점별로 비교한다(adv_mode="step", 기본).
정책 신경망은 PPO 와 같은 hybrid (가감속 연속 + 차선변경 이산) 를 쓰고, 가치 출력은 쓰지 않는다.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import numpy as np
import torch
import torch.nn as nn

from utils.networks import HybridActorCritic


class GRPO:
    algorithm = "grpo"

    def __init__(self, obs_dim, act_dim,
                 lr=3e-4,
                 n_epochs=10, minibatch_size=256,
                 clip_eps=0.2,
                 entropy_coef=0.0,
                 max_grad_norm=0.5,
                 groups_per_update=1,          # 업데이트 1회에 모을 그룹 수
                 gamma=0.99,                   # 시점별 남은 보상 계산용 할인율
                 adv_mode="step",              # step: 같은 시점끼리 비교 / episode: 에피소드 합끼리 비교
                 hidden_sizes=(256, 256), activation="tanh", init_log_std=-0.5,
                 seed=0, device="auto"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.policy = HybridActorCritic(obs_dim, hidden_sizes=hidden_sizes, activation=activation,
                                        init_log_std=init_log_std, n_cont=act_dim - 1).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.n_epochs, self.minibatch_size, self.clip_eps = n_epochs, minibatch_size, clip_eps
        self.entropy_coef, self.max_grad_norm = entropy_coef, max_grad_norm
        self.groups_per_update = groups_per_update
        self.gamma, self.adv_mode = gamma, adv_mode
        self.rng = np.random.default_rng(seed)
        self.num_timesteps = 0

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        o = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        a = self.policy.det_action(o) if deterministic else self.policy.sample(o)[0]
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        return self

    # ------------------------------------------------------------------
    def collect_group(self, venv, case, episode_callback=None):
        """같은 사례 case 로 G 개 환경을 리셋하고, 모든 에피소드가 끝날 때까지 주행.
        Returns: 환경별 (obs 목록, 행동 목록, log_prob 목록, 보상 목록), 환경별 보상 합"""
        G = venv.num_envs
        obs = venv.reset(options={"case": case})
        traj = [([], [], [], []) for _ in range(G)]
        ret = np.zeros(G)
        alive = list(range(G))
        while alive:
            o = torch.as_tensor(obs[alive], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                act, logp, _ = self.policy.sample(o)
            act, logp = act.cpu().numpy().astype(np.float32), logp.cpu().numpy()
            results = venv.step_subset(alive, act)
            self.num_timesteps += len(alive)
            still = []
            for k, (i, (nobs, r, te, tr, info)) in enumerate(zip(alive, results)):
                # obs[i] 는 아래에서 다음 관측으로 덮어써지므로 복사해서 저장
                traj[i][0].append(obs[i].copy()); traj[i][1].append(act[k].copy())
                traj[i][2].append(float(logp[k])); traj[i][3].append(float(r))
                ret[i] += r
                if te or tr:
                    if episode_callback is not None:
                        episode_callback(self.num_timesteps, info["ep_return"], info["ep_length"], info)
                else:
                    obs[i] = nobs
                    still.append(i)
            alive = still
        return traj, ret

    def update(self, obs, act, logp_old, adv) -> dict:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        old_t = torch.as_tensor(logp_old, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        T = len(obs_t)
        idx = np.arange(T)
        st = {"policy_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n = 0
        for _ in range(self.n_epochs):
            np.random.shuffle(idx)
            for s in range(0, T, self.minibatch_size):
                mb = idx[s:s + self.minibatch_size]
                logp, ent, _ = self.policy.evaluate_actions(obs_t[mb], act_t[mb])
                ratio = torch.exp(logp - old_t[mb])
                s1 = ratio * adv_t[mb]
                s2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t[mb]
                loss = -torch.min(s1, s2).mean() - self.entropy_coef * ent.mean()
                self.optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    st["policy_loss"] += loss.item(); st["entropy"] += ent.mean().item()
                    st["approx_kl"] += (old_t[mb] - logp).mean().item()
                    st["clip_frac"] += ((ratio - 1).abs() > self.clip_eps).float().mean().item()
                n += 1
        return {k: v / max(n, 1) for k, v in st.items()}

    def _advantages(self, traj, ret):
        """에피소드별 스텝 advantage 목록"""
        if self.adv_mode == "episode":
            std = ret.std()
            adv = (ret - ret.mean()) / (std + 1e-8) if std > 1e-6 else np.zeros_like(ret)
            return [np.full(len(t[0]), a, np.float32) for t, a in zip(traj, adv)]
        # 시점별 남은 할인 보상
        G = []
        for t in traj:
            r = np.asarray(t[3], np.float64)
            g = np.zeros_like(r); acc = 0.0
            for k in range(len(r) - 1, -1, -1):
                acc = r[k] + self.gamma * acc; g[k] = acc
            G.append(g)
        T = max(len(g) for g in G)
        allg = np.concatenate(G)
        gm, gs = allg.mean(), allg.std() + 1e-8
        out = [np.zeros(len(g), np.float32) for g in G]
        for k in range(T):
            idx = [i for i, g in enumerate(G) if len(g) > k]
            vals = np.array([G[i][k] for i in idx])
            if len(idx) >= 2:
                m, s = vals.mean(), vals.std()
                s = max(s, 0.1 * gs)                 # 그 시점 값이 거의 같으면 과하게 키우지 않음
            else:                                    # 혼자 남은 시점: 그룹 전체 값과 비교
                m, s = gm, gs
            for i, v in zip(idx, vals):
                out[i][k] = (v - m) / s
        return out

    def learn(self, venv, total_timesteps, case_sampler, logger=None, eval_interval=0, eval_fn=None,
              save_fn=None, episode_callback=None, log_interval=5):
        """case_sampler() → 새 교통 사례 dict (그룹마다 하나). eval_interval 은 업데이트 단위."""
        n_updates = 0
        while self.num_timesteps < total_timesteps:
            O, A, L, ADV, R = [], [], [], [], []
            for _ in range(self.groups_per_update):
                traj, ret = self.collect_group(venv, case_sampler(), episode_callback)
                for (o, a, l, _), ai in zip(traj, self._advantages(traj, ret)):
                    O += o; A += a; L += l; ADV += list(ai)
                R += list(ret)
            stats = self.update(np.array(O), np.array(A), np.array(L), np.array(ADV, np.float32))
            n_updates += 1
            if logger is not None:
                logger.log_train(self.num_timesteps, {"update": n_updates, "group_return_mean": float(np.mean(R)),
                                                      "group_return_std": float(np.std(R)),
                                                      "std": self.policy.current_std, **stats},
                                 verbose=(n_updates % log_interval == 0))
            if eval_interval > 0 and n_updates % eval_interval == 0 and eval_fn is not None:
                md, summ = eval_fn(self)
                if logger is not None:
                    logger.log_eval(self.num_timesteps, md, summ, 0)
                if save_fn is not None:
                    save_fn(self, md)
