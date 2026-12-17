"""새 알고리즘들이 함께 쓰는 뼈대.

모든 에이전트는 같은 인터페이스를 가진다 (PPO 와 동일):
    predict(obs, deterministic=True) -> np.ndarray (2,)   평가/수집에 사용
    save(path) / load(path)

관측 정규화: 오프라인 데이터로 학습하는 알고리즘은 데이터셋의 평균/표준편차로
관측을 정규화한다 (BCPolicy 와 같은 방식). 통계는 모델과 함께 저장된다.
"""
import numpy as np
import torch


def soft_update(target, source, tau):
    """target ← (1-τ)·target + τ·source  (Polyak 평균, 타깃 네트워크를 천천히 따라가게)"""
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.mul_(1 - tau).add_(sp, alpha=tau)


class AgentBase:
    algorithm = "base"

    def __init__(self, obs_dim, act_dim, seed=0, device="auto"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.obs_mean = torch.zeros(obs_dim, device=self.device)
        self.obs_std = torch.ones(obs_dim, device=self.device)

    # ---- 관측 정규화 ----------------------------------------------------
    def set_obs_stats(self, mean, std):
        self.obs_mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.obs_std = torch.as_tensor(std, dtype=torch.float32, device=self.device)

    def norm(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    # ---- 행동 선택 ------------------------------------------------------
    def _policy_action(self, obs_t, deterministic):
        """정규화된 관측 배치 → 행동 배치. 각 알고리즘이 구현한다."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        o = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        a = self._policy_action(self.norm(o), deterministic)
        return a.squeeze(0).clamp(-1, 1).cpu().numpy()

    # ---- 저장 / 불러오기 -------------------------------------------------
    def modules(self) -> dict:
        """저장할 신경망들 {이름: nn.Module}. 각 알고리즘이 구현한다."""
        raise NotImplementedError

    def save(self, path):
        torch.save({"algorithm": self.algorithm,
                    "obs_mean": self.obs_mean.cpu(), "obs_std": self.obs_std.cpu(),
                    **{k: m.state_dict() for k, m in self.modules().items()}}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=True)
        self.set_obs_stats(ck["obs_mean"], ck["obs_std"])
        for k, m in self.modules().items():
            m.load_state_dict(ck[k])
        return self
