"""K-City 과제 — 9개 알고리즘 학습 스크립트.

╔══════════════════════════════════════════════════════════════════╗
║  실험할 때 만지는 곳은 아래 "하이퍼파라미터 — 실험은 여기서" 블록뿐이다. ║
║  자기 그룹의 값만 바꿔 가며 완주율·충돌률·통과시간을 올린다.            ║
║                                                                  ║
║    1) BC, DAgger     : 학습률, 네트워크 크기, (DAgger) 전문가 호출 비율   ║
║    2) Flow matching, AWR Flow matching : flow 스텝 수 (학습률은 고정) ║
║    3) DDPG, PPO, GRPO : 할인율·학습률·보상 계수, GRPO 그룹 크기       ║
║    4) IQL, DDPG+BC   : IQL actor·critic 학습률, expectile / DDPG+BC α ║
║                                                                  ║
║  그 외 (고정 — 바꾸지 않는다)                                    ║
║    나머지 하이퍼파라미터 → 이 파일 아래쪽 HPARAMS                    ║
║    도로·교통·관측·행동·보상 → env/kcity_config.py                  ║
║    알고리즘 코드 → algorithms/                                     ║
╚══════════════════════════════════════════════════════════════════╝

실행:
    python train_kcity.py --algo bc --seed 0
    # --algo: bc, dagger, flow_matching, awr_flow_matching, ddpg, ppo, grpo, iql, ddpg_bc

결과: results_kcity/<run>/  (best.pt, final.pt, hparams.json, eval_final.json, CSV, TensorBoard)
최종 평가는 학습 중에 보지 않은 사례 100개 (보상이 아니라 완주·충돌·신호위반 등 고정 지표로 비교).
W&B : --wandb offline (기본) | online | off
"""
import argparse
import ast
import json
import os
import time

import numpy as np
import torch

from env.kcity_env import KCityEnv
from env.kcity_expert import KCityExpert
from utils.kcity_eval import EpisodeMonitor, evaluate_kcity, eval_summary
from utils.logger import RunLogger

# ══════════════════════════════════════════════════════════════════════
#  하이퍼파라미터 — 실험은 여기서 (바꾸는 곳은 이 블록뿐)
# ══════════════════════════════════════════════════════════════════════

# ---- 1) BC, DAgger : 전문가 주행을 그대로 따라 배우기 ----
IL_LR = 3e-4                 # 학습률. 크면 빨리 배우지만 요동, 작으면 느림 (예: 1e-4, 3e-4, 1e-3)
IL_HIDDEN = (256, 256)       # 네트워크 크기 (은닉층별 뉴런 수). 예: (128, 128), (256, 256), (512, 512)
DAGGER_BETA0 = 0.5           # (DAgger) 데이터를 모을 때 규칙 기반 전문가를 부르는 비율 (첫 반복).
                             #   이후 반복마다 × 0.5 로 줄어든다. 1.0 이면 처음엔 전문가가 운전.

# ---- 2) Flow matching, AWR Flow matching : 행동의 "분포" 를 배우는 생성모델 정책 (학습률은 고정) ----
FLOW_STEPS = 10              # 노이즈 → 행동 적분 스텝 수. 많을수록 정확하지만 느림 (예: 1, 5, 10, 20)

# ---- 3) DDPG, PPO, GRPO : 환경과 직접 부딪치며 배우는 온라인 강화학습 (critic 은 MLP) ----
DDPG_GAMMA = 0.99            # (DDPG) 할인율 γ. 0.99 ≈ 100 결정(50 초) 앞을, 0.9 ≈ 10 결정(5 초) 앞을 본다
DDPG_REWARD = dict(          # (DDPG) 통합 보상 계수 — env/kcity_config.py 의 REWARD 를 이 알고리즘 학습에서만 덮어쓴다
    default_reward=-1.0,         #   매 스텝 (음수: 오래 걸릴수록 손해 → 빠른 완주 유도)
    rl_desired_speed=1.0,        #   속도 보상 (목표속도일 때 스텝당 최대)
    yield_penalty=20.0,          #   교차로에서 우선권 있는 차를 서게 만들며 들어가기 (필요 감속에 비례, 최대 3배)
    accident_penalty=600.0,      #   충돌 → 종료
    idle_penalty=1.0,            #   이유 없이 서 있기 (스텝당)
)                            #   (항목을 새로 추가하지 않는다. 0 = 그 항목 끔. 나머지 항목은 kcity_config.REWARD 값)
PPO_LR = 3e-4                # (PPO) 학습률 (예: 1e-4, 3e-4, 1e-3)
PPO_REWARD = dict(           # (PPO) 통합 보상 계수 — DDPG_REWARD 와 같은 방식
    default_reward=-1.0,
    rl_desired_speed=1.0,
    yield_penalty=20.0,
    accident_penalty=600.0,
    idle_penalty=1.0,
)
PPO_ENTROPY = 0.0            # (PPO) 엔트로피 보너스. 크면 오래 탐색 (0.1 이면 계속 무작위로 움직임)
GRPO_LR = 3e-4               # (GRPO) 학습률
GRPO_REWARD = dict(          # (GRPO) 통합 보상 계수 — DDPG_REWARD 와 같은 방식
    default_reward=-1.0,
    rl_desired_speed=1.0,
    yield_penalty=20.0,
    accident_penalty=600.0,
    idle_penalty=1.0,
)
GRPO_GROUP = 8               # (GRPO) 그룹 크기: 같은 교통 상황에서 동시에 주행해 비교할 에피소드 수 (= 동시에 띄우는 SUMO 수)

# ---- 4) IQL, DDPG+BC : 모아 둔 데이터만으로 배우는 오프라인 강화학습 ----
IQL_ACTOR_LR = 3e-4          # (IQL) actor 학습률
IQL_CRITIC_LR = 3e-4         # (IQL) critic (Q, V) 학습률
IQL_EXPECTILE = 0.7          # (IQL) expectile τ ∈ (0.5, 1). 클수록 데이터 속 "좋은 쪽" 행동을 낙관적으로 평가
DDPGBC_ALPHA = 2.5           # (DDPG+BC) BC 가중 α. 클수록 Q(보상) 쪽, 작을수록 BC(전문가 흉내) 쪽

# ══════════════════════════════════════════════════════════════════════
#  (고정) 나머지 하이퍼파라미터 — 바꾸지 않는다
# ══════════════════════════════════════════════════════════════════════
GEN_LR = 3e-4                # Flow matching 학습률 (모든 팀 같은 값)
DIFFUSION_STEPS = 20         # (과제에서 사용하지 않음) Diffusion actor
CQL_ALPHA = 1.0              # (과제에서 사용하지 않음) CQL

HPARAMS = {
    # ---------------- 모방학습 ----------------
    "bc": dict(
        lr=IL_LR, weight_decay=0.0, hidden_sizes=IL_HIDDEN, activation="relu",
        batch_size=256, n_updates=50_000,
    ),
    "dagger": dict(
        lr=IL_LR, weight_decay=0.0, hidden_sizes=IL_HIDDEN, activation="relu",
        batch_size=256,
        n_iters=5, episodes_per_iter=10, updates_per_iter=10_000,
        beta0=DAGGER_BETA0, beta_decay=0.5,
    ),
    "flow_matching": dict(
        lr=GEN_LR, n_flow_steps=FLOW_STEPS, zero_start=False, hidden_sizes=(256, 256), activation="relu",
        batch_size=256, n_updates=50_000,
    ),
    "diffusion": dict(
        lr=GEN_LR, n_diffusion_steps=DIFFUSION_STEPS, hidden_sizes=(256, 256), activation="relu",
        batch_size=256, n_updates=50_000,
    ),
    # ---------------- 오프라인 강화학습 ----------------
    "iql": dict(
        actor_lr=IQL_ACTOR_LR, critic_lr=IQL_CRITIC_LR, value_lr=IQL_CRITIC_LR, gamma=0.99, tau=0.005,
        expectile=IQL_EXPECTILE, beta=10.0, max_weight=100.0, hidden_sizes=(256, 256), activation="relu",
        batch_size=256, n_updates=200_000,
    ),
    "cql": dict(
        actor_lr=3e-5, critic_lr=3e-4, alpha_lr=1e-4, gamma=0.97, tau=0.005,
        cql_alpha=CQL_ALPHA, n_samples=10, init_ent_alpha=0.1, max_ent_alpha=0.1, bc_warmup=40_000,
        backup_entropy=False, reward_scale=20.0, hidden_sizes=(256, 256), activation="relu",
        batch_size=256, n_updates=200_000,
    ),
    "ddpg_bc": dict(
        actor_lr=3e-4, critic_lr=3e-4, gamma=0.99, tau=0.005, alpha=DDPGBC_ALPHA,
        hidden_sizes=(256, 256), activation="relu",
        batch_size=256, n_updates=200_000,
    ),
    # ---------------- 온라인 강화학습 ----------------
    "awr_flow_matching": dict(
        lr=GEN_LR, n_flow_steps=FLOW_STEPS, zero_start=False, critic_lr=3e-4, gamma=0.99, tau=0.005,
        expectile=0.7, beta=1.0, max_weight=20.0, hidden_sizes=(256, 256), activation="relu",
        batch_size=256, n_updates=200_000,
    ),
    "grpo": dict(
        lr=GRPO_LR, n_envs=GRPO_GROUP, n_epochs=10, minibatch_size=256, clip_eps=0.2, entropy_coef=0.0,
        max_grad_norm=0.5, groups_per_update=1, hidden_sizes=(256, 256), activation="tanh", init_log_std=-0.5,
        gamma=0.99, adv_mode="step",   # step: 같은 시점의 남은 보상끼리 비교 (episode: 에피소드 합끼리)
        total_timesteps=3_000_000,
    ),
    "ppo": dict(
        lr=PPO_LR, n_steps=4096, n_epochs=10, minibatch_size=256,   # 업데이트 1회 = 환경 8개 × 512 스텝
        gamma=0.99, gae_lambda=0.95, clip_eps=0.1, value_coef=0.5,   # γ 0.98 이면 '계속 서 있기' 손해(-1/(1-γ)=-50)가 충돌보다 싸서 멈춰 버림
        n_envs=8,               # 병렬 환경 수 (SUMO 를 n 개 동시에 돌려 n 배 빨리 모음). n_steps 는 업데이트 1회에 모으는 전체 스텝
        reward_norm=True,       # 보상을 할인 수익의 이동 표준편차로 나눔 (reward_scale 대신)
        entropy_coef=PPO_ENTROPY, max_grad_norm=0.5, policy_type="hybrid",
        hidden_sizes=(256, 256), activation="tanh", init_log_std=-0.5, reward_scale=1.0,
        total_timesteps=3_000_000,
    ),
    "ddpg": dict(
        actor_lr=1e-4, critic_lr=1e-4, gamma=DDPG_GAMMA, tau=0.001,
        batch_size=256, buffer_size=1_000_000, learning_starts=5_000, updates_per_step=1,
        explore_noise=(0.5, 0.7), explore_noise_final=(0.05, 0.005), noise_decay_steps=400_000,
        hidden_sizes=(256, 256), activation="relu",
        total_timesteps=600_000,
    ),
}
# 알고리즘별 보상 덮어쓰기 (위 블록의 DDPG_REWARD 는 DDPG 학습에만 적용)
REWARD_OVERRIDES = {"ddpg": DDPG_REWARD, "ppo": PPO_REWARD, "grpo": GRPO_REWARD}

COMMON = dict(
    dataset_il="data/kcity/expert.npz",                  # 모방학습 데이터
    dataset_offline="data/kcity/mixed.npz",              # 오프라인 RL 데이터
    eval_cases=20,          # 학습 중 평가 사례 수 (사례 0..19)
    final_eval_cases=100,   # 학습 후 최종 평가 (사례 1000..1099, 학습 중 평가와 겹치지 않음)
    eval_every_steps=25_000,     # 온라인: 환경 스텝 단위
    eval_every_updates=10_000,   # 오프라인/모방: gradient step 단위
    wandb_project="urp-kcity",
)
# ══════════════════════════════════════════════════════════════════════


def parse_value(v):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def make_eval(env, n_cases, first_case=0):
    def eval_fn(agent):
        m = evaluate_kcity(agent, env, n_cases=n_cases, first_case=first_case)
        return m, eval_summary(m)
    return eval_fn


class BestSaver:
    """평가 때마다 (실패율 5% 구간 낮은 순, 보상 높은 순) 으로 가장 좋은 모델을 best.pt 로 저장."""
    def __init__(self, run_dir):
        self.path, self.best = os.path.join(run_dir, "best.pt"), None

    def __call__(self, agent, m):
        # 실패율은 5% 단위로 묶고, 같은 구간에서는 보상(공회전·승차감 등 반영)이 높은 모델
        key = (-round(m["fail_rate"] / 0.05), m["ep_return"])
        if self.best is None or key > self.best:
            self.best = key
            agent.save(self.path)


def offline_loop(agent, dataset, hp, env, logger, saver, eval_every):
    bs, n = hp["batch_size"], hp["n_updates"]
    eval_fn = make_eval(env, COMMON["eval_cases"])
    t0, acc = time.time(), {}
    for k in range(1, n + 1):
        st = agent.update(dataset.sample(bs, agent.device))
        for key, v in st.items():
            acc.setdefault(key, []).append(v)
        if k % 1000 == 0:
            logger.log_train(k, {**{key: float(np.mean(v)) for key, v in acc.items()},
                                 "updates_per_s": k / (time.time() - t0)}, verbose=(k % 10_000 == 0))
            acc = {}
        if k % eval_every == 0 or k == n:
            m, s = eval_fn(agent)
            logger.log_eval(k, m, s, COMMON["eval_cases"])
            saver(agent, m)


def build_agent(algo, hp, obs_dim, act_dim, seed):
    nets = {k: hp[k] for k in ("hidden_sizes", "activation") if k in hp}
    if algo in ("bc", "dagger"):
        from algorithms.dagger import BCAgent
        return BCAgent(obs_dim, act_dim, lr=hp["lr"], weight_decay=hp["weight_decay"], seed=seed, **nets)
    if algo == "flow_matching":
        from algorithms.flow_matching import FlowMatchingActor
        return FlowMatchingActor(obs_dim, act_dim, lr=hp["lr"], n_flow_steps=hp["n_flow_steps"],
                                 zero_start=hp.get("zero_start", False), seed=seed, **nets)
    if algo == "diffusion":
        from algorithms.diffusion_actor import DiffusionActor
        return DiffusionActor(obs_dim, act_dim, lr=hp["lr"], n_diffusion_steps=hp["n_diffusion_steps"],
                              seed=seed, **nets)
    if algo == "iql":
        from algorithms.iql import IQL
        keys = ("actor_lr", "critic_lr", "value_lr", "gamma", "tau", "expectile", "beta", "max_weight")
        return IQL(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    if algo == "cql":
        from algorithms.cql import CQL
        keys = ("actor_lr", "critic_lr", "alpha_lr", "gamma", "tau", "cql_alpha", "n_samples", "init_ent_alpha", "max_ent_alpha", "bc_warmup",
                "backup_entropy", "reward_scale")
        return CQL(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    if algo == "ddpg_bc":
        from algorithms.ddpg_bc import DDPGBC
        keys = ("actor_lr", "critic_lr", "gamma", "tau", "alpha")
        return DDPGBC(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    if algo == "ddpg":
        from algorithms.ddpg import DDPG
        keys = ("actor_lr", "critic_lr", "gamma", "tau", "batch_size", "buffer_size", "learning_starts",
                "updates_per_step", "explore_noise", "explore_noise_final", "noise_decay_steps")
        return DDPG(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    if algo == "ppo":
        from algorithms.ppo import PPO
        keys = ("lr", "n_steps", "n_epochs", "minibatch_size", "gamma", "gae_lambda", "clip_eps",
                "value_coef", "entropy_coef", "max_grad_norm", "policy_type", "init_log_std", "reward_scale", "reward_norm")
        return PPO(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    if algo == "awr_flow_matching":
        from algorithms.awr_flow_matching import AWRFlowMatching
        keys = ("lr", "n_flow_steps", "zero_start", "critic_lr", "gamma", "tau", "expectile", "beta", "max_weight")
        return AWRFlowMatching(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    if algo == "grpo":
        from algorithms.grpo import GRPO
        keys = ("lr", "n_epochs", "minibatch_size", "clip_eps", "entropy_coef", "max_grad_norm", "groups_per_update", "init_log_std",
                "gamma", "adv_mode")
        return GRPO(obs_dim, act_dim, seed=seed, **nets, **{k: hp[k] for k in keys})
    raise ValueError(algo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=list(HPARAMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="하이퍼파라미터 덮어쓰기 key=value")
    ap.add_argument("--env-set", action="append", default=[],
                    help="환경 설정 덮어쓰기 section.key=value  예: reward.accident_penalty=1000 (section: sim, traffic, action, observation, reward)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--group", default=None)
    ap.add_argument("--out", default="results_kcity")
    ap.add_argument("--wandb", default="offline", choices=["off", "offline", "online"])
    ap.add_argument("--eval-every", type=int, default=None, help="평가 주기 덮어쓰기")
    ap.add_argument("--eval-cases", type=int, default=None, help="학습 중 평가 사례 수 덮어쓰기")
    ap.add_argument("--dataset", default=None, help="데이터셋 경로 덮어쓰기 (.npz). 모방학습이면 전문가 데이터, 오프라인 RL 이면 섞인 데이터")
    args = ap.parse_args()
    if args.dataset:
        COMMON["dataset_il"] = COMMON["dataset_offline"] = args.dataset
    if args.eval_cases:
        COMMON["eval_cases"] = args.eval_cases
    if args.eval_every:
        COMMON["eval_every_steps"] = COMMON["eval_every_updates"] = args.eval_every

    algo = args.algo
    hp = dict(HPARAMS[algo])
    for kv in args.set:
        k, v = kv.split("=", 1)
        assert k in hp, f"{algo} 에 없는 하이퍼파라미터: {k}"
        hp[k] = parse_value(v)
    env_over = {}
    from env import kcity_config as KC
    sections = {"sim": KC.SIMULATION, "traffic": KC.TRAFFIC, "action": KC.ACTION,
                "observation": KC.OBSERVATION, "reward": KC.REWARD}
    for kv in args.env_set:
        k, v = kv.split("=", 1)
        sec, key = k.split(".", 1)
        assert sec in sections, f"--env-set 의 section 은 {list(sections)} 중 하나: {sec}"
        assert key in sections[sec], f"env/kcity_config.py 에 없는 설정: {sec}.{key}"
        env_over.setdefault(sec, {})[key] = parse_value(v)

    if algo in REWARD_OVERRIDES:   # 위 블록의 보상 계수 (명령줄 --env-set reward.* 가 있으면 그쪽이 우선)
        env_over["reward"] = {**REWARD_OVERRIDES[algo], **env_over.get("reward", {})}

    torch.set_num_threads(2)
    name = args.name or f"{algo}_s{args.seed}_{time.strftime('%m%d_%H%M%S')}"
    run_dir = os.path.join(args.out, name)
    os.makedirs(run_dir, exist_ok=True)
    from env import kcity_config as KC
    _m = lambda base, k: {**base, **env_over.get(k, {})}
    env_full = {"sim": _m(KC.SIMULATION, "sim"), "traffic": _m(KC.TRAFFIC, "traffic"),
                "action": _m(KC.ACTION, "action"), "observation": _m(KC.OBSERVATION, "observation"),
                "reward": _m(KC.REWARD, "reward")}
    config = {"algo": algo, "seed": args.seed, "hparams": hp, "env_override": env_over,
              "env_config": env_full, "common": COMMON}
    with open(os.path.join(run_dir, "hparams.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)

    wb = None if args.wandb == "off" else dict(
        project=COMMON["wandb_project"], group=args.group or algo, name=name,
        config=json.loads(json.dumps(config, default=str)), mode=args.wandb)
    logger = RunLogger(run_dir, wandb_cfg=wb)

    env = KCityEnv(seed=args.seed, **env_over)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = build_agent(algo, hp, obs_dim, act_dim, args.seed)
    saver = BestSaver(run_dir)
    t0 = time.time()

    if algo in ("bc", "flow_matching", "diffusion", "iql", "cql", "ddpg_bc", "dagger", "awr_flow_matching"):
        from utils.buffer import OfflineDataset
        path = COMMON["dataset_il"] if algo in ("bc", "dagger", "flow_matching", "diffusion") else COMMON["dataset_offline"]
        ds = OfflineDataset(path, seed=args.seed)
        agent.set_obs_stats(*ds.obs_stats())
        print(f"[{algo}] 데이터 {path}: {len(ds):,} 전이")
        if algo == "dagger":
            from algorithms.dagger import DAgger
            expert = KCityExpert()
            dg = DAgger(agent, expert, n_iters=hp["n_iters"], episodes_per_iter=hp["episodes_per_iter"],
                        updates_per_iter=hp["updates_per_iter"], batch_size=hp["batch_size"],
                        beta0=hp["beta0"], beta_decay=hp["beta_decay"], seed=args.seed)
            dg.learn(env, ds, logger, eval_episodes=COMMON["eval_cases"], eval_fn=make_eval(env, COMMON["eval_cases"]), save_fn=saver)
        else:
            offline_loop(agent, ds, hp, env, logger, saver, COMMON["eval_every_updates"])
    else:
        menv = EpisodeMonitor(env, logger)
        eval_fn = make_eval(env, COMMON["eval_cases"])
        if algo == "grpo":     # 같은 사례로 G 개 환경을 동시에 리셋해 그룹으로 비교
            import functools
            from utils.vec_env import SubprocVecEnv
            from utils.kcity_eval import EpisodeRecorder
            G = int(hp["n_envs"])
            venv = SubprocVecEnv([functools.partial(KCityEnv, seed=args.seed * 1000 + i + 1, **env_over) for i in range(G)])
            rec = EpisodeRecorder(logger)
            case_rng = np.random.default_rng(args.seed + 777)
            n_upd = max(1, COMMON["eval_every_steps"] // (G * 400))     # 그룹 1개 ≈ G × 400 스텝
            agent.learn(venv, hp["total_timesteps"], lambda: env.sample_case(case_rng), logger,
                        eval_interval=n_upd, eval_fn=eval_fn, save_fn=saver, episode_callback=rec.record)
            venv.close()
        elif algo == "ddpg":
            agent.learn(menv, hp["total_timesteps"], logger, log_interval=5000,
                        eval_interval=COMMON["eval_every_steps"], eval_episodes=COMMON["eval_cases"],
                        eval_fn=eval_fn, save_fn=saver)
        else:
            n_upd = max(1, COMMON["eval_every_steps"] // hp["n_steps"])
            n_envs = int(hp.get("n_envs", 1))
            if n_envs > 1:      # 병렬 환경: 학습은 SUMO n 개(별도 프로세스), 평가는 이 프로세스의 env
                import functools
                from utils.vec_env import SubprocVecEnv
                from utils.kcity_eval import EpisodeRecorder
                venv = SubprocVecEnv([functools.partial(KCityEnv, seed=args.seed * 1000 + i + 1, **env_over)
                                      for i in range(n_envs)])
                rec = EpisodeRecorder(logger)
                agent.learn(venv, hp["total_timesteps"], logger, log_interval=5,
                            eval_interval=n_upd, eval_episodes=COMMON["eval_cases"],
                            eval_fn=eval_fn, save_fn=saver, episode_callback=rec.record)
                venv.close()
            else:
                agent.learn(menv, hp["total_timesteps"], logger, log_interval=5,
                            eval_interval=n_upd, eval_episodes=COMMON["eval_cases"],
                            eval_fn=eval_fn, save_fn=saver)

    agent.save(os.path.join(run_dir, "final.pt"))
    # 최종 평가: best.pt 로, 학습 중에 보지 않은 사례 100개
    if saver.best is not None:          # 이번 학습에서 저장한 best.pt (같은 이름의 예전 실험 파일을 쓰지 않도록)
        agent.load(saver.path)
    else:
        print("[알림] 학습 중 평가가 한 번도 없어 best.pt 가 없음 → 마지막 모델로 최종 평가")
    m = evaluate_kcity(agent, env, n_cases=COMMON["final_eval_cases"], first_case=1000)
    m["train_minutes"] = (time.time() - t0) / 60
    print("[최종 평가 best.pt]", eval_summary(m))
    with open(os.path.join(run_dir, "eval_final.json"), "w") as f:
        json.dump(m, f, indent=2)
    if logger.wandb is not None:
        logger.wandb.summary.update({f"final/{k}": v for k, v in m.items()})
    logger.close()
    env.close()


if __name__ == "__main__":
    main()
