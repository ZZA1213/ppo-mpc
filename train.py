#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import argparse
import numpy as np
import torch

from envs.multi_uav_env import MultiUAVEnv, EnvCfg
from marl.models import ActorCritic
from marl.ppo import PPOCfg, RolloutBuffer, ppo_update
from marl.seed import set_global_seed
from marl.io import ensure_dir, write_csv_header, append_csv, save_configs
from marl.plot import save_plots

from marl.mpc_planner import RollingMPCPlanner, MPCPlannerCfg


def make_args():
    p = argparse.ArgumentParser()

    # run
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)

    # training
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_episodes", type=int, default=10)

    # env overrides
    p.add_argument("--n_uav", type=int, default=None)
    p.add_argument("--episode_len", type=int, default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--burst_prob", type=float, default=None)
    p.add_argument("--burst_add", type=int, default=None)

    # reward weight overrides
    p.add_argument("--r_w_thr", type=float, default=None)
    p.add_argument("--r_w_aoi", type=float, default=None)
    p.add_argument("--r_w_queue", type=float, default=None)
    p.add_argument("--r_w_energy", type=float, default=None)
    p.add_argument("--r_w_fair", type=float, default=None)
    p.add_argument("--r_w_drop", type=float, default=None)
    p.add_argument("--sparse_weight", type=float, default=None)

    # PPO overrides
    p.add_argument("--ent_coef", type=float, default=0.15)
    p.add_argument("--target_kl", type=float, default=0.1)
    p.add_argument("--clip_ratio", type=float, default=0.3)

    # MPC
    p.add_argument("--use_mpc", type=int, default=0)
    p.add_argument("--mpc_horizon", type=int, default=3)
    p.add_argument("--mpc_bias_scale", type=float, default=1.0)

    return p.parse_args()


@torch.no_grad()
def eval_policy(model: ActorCritic, env_cfg: EnvCfg, episodes: int, seed: int, device: str,
                planner: RollingMPCPlanner | None = None):
    model.eval()
    env = MultiUAVEnv(env_cfg)

    rets = []
    aoi_means = []
    aoi_maxs = []
    sat_on_rates = []

    # diagnostics averaged
    diag_acc = {
        "action_local": 0.0,
        "action_edge": 0.0,
        "action_cloud": 0.0,
        "mask_cloud_ratio": 0.0,
        "completion_throughput_offload": 0.0,
        "completion_throughput_local": 0.0,
        "completion_uav_ratio_offload": 0.0,
        "completion_uav_ratio_local": 0.0,
        "queue_mean": 0.0,
        "queue_std": 0.0,
        "aoi_mean_state": 0.0,
        "aoi_std_state": 0.0,
        "sat_on_ratio": 0.0,
    }

    for k in range(int(episodes)):
        obs = env.reset()
        done = False
        ep_ret = 0.0
        ep_aoi_acc = 0.0
        ep_aoi_max = 0.0
        ep_sat_on = 0.0
        steps = 0

        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            mask = env.get_action_mask(obs)
            mask_t = torch.tensor(mask, dtype=torch.float32, device=device)

            bias = None
            if planner is not None:
                bias = planner.compute_bias(obs)
                bias_t = torch.tensor(bias, dtype=torch.float32, device=device)
            else:
                bias_t = None

            act_t = model.act(obs_t, mask_t, deterministic=True, bias=bias_t)
            act = act_t.detach().cpu().numpy()

            next_obs, rew_vec, terminated, truncated, info = env.step(act)
            done = bool(terminated or truncated)

            team_rew = float(np.mean(rew_vec))
            ep_ret += team_rew

            ep_aoi_acc += float(info.get("aoi_mean", 0.0))
            ep_aoi_max = max(ep_aoi_max, float(info.get("aoi_max", 0.0)))
            ep_sat_on += float(info.get("sat_on_before_action", info.get("sat_on", 0.0)))

            obs = next_obs
            steps += 1

        rets.append(ep_ret)
        aoi_means.append(ep_aoi_acc / max(1, steps))
        aoi_maxs.append(ep_aoi_max)
        sat_on_rates.append(ep_sat_on / max(1, steps))

        diag = env.get_diagnostic_stats()
        for key in diag_acc:
            diag_acc[key] += float(diag.get(key, 0.0))

    # aggregate
    n = max(1, len(rets))
    for key in diag_acc:
        diag_acc[key] /= n

    rets = np.asarray(rets, dtype=np.float64)
    mean = float(rets.mean())
    std = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0

    extras = {
        "aoi_mean": float(np.mean(aoi_means)) if aoi_means else 0.0,
        "aoi_max": float(np.mean(aoi_maxs)) if aoi_maxs else 0.0,
        "sat_on_rate": float(np.mean(sat_on_rates)) if sat_on_rates else 0.0,
        **diag_acc
    }

    model.train()
    return mean, std, extras


def main():
    args = make_args()

    device = args.device if (torch.cuda.is_available() and "cuda" in str(args.device).lower()) else "cpu"
    print(f"[INFO] Using device: {device}")
    print(f"[DEBUG] train.py path = {os.path.abspath(__file__)}")

    set_global_seed(args.seed)

    # ---- build cfgs
    env_cfg = EnvCfg()
    if args.n_uav is not None:
        env_cfg.n_uav = int(args.n_uav)
    if args.episode_len is not None:
        env_cfg.episode_len = int(args.episode_len)
    if args.lam is not None:
        env_cfg.lam = float(args.lam)
    if args.burst_prob is not None:
        env_cfg.burst_prob = float(args.burst_prob)
    if args.burst_add is not None:
        env_cfg.burst_add = int(args.burst_add)

    # reward weights override
    for k in ["r_w_thr", "r_w_aoi", "r_w_queue", "r_w_energy", "r_w_fair", "r_w_drop", "sparse_weight"]:
        v = getattr(args, k)
        if v is not None and hasattr(env_cfg, k):
            setattr(env_cfg, k, float(v))

    ppo_cfg = PPOCfg()
    ppo_cfg.ent_coef = float(args.ent_coef)
    ppo_cfg.target_kl = float(args.target_kl)
    ppo_cfg.clip_ratio = float(args.clip_ratio)

    env = MultiUAVEnv(env_cfg)
    obs0 = env.reset()
    obs0 = np.asarray(obs0, dtype=np.float32)
    if obs0.ndim == 1:
        obs_dim = obs0.shape[0]
    else:
        obs_dim = obs0.shape[1]
    act_dim = 3

    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=128).to(device)
    pi_opt = torch.optim.Adam(model.parameters(), lr=ppo_cfg.pi_lr)
    vf_opt = torch.optim.Adam(model.parameters(), lr=ppo_cfg.vf_lr)

    buf = RolloutBuffer(env.n_uav, obs_dim, act_dim, int(getattr(env_cfg, "episode_len", 50)), device=device)

    # MPC
    planner = None
    if int(args.use_mpc) == 1:
        mpc_cfg = MPCPlannerCfg(horizon=int(args.mpc_horizon), beta=float(args.mpc_bias_scale))
        planner = RollingMPCPlanner(env_cfg, mpc_cfg)

    # output dir
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    out_dir = os.path.join("results", run_id)
    ensure_dir(out_dir)
    print(f"[INFO] run_dir = {out_dir}")
    print(f"[INFO] Env: n_uav={env_cfg.n_uav}, episode_len={env_cfg.episode_len}, lam={env_cfg.lam:.4f}, burst_prob={env_cfg.burst_prob:.4f}, burst_add={env_cfg.burst_add}")

    save_configs(out_dir, env_cfg=env_cfg, ppo_cfg=ppo_cfg)

    train_csv = os.path.join(out_dir, "train_log.csv")
    eval_csv = os.path.join(out_dir, "eval_log.csv")

    # ---- CSV headers (must match plot.py)
    write_csv_header(train_csv, [
        "episode", "return_team", "entropy", "approx_kl", "pi_loss", "v_loss",
        "aoi_mean_train", "aoi_max_train",
        "sat_on_rate_train",
        "action_local_train", "action_edge_train", "action_cloud_train",
        "mask_cloud_ratio_train",
        "completion_throughput_offload_train", "completion_throughput_local_train",
        "completion_uav_ratio_offload_train", "completion_uav_ratio_local_train",
        "queue_mean_train", "queue_std_train",
        "aoi_mean_state_train", "aoi_std_state_train",
        "sat_on_ratio_train",
    ])

    write_csv_header(eval_csv, [
        "episode", "eval_mean", "eval_std",
        "aoi_mean", "aoi_max", "sat_on_rate",
        "action_local", "action_edge", "action_cloud",
        "mask_cloud_ratio",
        "completion_throughput_offload", "completion_throughput_local",
        "completion_uav_ratio_offload", "completion_uav_ratio_local",
        "queue_mean", "queue_std",
        "aoi_mean_state", "aoi_std_state",
        "sat_on_ratio",
    ])

    # ---- train loop
    for ep in range(1, int(args.episodes) + 1):
        buf.reset()
        obs = env.reset()
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)

        ep_ret = 0.0
        ep_ent = 0.0
        steps = 0

        ep_aoi_acc = 0.0
        ep_aoi_max = 0.0
        ep_sat_on = 0.0

        # for action distribution quick print
        action_counts = np.zeros(3, dtype=np.int64)

        for t in range(int(env_cfg.episode_len)):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)

            mask = env.get_action_mask(obs)
            mask = np.asarray(mask, dtype=np.float32)
            mask_t = torch.tensor(mask, dtype=torch.float32, device=device)

            bias_t = None
            if planner is not None:
                bias = planner.compute_bias(obs)
                bias_t = torch.tensor(bias, dtype=torch.float32, device=device)

            act_t, logp_t, v_team, ent = model.act_with_logp(obs_t, mask_t, deterministic=False, bias=bias_t)
            act = act_t.detach().cpu().numpy()
            if act.ndim == 0:
                act = np.array([int(act)], dtype=np.int64)

            # action stats
            for a in act.flatten().tolist():
                if 0 <= int(a) <= 2:
                    action_counts[int(a)] += 1

            next_obs, rew_vec, terminated, truncated, info = env.step(act)
            done = bool(terminated or truncated)

            team_rew = float(np.mean(rew_vec))
            ep_ret += team_rew
            ep_ent += float(ent.item())

            ep_aoi_acc += float(info.get("aoi_mean", 0.0))
            ep_aoi_max = max(ep_aoi_max, float(info.get("aoi_max", 0.0)))
            ep_sat_on += float(info.get("sat_on_before_action", info.get("sat_on", 0.0)))

            buf.store(
                obs=obs_t,
                act=act_t,
                rew=team_rew,
                val=v_team,
                logp=logp_t,
                done=done,
                mask=mask_t,
                bias=bias_t if bias_t is not None else torch.zeros_like(mask_t),
            )

            obs = np.asarray(next_obs, dtype=np.float32)
            if obs.ndim == 1:
                obs = obs.reshape(1, -1)

            steps += 1
            if done:
                break

        buf.finish_path(last_val=0.0, gamma=ppo_cfg.gamma, lam=ppo_cfg.lam)
        data = buf.get()
        stats = ppo_update(model, pi_opt, vf_opt, data, ppo_cfg)

        diag = env.get_diagnostic_stats()

        # write train log
        denom = max(1, steps)
        append_csv(train_csv, [
            ep,
            ep_ret,
            ep_ent / denom,
            stats.get("approx_kl", 0.0),
            stats.get("pi_loss", 0.0),
            stats.get("v_loss", 0.0),
            ep_aoi_acc / denom,
            ep_aoi_max,
            ep_sat_on / denom,

            diag.get("action_local", 0.0),
            diag.get("action_edge", 0.0),
            diag.get("action_cloud", 0.0),
            diag.get("mask_cloud_ratio", 0.0),

            diag.get("completion_throughput_offload", 0.0),
            diag.get("completion_throughput_local", 0.0),
            diag.get("completion_uav_ratio_offload", 0.0),
            diag.get("completion_uav_ratio_local", 0.0),

            diag.get("queue_mean", 0.0),
            diag.get("queue_std", 0.0),
            diag.get("aoi_mean_state", 0.0),
            diag.get("aoi_std_state", 0.0),
            diag.get("sat_on_ratio", 0.0),
        ])

        if ep == 1 or ep % 50 == 0:
            ad = action_counts / max(1, action_counts.sum())
            print(f"[Ep {ep:4d}] ret={ep_ret:9.3f} | ent={ep_ent/denom:6.3f} | "
                  f"Actions L/E/C={ad[0]:.2f}/{ad[1]:.2f}/{ad[2]:.2f} | "
                  f"Diag off_thr={diag.get('completion_throughput_offload',0):.3f} off_uav={diag.get('completion_uav_ratio_offload',0):.3f} mask={diag.get('mask_cloud_ratio',0):.3f}")

        # eval
        if ep == 1 or ep % int(args.eval_every) == 0:
            mean, std, ex = eval_policy(model, env_cfg, int(args.eval_episodes), args.seed, device, planner=planner)

            append_csv(eval_csv, [
                ep, mean, std,
                ex.get("aoi_mean", 0.0),
                ex.get("aoi_max", 0.0),
                ex.get("sat_on_rate", 0.0),

                ex.get("action_local", 0.0),
                ex.get("action_edge", 0.0),
                ex.get("action_cloud", 0.0),
                ex.get("mask_cloud_ratio", 0.0),

                ex.get("completion_throughput_offload", 0.0),
                ex.get("completion_throughput_local", 0.0),
                ex.get("completion_uav_ratio_offload", 0.0),
                ex.get("completion_uav_ratio_local", 0.0),

                ex.get("queue_mean", 0.0),
                ex.get("queue_std", 0.0),
                ex.get("aoi_mean_state", 0.0),
                ex.get("aoi_std_state", 0.0),
                ex.get("sat_on_ratio", 0.0),
            ])

            print(f"  [EVAL@{ep}] ret={mean:.3f} ±{std:.3f} | aoi_mean={ex.get('aoi_mean',0):.2f} aoi_max={ex.get('aoi_max',0):.2f}")
            print(f"  [DIAG] action L/E/C={ex.get('action_local',0):.2f}/{ex.get('action_edge',0):.2f}/{ex.get('action_cloud',0):.2f} "
                  f"mask={ex.get('mask_cloud_ratio',0):.2f} off_thr={ex.get('completion_throughput_offload',0):.2f} off_uav={ex.get('completion_uav_ratio_offload',0):.2f}")

            save_plots(out_dir, train_csv, eval_csv)

    save_plots(out_dir, train_csv, eval_csv)
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
