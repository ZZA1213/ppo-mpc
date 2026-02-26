#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-UAV task offloading environment with AoI and rich diagnostics.

Key design:
- Discrete-time slotted system, t = 0..episode_len-1
- N UAVs, each step chooses action in {0:local, 1:edge, 2:cloud}
- Hard constraint: cloud only allowed when sat_on==1 (action mask)
- AoI: by default ONLY refreshed when offloaded task (edge/cloud) completes.
- sat_on and interference state I are updated at END of step, effective for NEXT step.
- Rich diagnostics for debugging PPO/MPC.

Return signature:
    obs, reward_vec, terminated, truncated, info
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class EnvCfg:
    # basic
    n_uav: int = 4
    episode_len: int = 50
    seed: int = 0

    # traffic (per-UAV)
    lam: float = 3.0
    burst_prob: float = 0.10
    burst_add: int = 6

    # queue
    q_max: int = 50

    # service rates (tasks per step)
    local_mu: int = 4
    edge_mu: int = 6
    center_mu: int = 8

    # edge/cloud capacity per step (how many UAVs can be granted service)
    edge_cap: int = 999999
    cloud_cap: int = 999999

    # AoI
    aoi_max: float = 50.0
    local_updates_aoi: bool = False  # user requirement default: False

    # satellite window
    sat_on_init: int = 1
    sat_toggle_period: int = 10  # sat_on flips every this many steps

    # interference Markov chain
    # I in {0,1,2} : low/med/high interference state
    # P_I[i] is transition probabilities from state i -> {0,1,2}
    P_I: tuple = (
        (0.80, 0.15, 0.05),
        (0.20, 0.60, 0.20),
        (0.10, 0.20, 0.70),
    )

    # energy model (per task) base cost for each action
    e_local: float = 0.5
    e_edge: float = 1.0
    e_cloud: float = 1.4
    # interference multiplier for comm energy (edge/cloud)
    e_I_mult: tuple = (1.0, 1.3, 1.7)

    # reward weights (you can override from train.py)
    r_w_thr: float = 2.0
    r_w_aoi: float = 0.5
    r_w_queue: float = 0.3
    r_w_energy: float = 0.2
    r_w_fair: float = 0.1
    r_w_drop: float = 0.5

    # sparse bonus weight (keep small)
    sparse_weight: float = 0.1

    # AoI penalty piecewise thresholds (normalized)
    aoi_t1: float = 0.2
    aoi_t2: float = 0.6


class MultiUAVEnv:
    """
    Observation per UAV (obs_dim=6 by default):
      [ queue_norm,
        aoi_norm,
        sat_on (0/1),
        I_norm,
        srv_rem_norm,
        last_action_norm ]
    """
    def __init__(self, cfg: EnvCfg):
        self.cfg = cfg
        self.n_uav = int(getattr(cfg, "n_uav", 4))
        self.episode_len = int(getattr(cfg, "episode_len", 50))

        self.act_dim = 3
        self.obs_dim = 6

        self.rng = np.random.default_rng(int(getattr(cfg, "seed", 0)))

        # states
        self.t = 0
        self.queue = np.zeros(self.n_uav, dtype=np.int32)
        self.aoi = np.ones(self.n_uav, dtype=np.float32)  # start at 1
        self.last_action = np.zeros(self.n_uav, dtype=np.int32)

        # service pipeline per UAV
        self.srv_rem = np.zeros(self.n_uav, dtype=np.int32)     # remaining steps for in-service job
        self.srv_mode = np.zeros(self.n_uav, dtype=np.int32)    # 0/1/2
        self.srv_gen_t = -np.ones(self.n_uav, dtype=np.int32)   # generation time of job being served

        # satellite / interference
        self.sat_on = int(getattr(cfg, "sat_on_init", 1))
        self._sat_rem = int(getattr(cfg, "sat_toggle_period", 10))
        self.I = 0  # interference state
        self.P_I = np.asarray(getattr(cfg, "P_I", EnvCfg.P_I), dtype=np.float64)

        # fairness tracking (cumulative completions)
        self.comp_cum_all = np.zeros(self.n_uav, dtype=np.int32)
        self.comp_cum_offload = np.zeros(self.n_uav, dtype=np.int32)

        # ========== diagnostics ==========
        self.reset_stats()

    # ---------------- diagnostics ----------------
    def reset_stats(self):
        """Reset episode-level diagnostic statistics."""
        self.action_counts_episode = {0: 0, 1: 0, 2: 0}

        self.offload_completion_counts = np.zeros(self.n_uav, dtype=np.int32)  # per UAV (episode)
        self.local_completion_counts = np.zeros(self.n_uav, dtype=np.int32)   # per UAV (episode)

        self.mask_cloud_counts = 0            # number of steps sat_on_before_action==0
        self.sat_on_episode_count = 0         # sum sat_on_before_action across steps

        self.queue_levels = []                # list of queue snapshots [T, N]
        self.aoi_levels = []                  # list of AoI snapshots [T, N]

        self.offload_throughput_steps = []    # per-step offload completion throughput (per UAV normalized)

    def get_diagnostic_stats(self) -> dict:
        """Get aggregated diagnostics for current episode."""
        total_steps = max(1, len(self.queue_levels))
        total_actions = max(1, sum(self.action_counts_episode.values()))

        action_dist = {
            "local": float(self.action_counts_episode.get(0, 0)) / float(total_actions),
            "edge": float(self.action_counts_episode.get(1, 0)) / float(total_actions),
            "cloud": float(self.action_counts_episode.get(2, 0)) / float(total_actions),
        }

        mask_cloud_ratio = float(self.mask_cloud_counts) / float(total_steps)
        sat_on_ratio = float(self.sat_on_episode_count) / float(total_steps)

        completion_uav_ratio_offload = float(np.mean(self.offload_completion_counts > 0))
        completion_uav_ratio_local = float(np.mean(self.local_completion_counts > 0))

        completion_throughput_offload = float(np.mean(self.offload_throughput_steps)) if self.offload_throughput_steps else 0.0

        if self.queue_levels:
            q_arr = np.asarray(self.queue_levels, dtype=np.float32)
            queue_mean = float(q_arr.mean())
            queue_std = float(q_arr.std())
        else:
            queue_mean = queue_std = 0.0

        if self.aoi_levels:
            a_arr = np.asarray(self.aoi_levels, dtype=np.float32)
            aoi_mean = float(a_arr.mean())
            aoi_std = float(a_arr.std())
        else:
            aoi_mean = aoi_std = 0.0

        return {
            "action_dist": action_dist,
            "mask_cloud_ratio": mask_cloud_ratio,
            "sat_on_ratio": sat_on_ratio,

            "completion_throughput_offload": completion_throughput_offload,
            "completion_uav_ratio_offload": completion_uav_ratio_offload,
            "completion_uav_ratio_local": completion_uav_ratio_local,

            "queue_mean": queue_mean,
            "queue_std": queue_std,
            "aoi_mean": aoi_mean,
            "aoi_std": aoi_std,
        }

    # ---------------- core API ----------------
    def reset(self):
        self.t = 0
        self.queue[:] = 0
        self.aoi[:] = 1.0
        self.last_action[:] = 0

        self.srv_rem[:] = 0
        self.srv_mode[:] = 0
        self.srv_gen_t[:] = -1

        self.sat_on = int(getattr(self.cfg, "sat_on_init", 1))
        self._sat_rem = int(getattr(self.cfg, "sat_toggle_period", 10))
        self.I = 0

        self.comp_cum_all[:] = 0
        self.comp_cum_offload[:] = 0

        self.reset_stats()
        obs = self._get_obs()
        return obs

    def get_action_mask(self, obs=None):
        """Mask shape: (n_uav, 3). Cloud (2) masked if sat_on==0."""
        mask = np.ones((self.n_uav, 3), dtype=np.float32)
        if int(self.sat_on) == 0:
            mask[:, 2] = 0.0
        return mask

    def step(self, actions: np.ndarray):
        cfg = self.cfg
        actions = np.asarray(actions, dtype=np.int32).reshape(-1)
        if actions.size != self.n_uav:
            raise ValueError(f"actions must be shape ({self.n_uav},), got {actions.shape}")

        # ======= snapshot states used for THIS step decisions =======
        sat_on_before_action = int(self.sat_on)
        I_before_action = int(self.I)

        # diagnostics: actions/mask/sat
        for a in actions.tolist():
            a = int(a)
            if a in self.action_counts_episode:
                self.action_counts_episode[a] += 1
        if sat_on_before_action == 0:
            self.mask_cloud_counts += 1
        self.sat_on_episode_count += sat_on_before_action

        # apply hard constraint: if sat is off, force cloud->edge (or local) to avoid illegal actions
        if sat_on_before_action == 0:
            actions = actions.copy()
            actions[actions == 2] = 1  # redirect to edge
        self.last_action[:] = actions

        # ======= arrivals (per UAV) =======
        lam = float(getattr(cfg, "lam", 3.0))
        burst_prob = float(getattr(cfg, "burst_prob", 0.10))
        burst_add = int(getattr(cfg, "burst_add", 6))

        arrivals = self.rng.poisson(lam=lam, size=self.n_uav).astype(np.int32)
        burst_happened = bool(self.rng.random() < burst_prob)
        if burst_happened:
            arrivals += burst_add

        # enqueue with drop
        q_max = int(getattr(cfg, "q_max", 50))
        dropped = 0
        for i in range(self.n_uav):
            new_q = int(self.queue[i]) + int(arrivals[i])
            if new_q > q_max:
                dropped += new_q - q_max
                new_q = q_max
            self.queue[i] = new_q

        # ======= service progression & completion =======
        # 1) progress current in-service jobs
        completion_happened = np.zeros(self.n_uav, dtype=np.int32)
        completed_mode = -np.ones(self.n_uav, dtype=np.int32)
        completed_gen = -np.ones(self.n_uav, dtype=np.int32)

        for i in range(self.n_uav):
            if self.srv_rem[i] > 0:
                self.srv_rem[i] -= 1
                if self.srv_rem[i] <= 0:
                    # completed
                    completion_happened[i] = 1
                    completed_mode[i] = int(self.srv_mode[i])
                    completed_gen[i] = int(self.srv_gen_t[i])
                    self.srv_mode[i] = 0
                    self.srv_gen_t[i] = -1

        # 2) start new service for idle UAVs according to action and budgets
        # budgets choose which UAVs can use edge/cloud this step
        edge_cap = int(getattr(cfg, "edge_cap", 999999))
        cloud_cap = int(getattr(cfg, "cloud_cap", 999999))
        edge_budget = edge_cap if edge_cap > 0 else 999999
        cloud_budget = (cloud_cap if (cloud_cap > 0 and sat_on_before_action == 1) else 0)

        # candidates: idle, have queue > 0, choose action 1/2
        idle = (self.srv_rem == 0) & (self.queue > 0)

        # edge allocation (deterministic: longest queue first)
        idx_edge = np.where(idle & (actions == 1))[0]
        if idx_edge.size > 0:
            if idx_edge.size > edge_budget:
                qlens = self.queue[idx_edge]
                pick = idx_edge[np.argsort(-qlens)[:edge_budget]]
            else:
                pick = idx_edge
            # start edge service: 1-step pipeline by default
            self.srv_rem[pick] = 1
            self.srv_mode[pick] = 1
            self.srv_gen_t[pick] = self.t  # generation time of update being served
            # dequeue ONE task as the update unit
            self.queue[pick] = np.maximum(0, self.queue[pick] - 1)

        # cloud allocation (deterministic: longest queue first)
        idx_cloud = np.where(idle & (actions == 2))[0]
        if idx_cloud.size > 0 and cloud_budget > 0:
            if idx_cloud.size > cloud_budget:
                qlens = self.queue[idx_cloud]
                pick = idx_cloud[np.argsort(-qlens)[:cloud_budget]]
            else:
                pick = idx_cloud
            self.srv_rem[pick] = 2  # cloud takes 2 steps by default
            self.srv_mode[pick] = 2
            self.srv_gen_t[pick] = self.t
            self.queue[pick] = np.maximum(0, self.queue[pick] - 1)

        # local service for idle UAVs selecting local: instant within step (mu tasks)
        local_mu = int(getattr(cfg, "local_mu", 4))
        local_completed = np.zeros(self.n_uav, dtype=np.int32)
        idx_local = np.where(idle & (actions == 0))[0]
        if idx_local.size > 0:
            # serve up to local_mu tasks (but only 1 is considered "fresh update" unit, aligned with AoI semantics)
            for i in idx_local.tolist():
                served = min(int(self.queue[i]), max(0, local_mu))
                if served > 0:
                    self.queue[i] -= served
                    local_completed[i] = 1  # completed "something locally" (for throughput-all)
                    # If you want local to refresh AoI, enable cfg.local_updates_aoi

        # ======= throughput counters =======
        completion_offload = (completion_happened == 1) & (completed_mode != 0)
        completion_local = (completion_happened == 1) & (completed_mode == 0)

        completion_cnt_offload = int(completion_offload.sum())
        completion_cnt_pipe_local = int(completion_local.sum())
        completion_cnt_local_instant = int(local_completed.sum())
        completion_cnt_all = completion_cnt_offload + completion_cnt_pipe_local + completion_cnt_local_instant

        # diagnostics completion counts
        self.offload_completion_counts += completion_offload.astype(np.int32)
        # count local "completion" as either pipe-local or instant-local
        self.local_completion_counts += (completion_local.astype(np.int32) + local_completed.astype(np.int32))

        # per-step offload throughput normalized by N
        self.offload_throughput_steps.append(float(completion_cnt_offload) / max(1.0, float(self.n_uav)))

        # ======= AoI update =======
        # increase AoI by 1 each step
        self.aoi = np.minimum(float(getattr(cfg, "aoi_max", 50.0)), self.aoi + 1.0)

        # refresh AoI when OFFLOAD completion happens
        for i in range(self.n_uav):
            if completion_offload[i] and completed_gen[i] >= 0:
                # age since generation of completed update
                new_aoi = float(self.t - int(completed_gen[i]) + 1)
                new_aoi = max(1.0, min(float(getattr(cfg, "aoi_max", 50.0)), new_aoi))
                self.aoi[i] = new_aoi

        # optional: local completion refreshes AoI if enabled (default False)
        if bool(getattr(cfg, "local_updates_aoi", False)):
            for i in range(self.n_uav):
                if local_completed[i] > 0:
                    self.aoi[i] = 1.0

        # ======= costs: energy / delay proxies =======
        # energy per UAV per step based on selected action and interference
        e_local = float(getattr(cfg, "e_local", 0.5))
        e_edge = float(getattr(cfg, "e_edge", 1.0))
        e_cloud = float(getattr(cfg, "e_cloud", 1.4))
        e_mult = getattr(cfg, "e_I_mult", (1.0, 1.3, 1.7))
        e_mult = float(e_mult[I_before_action]) if len(e_mult) >= 3 else 1.0

        energy = np.zeros(self.n_uav, dtype=np.float32)
        for i in range(self.n_uav):
            if actions[i] == 0:
                energy[i] = e_local
            elif actions[i] == 1:
                energy[i] = e_edge * e_mult
            else:
                energy[i] = e_cloud * e_mult

        # delay proxy: queue length (backlog) + service remaining
        delay = self.queue.astype(np.float32) + self.srv_rem.astype(np.float32)

        # ======= reward shaping =======
        N = float(self.n_uav)

        # 1) throughput reward (bounded 0..1)
        r_thr = float(completion_cnt_all) / max(1.0, N)  # all completions normalized
        r_thr = float(np.clip(r_thr, 0.0, 1.0))

        # 2) AoI piecewise penalty (0..1 normalized)
        aoi_max = float(getattr(cfg, "aoi_max", 50.0))
        a_norm = np.clip(self.aoi / max(1e-6, aoi_max), 0.0, 1.0)
        t1 = float(getattr(cfg, "aoi_t1", 0.2))
        t2 = float(getattr(cfg, "aoi_t2", 0.6))
        aoi_pen = np.zeros_like(a_norm, dtype=np.float32)
        for i, a in enumerate(a_norm):
            if a < t1:
                aoi_pen[i] = 0.0
            elif a < t2:
                aoi_pen[i] = 0.5 * a
            else:
                aoi_pen[i] = a * a
        r_aoi = -float(np.mean(aoi_pen))

        # 3) queue cubic penalty
        q_norm = np.clip(self.queue.astype(np.float32) / max(1.0, float(q_max)), 0.0, 1.0)
        r_queue = -float(np.mean(q_norm ** 3))

        # 4) energy penalty
        e_max = max(e_cloud * max(1.0, e_mult), e_edge * max(1.0, e_mult), e_local)
        r_energy = -float(np.mean(energy / max(1e-6, e_max)))

        # 5) drop penalty (normalized)
        r_drop = -float(dropped) / max(1.0, float(self.n_uav * q_max))

        # 6) fairness reward (Gini on cumulative ALL completions)
        gini = self._gini(self.comp_cum_all.astype(np.float32))
        r_fair = float(1.0 - gini)

        # update cumulative completions
        self.comp_cum_all += (completion_happened.astype(np.int32) + local_completed.astype(np.int32))
        self.comp_cum_offload += completion_offload.astype(np.int32)

        # 7) sparse bonuses (keep small)
        sparse_w = float(getattr(cfg, "sparse_weight", 0.1))
        completed_once_ratio = float(np.mean(self.comp_cum_offload > 0))
        sparse_bonus = 0.0
        if dropped == 0:
            sparse_bonus += 0.1 * sparse_w
        sparse_bonus += 0.2 * completed_once_ratio * sparse_w

        # total reward (team)
        team_reward = (
            float(getattr(cfg, "r_w_thr", 2.0)) * r_thr
            + float(getattr(cfg, "r_w_aoi", 0.5)) * r_aoi
            + float(getattr(cfg, "r_w_queue", 0.3)) * r_queue
            + float(getattr(cfg, "r_w_energy", 0.2)) * r_energy
            + float(getattr(cfg, "r_w_fair", 0.1)) * r_fair
            + float(getattr(cfg, "r_w_drop", 0.5)) * r_drop
            + sparse_bonus
        )
        reward_vec = np.full((self.n_uav,), float(team_reward), dtype=np.float32)

        # ======= diagnostics trajectories =======
        self.queue_levels.append(self.queue.copy())
        self.aoi_levels.append(self.aoi.copy())

        # ======= time advances & terminal =======
        self.t += 1
        terminated = bool(self.t >= self.episode_len)
        truncated = False

        # ======= update sat_on and interference for NEXT step =======
        self._sat_step()
        self._interference_step()

        obs = self._get_obs()

        info = {
            # key metrics
            "aoi_mean": float(np.mean(self.aoi)),
            "aoi_max": float(np.max(self.aoi)),
            "queue_sum": int(self.queue.sum()),
            "dropped": int(dropped),

            # sat / interference timing (important for debugging)
            "sat_on_before_action": sat_on_before_action,
            "sat_on_after_step": int(self.sat_on),
            "I_before_action": I_before_action,
            "I_after_step": int(self.I),

            # throughput counters
            "completion_cnt_all": int(completion_cnt_all),
            "completion_cnt_offload": int(completion_cnt_offload),
            "completion_cnt_local": int(completion_cnt_pipe_local + completion_cnt_local_instant),

            # rewards components (for logging)
            "r_thr": float(r_thr),
            "r_aoi": float(r_aoi),
            "r_queue": float(r_queue),
            "r_energy": float(r_energy),
            "r_drop": float(r_drop),
            "r_fair": float(r_fair),
            "sparse_bonus": float(sparse_bonus),

            # diagnostics helpers (optional)
            "mask_cloud_ratio_step": float(1.0 if sat_on_before_action == 0 else 0.0),
            "offload_throughput_step": float(completion_cnt_offload) / max(1.0, float(self.n_uav)),
            "completed_once_ratio": float(completed_once_ratio),
        }

        return obs, reward_vec, terminated, truncated, info

    # ---------------- internal ----------------
    def _get_obs(self):
        q_max = float(getattr(self.cfg, "q_max", 50))
        aoi_max = float(getattr(self.cfg, "aoi_max", 50.0))

        queue_norm = np.clip(self.queue.astype(np.float32) / max(1.0, q_max), 0.0, 1.0)
        aoi_norm = np.clip(self.aoi.astype(np.float32) / max(1e-6, aoi_max), 0.0, 1.0)

        sat = np.full((self.n_uav,), float(self.sat_on), dtype=np.float32)
        I_norm = np.full((self.n_uav,), float(self.I) / 2.0, dtype=np.float32)

        srv_rem_norm = np.clip(self.srv_rem.astype(np.float32) / 3.0, 0.0, 1.0)
        last_act_norm = np.clip(self.last_action.astype(np.float32) / 2.0, 0.0, 1.0)

        obs = np.stack([queue_norm, aoi_norm, sat, I_norm, srv_rem_norm, last_act_norm], axis=1)
        return obs.astype(np.float32)

    def _sat_step(self):
        """Update sat_on at END of step, effective for next step."""
        self._sat_rem -= 1
        if self._sat_rem <= 0:
            self.sat_on = 1 - int(self.sat_on)
            self._sat_rem = int(getattr(self.cfg, "sat_toggle_period", 10))

    def _interference_step(self):
        """Update interference state I at END of step, effective for next step."""
        P = np.asarray(self.P_I, dtype=np.float64)
        row = P[int(self.I)].copy()
        s = float(row.sum())
        if not np.isfinite(s) or s <= 0:
            row = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            row = row / s
        self.I = int(self.rng.choice(3, p=row))

    @staticmethod
    def _gini(x: np.ndarray) -> float:
        """Gini coefficient for non-negative vector."""
        x = np.asarray(x, dtype=np.float64).copy()
        x[x < 0] = 0
        if x.size == 0:
            return 0.0
        s = float(x.sum())
        if s <= 1e-12:
            return 0.0
        x = np.sort(x)
        n = x.size
        idx = np.arange(1, n + 1, dtype=np.float64)
        g = (2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n
        return float(np.clip(g, 0.0, 1.0))