#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass
import numpy as np


@dataclass
class MPCPlannerCfg:
    horizon: int = 3
    beta: float = 1.0  # bias scale


class RollingMPCPlanner:
    """
    路线A：简化预测模型（使用 cfg 中的服务率/能耗/卫星可用等做 rolling 估算）
    融合方式B2：输出 logits bias，交给 PPO 做 soft guidance（不会硬替换动作）
    """

    def __init__(self, env_cfg, mpc_cfg: MPCPlannerCfg):
        self.env_cfg = env_cfg
        self.cfg = mpc_cfg

        # 这些名字要和你的 EnvCfg 对齐（没有就给默认）
        self.mu_local = float(getattr(env_cfg, "local_mu", 3))
        self.mu_edge = float(getattr(env_cfg, "edge_mu", 6))
        self.mu_cloud = float(getattr(env_cfg, "center_mu", 8))

        self.e_local = float(getattr(env_cfg, "e_local", 1.0))
        self.e_edge = float(getattr(env_cfg, "e_edge", 2.0))
        self.e_cloud = float(getattr(env_cfg, "e_cloud", 3.0))

        self.aoi_max = float(getattr(env_cfg, "aoi_max", 50.0))

    def compute_bias(self, obs: np.ndarray) -> np.ndarray:
        """
        obs: (n_uav, obs_dim) numpy
        return bias: (n_uav, 3) numpy, added to policy logits
        """
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim != 2:
            # 若是单 UAV obs，扩成 (1,obs_dim)
            obs = obs.reshape(1, -1)

        n_uav = obs.shape[0]
        bias = np.zeros((n_uav, 3), dtype=np.float32)

        # 你环境的观测维度不固定，这里只做“弱假设”：
        # - queue 取 obs[:,0]（若不对，可在这里改成对应索引）
        # - aoi   取 obs[:,1]
        # - sat_on取 obs[:,2]
        q = obs[:, 0] if obs.shape[1] >= 1 else np.zeros(n_uav, np.float32)
        aoi = obs[:, 1] if obs.shape[1] >= 2 else np.ones(n_uav, np.float32)
        sat_on = obs[:, 2] if obs.shape[1] >= 3 else np.ones(n_uav, np.float32)

        # 规则：队列越大越倾向 edge/cloud；AoI 越大越倾向 offload 完成刷新
        qn = np.clip(q / (np.max(q) + 1e-6), 0.0, 1.0)
        an = np.clip(aoi / self.aoi_max, 0.0, 1.0)

        # 本地：省能耗，但（按你设定）不刷新 AoI => 对高 AoI 时降低偏好
        bias[:, 0] += 0.2 * (1.0 - qn) - 0.6 * an

        # 边缘：中等折中
        bias[:, 1] += 0.6 * qn + 0.4 * an

        # 云：只有 sat_on 时才鼓励
        bias[:, 2] += (0.8 * qn + 0.8 * an) * (sat_on > 0.5).astype(np.float32) - 0.2 * (sat_on <= 0.5).astype(np.float32)

        return self.cfg.beta * bias