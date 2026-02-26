#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_2d_obs(obs: torch.Tensor) -> torch.Tensor:
    # obs: (n_uav, obs_dim) or (batch, n_uav, obs_dim)
    if obs.dim() == 2:
        return obs
    if obs.dim() == 3:
        return obs
    raise ValueError(f"obs dim must be 2 or 3, got {obs.shape}")


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)

        self.pi_net = nn.Sequential(
            nn.Linear(self.obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, self.act_dim),
        )
        self.v_net = nn.Sequential(
            nn.Linear(self.obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def _masked_logits(self, logits: torch.Tensor, mask: torch.Tensor, bias: torch.Tensor | None):
        # logits: (..., act_dim)
        # mask : same prefix (..., act_dim), entries 0/1
        # bias : same as logits, optional
        if bias is not None:
            logits = logits + bias
        # illegal -> very negative
        logits = logits.masked_fill(mask <= 0.0, -1e9)
        return logits

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        obs = _ensure_2d_obs(obs)
        if obs.dim() == 2:
            # (n_uav, obs_dim) -> team scalar by mean pooling
            pooled = obs.mean(dim=0, keepdim=True)  # (1, obs_dim)
            v = self.v_net(pooled).squeeze(-1).squeeze(0)  # scalar
            return v
        else:
            # (batch, n_uav, obs_dim) -> (batch,) scalar values
            pooled = obs.mean(dim=1)  # (batch, obs_dim)
            v = self.v_net(pooled).squeeze(-1)  # (batch,)
            return v

    def act(self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False, bias: torch.Tensor | None = None):
        obs = _ensure_2d_obs(obs)
        logits = self.pi_net(obs)  # (n_uav, act_dim) or (batch,n_uav,act_dim) if obs is 3d (not used here)
        logits = self._masked_logits(logits, mask, bias)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            return torch.argmax(dist.probs, dim=-1)
        return dist.sample()

    def act_with_logp(self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False,
                      bias: torch.Tensor | None = None):
        obs = _ensure_2d_obs(obs)
        logits = self.pi_net(obs)
        logits = self._masked_logits(logits, mask, bias)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            act = torch.argmax(dist.probs, dim=-1)
        else:
            act = dist.sample()
        logp = dist.log_prob(act)  # (n_uav,)
        ent = dist.entropy().mean()
        v_team = self.value(obs)  # scalar
        return act, logp, v_team, ent

    def logp_and_ent(self, obs: torch.Tensor, act: torch.Tensor, mask: torch.Tensor, bias: torch.Tensor | None = None):
        """
        For PPO update:
        obs : (B*n, obs_dim) or (B, n, obs_dim)
        act : (B*n,) or (B, n) (int64)
        mask: (B*n, act_dim) or (B, n, act_dim)
        bias: (B*n, act_dim) or (B, n, act_dim) or None

        Returns:
        logp: (B*n,) or (B, n)
        ent: scalar
        """
        # 保存原始维度以便后续恢复
        original_obs_dim = obs.dim()
        original_act_dim = act.dim()

        # 如果obs是2D，检查是否需要重塑为3D
        if obs.dim() == 2:
            # 尝试根据其他输入推断形状
            if act.dim() == 2:
                # act是2D (B, n)，使用其形状
                B, n = act.shape
                obs = obs.reshape(B, n, -1)
                if mask.dim() == 2:
                    mask = mask.reshape(B, n, -1)
                if bias is not None and bias.dim() == 2:
                    bias = bias.reshape(B, n, -1)
            elif mask.dim() == 3:
                # mask是3D (B, n, act_dim)，使用其形状
                B, n, _ = mask.shape
                obs = obs.reshape(B, n, -1)
                act = act.reshape(B, n)
                if bias is not None and bias.dim() == 2:
                    bias = bias.reshape(B, n, -1)
            else:
                # 无法推断，假设n=1
                B = obs.shape[0]
                obs = obs.reshape(B, 1, -1)
                act = act.reshape(B, 1)
                if mask.dim() == 2:
                    mask = mask.reshape(B, 1, -1)
                if bias is not None and bias.dim() == 2:
                    bias = bias.reshape(B, 1, -1)

        # 现在obs应该是3D
        logits = self.pi_net(obs)  # (B, n, act_dim)
        logits = self._masked_logits(logits, mask, bias)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(act)  # (B, n)
        ent = dist.entropy().mean()  # scalar

        # 如果需要，将logp重塑回原始格式
        if original_obs_dim == 2 and original_act_dim == 1:
            logp = logp.reshape(-1)  # 展平为(B*n,)

        return logp, ent