from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class PPOCfg:
    clip_ratio: float = 0.3
    gamma: float = 0.99
    lam: float = 0.95

    train_iters: int = 10
    batch_size: int = 32

    pi_lr: float = 3e-4
    vf_lr: float = 1e-3

    ent_coef: float = 0.15
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.10


class RolloutBuffer:
    def __init__(self, n_uav: int, obs_dim: int, act_dim: int, T: int, device: str):
        self.N = int(n_uav)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.T = int(T)
        self.device = device

        self.obs = torch.zeros((T, self.N, self.obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((T, self.N), dtype=torch.long, device=device)
        self.mask = torch.ones((T, self.N, self.act_dim), dtype=torch.float32, device=device)
        self.logp = torch.zeros((T, self.N), dtype=torch.float32, device=device)
        self.bias = torch.zeros((T, self.N, self.act_dim), dtype=torch.float32, device=device)

        self.val = torch.zeros((T,), dtype=torch.float32, device=device)
        self.rew = torch.zeros((T,), dtype=torch.float32, device=device)
        self.done = torch.zeros((T,), dtype=torch.float32, device=device)

        self.adv = torch.zeros((T,), dtype=torch.float32, device=device)
        self.ret = torch.zeros((T,), dtype=torch.float32, device=device)

        self.ptr = 0
        self.path_start = 0

    def reset(self):
        self.ptr = 0
        self.path_start = 0

    def store(self, *, obs, act, rew, val, logp, done, mask, bias):
        t = self.ptr
        if t >= self.T:
            raise RuntimeError("RolloutBuffer overflow; increase T or shorten episode_len")

        self.obs[t].copy_(obs)
        self.act[t].copy_(act)
        self.logp[t].copy_(logp)
        self.mask[t].copy_(mask)
        self.bias[t].copy_(bias)

        self.rew[t] = float(rew)

        # ✅ robust scalar conversion
        if isinstance(val, torch.Tensor):
            if val.numel() == 1:
                self.val[t] = val.detach().float().reshape(()).item()
            else:
                self.val[t] = val.detach().float().mean().item()
        else:
            self.val[t] = float(val)

        self.done[t] = float(done)
        self.ptr += 1

    def finish_path(self, last_val: float, gamma: float, lam: float):
        path_end = self.ptr
        rews = torch.cat([self.rew[self.path_start:path_end], torch.tensor([last_val], device=self.device)])
        vals = torch.cat([self.val[self.path_start:path_end], torch.tensor([last_val], device=self.device)])

        gae = 0.0
        for t in reversed(range(path_end - self.path_start)):
            delta = rews[t] + gamma * vals[t + 1] - vals[t]
            gae = delta + gamma * lam * gae
            self.adv[self.path_start + t] = gae

        self.ret[self.path_start:path_end] = self.adv[self.path_start:path_end] + self.val[self.path_start:path_end]
        self.path_start = path_end

    def get(self):
        T = self.ptr
        adv = self.adv[:T]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return {
            "obs": self.obs[:T],
            "act": self.act[:T],
            "mask": self.mask[:T],
            "bias": self.bias[:T],
            "logp": self.logp[:T],
            "ret": self.ret[:T],
            "adv": adv,
        }


def ppo_update(model, pi_opt, vf_opt, data, cfg: PPOCfg):
    obs = data["obs"]  # (T, N, obs_dim)
    act = data["act"]  # (T, N)
    mask = data["mask"]  # (T, N, act_dim)
    bias = data["bias"]  # (T, N, act_dim)
    logp_old = data["logp"]
    ret = data["ret"]  # (T,)
    adv = data["adv"]  # (T,)

    T, N, obs_dim = obs.shape

    # Flatten the time and agent dimensions
    obs_f = obs.reshape(T * N, obs_dim)  # (T*N, obs_dim)
    act_f = act.reshape(T * N)  # (T*N,)
    mask_f = mask.reshape(T * N, -1)  # (T*N, act_dim)
    bias_f = bias.reshape(T * N, -1)  # (T*N, act_dim)
    logp_old_f = logp_old.reshape(T * N)  # (T*N,)

    # Expand team-level targets to per-agent
    ret_f = ret.repeat_interleave(N)  # (T*N,)
    adv_f = adv.repeat_interleave(N)  # (T*N,)

    idx = np.arange(T * N)
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "approx_kl": 0.0}

    for _ in range(int(cfg.train_iters)):
        np.random.shuffle(idx)
        batches = np.array_split(idx, max(1, (T * N) // int(cfg.batch_size)))

        batch_stats = {"pi_loss": 0.0, "v_loss": 0.0, "approx_kl": 0.0}
        batch_count = 0

        for b in batches:
            b = torch.as_tensor(b, device=obs.device, dtype=torch.long)
            obs_b = obs_f[b]  # (batch_size, obs_dim)
            act_b = act_f[b]  # (batch_size,)
            mask_b = mask_f[b]  # (batch_size, act_dim)
            bias_b = bias_f[b]  # (batch_size, act_dim)
            logp_old_b = logp_old_f[b]  # (batch_size,)
            ret_b = ret_f[b]  # (batch_size,)
            adv_b = adv_f[b]  # (batch_size,)

            # 关键修复：分离输入张量，避免计算图重复使用
            obs_b = obs_b.detach().requires_grad_(True)
            act_b = act_b.detach()
            mask_b = mask_b.detach()
            bias_b = bias_b.detach() if bias_b is not None else None
            logp_old_b = logp_old_b.detach()
            ret_b = ret_b.detach()
            adv_b = adv_b.detach()

            # Model now handles both 2D and 3D inputs
            logp_b, ent_b = model.logp_and_ent(obs_b, act_b, mask_b, bias=bias_b)

            # Ensure logp_b is 1D
            if logp_b.dim() > 1:
                logp_b = logp_b.flatten()
            if logp_old_b.dim() > 1:
                logp_old_b = logp_old_b.flatten()

            ratio = torch.exp(logp_b - logp_old_b)

            clip_adv = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv_b
            pi_loss = -(torch.min(ratio * adv_b, clip_adv)).mean() - cfg.ent_coef * ent_b.mean()

            v_pred = model.value(obs_b)  # (B,)
            v_loss = 0.5 * (v_pred - ret_b).pow(2).mean()

            loss = pi_loss + cfg.vf_coef * v_loss

            pi_opt.zero_grad(set_to_none=True)
            vf_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            pi_opt.step()
            vf_opt.step()

            approx_kl = (logp_old_b - logp_b).mean().detach().cpu().item()
            batch_stats["pi_loss"] += float(pi_loss.detach().cpu().item())
            batch_stats["v_loss"] += float(v_loss.detach().cpu().item())
            batch_stats["approx_kl"] += float(approx_kl)
            batch_count += 1

        # 更新总统计量
        if batch_count > 0:
            stats["pi_loss"] += batch_stats["pi_loss"] / batch_count
            stats["v_loss"] += batch_stats["v_loss"] / batch_count
            stats["approx_kl"] += batch_stats["approx_kl"] / batch_count

        # 检查KL散度是否超过目标值
        if batch_count > 0 and (batch_stats["approx_kl"] / batch_count) > cfg.target_kl:
            break

    denom = float(max(1, cfg.train_iters))
    stats["pi_loss"] /= denom
    stats["v_loss"] /= denom
    stats["approx_kl"] /= denom
    return stats