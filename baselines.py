# 这里保留一个基线占位（可扩展成 greedy / always-local / always-edge 等）
import numpy as np


def always_local(obs, mask=None):
    n = obs.shape[0]
    return np.zeros((n,), dtype=np.int64)
