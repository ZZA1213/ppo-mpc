# marl/io.py
import os
import csv
import json
import numpy as np


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_csv_header(path: str, header: list):
    ensure_dir(os.path.dirname(path) or ".")
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)


def append_csv(path: str, row: list):
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)


def _json_safe(obj):
    # recursively convert numpy types
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64, np.float16)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


def save_configs(out_dir: str, *, env_cfg=None, ppo_cfg=None, extra: dict | None = None):
    ensure_dir(out_dir)
    out = {}
    if env_cfg is not None:
        out["env_cfg"] = _json_safe(getattr(env_cfg, "__dict__", env_cfg))
    if ppo_cfg is not None:
        out["ppo_cfg"] = _json_safe(getattr(ppo_cfg, "__dict__", ppo_cfg))
    if extra is not None:
        out["extra"] = _json_safe(extra)

    with open(os.path.join(out_dir, "configs.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
