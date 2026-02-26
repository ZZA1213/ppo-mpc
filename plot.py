#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import matplotlib.pyplot as plt


def _safe_read_csv(path: str):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _plot_line(df, x, y_list, title, xlabel, ylabel, save_path):
    plt.figure()
    if df.empty or (x not in df.columns):
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    for y in y_list:
        if y in df.columns:
            plt.plot(df[x].values, df[y].values, label=y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_plots(out_dir: str, train_csv: str, eval_csv: str):
    os.makedirs(out_dir, exist_ok=True)

    tr = _safe_read_csv(train_csv)
    ev = _safe_read_csv(eval_csv)

    # -------------------------
    # Eval plots
    # -------------------------
    _plot_line(
        ev, "episode", ["aoi_mean", "aoi_max"],
        "Evaluation AoI", "Episode", "AoI",
        os.path.join(out_dir, "fig_eval_aoi.png"),
    )

    _plot_line(
        ev, "episode", ["eval_mean"],
        "Evaluation return (greedy)", "Episode", "Return",
        os.path.join(out_dir, "fig_eval_return.png"),
    )

    _plot_line(
        ev, "episode", ["sat_on_rate"],
        "Eval diagnostics (sat_on_rate)", "Episode", "Rate",
        os.path.join(out_dir, "fig_eval_sat_on_rate.png"),
    )

    # throughput & uav ratio (eval)
    _plot_line(
        ev, "episode",
        [
            "completion_throughput_all",
            "completion_throughput_offload",
            "completion_uav_ratio_offload",
            "mask_cloud_ratio",
        ],
        "Eval diagnostics (throughput & completion_uav_ratio)",
        "Episode", "Value",
        os.path.join(out_dir, "fig_eval_throughput_and_uav_ratio.png"),
    )

    # -------------------------
    # Train plots
    # -------------------------
    _plot_line(
        tr, "episode", ["aoi_mean_train", "aoi_max_train"],
        "Training AoI", "Episode", "AoI",
        os.path.join(out_dir, "fig_train_aoi.png"),
    )

    _plot_line(
        tr, "episode", ["return_team"],
        "Training return", "Episode", "Return",
        os.path.join(out_dir, "fig_train_return.png"),
    )

    _plot_line(
        tr, "episode", ["sat_on_rate_train"],
        "Train diagnostics (sat_on_rate)", "Episode", "Rate",
        os.path.join(out_dir, "fig_train_sat_on_rate.png"),
    )

    _plot_line(
        tr, "episode",
        [
            "completion_throughput_all",
            "completion_throughput_offload",
            "completion_uav_ratio_offload",
            "mask_cloud_ratio",
        ],
        "Train diagnostics (throughput & completion_uav_ratio)",
        "Episode", "Value",
        os.path.join(out_dir, "fig_train_throughput_and_uav_ratio.png"),
    )

    # action distribution plot (optional)
    _plot_line(
        tr, "episode", ["action_local", "action_edge", "action_cloud"],
        "Train diagnostics (action distribution)", "Episode", "Probability",
        os.path.join(out_dir, "fig_train_action_dist.png"),
    )