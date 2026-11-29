"""Build a compact comparison only from saved per-experiment CSV evidence."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "velocity_walking_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDER = ["baseline", "experiment_a", "experiment_b"]


def collect(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for name in ORDER:
        exp = root / name
        ep_path = exp / "logs" / "episode_metrics.csv"
        upd_path = exp / "logs" / "training_metrics.csv"
        summary_path = exp / "logs" / "training_summary.json"
        if not ep_path.exists() or not upd_path.exists() or not summary_path.exists():
            raise FileNotFoundError(f"Missing saved evidence for {name}: {ep_path}, {upd_path}, or {summary_path}")
        ep = pd.read_csv(ep_path)
        upd = pd.read_csv(upd_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cfg = __import__("yaml").safe_load((exp / "config.yaml").read_text(encoding="utf-8"))
        reason = ep["termination_reason"].fillna("").astype(str) if len(ep) else pd.Series(dtype=str)
        early = int(reason.ne("time_limit").sum()) if len(reason) else 0
        rows.append({
            "experiment": name,
            "learning_rate": float(cfg["ppo"]["learning_rate"]),
            "entropy_coefficient": float(cfg["ppo"]["ent_coef"]),
            "seed": int(cfg["seed"]),
            "training_steps": int(summary.get("global_steps_completed", cfg["training"]["total_timesteps"])),
            "source": "reused diagnostic" if name == "experiment_b" and summary.get("provenance") else "new local run",
            "episodes": int(len(ep)),
            "mean_episode_reward": float(ep["episode_reward"].mean()) if len(ep) else np.nan,
            "mean_episode_length": float(ep["episode_length"].mean()) if len(ep) else np.nan,
            "mean_velocity_mae": float(ep["vel_mae"].mean()) if len(ep) else np.nan,
            "early_termination_rate": float(early / len(ep)) if len(ep) else np.nan,
            "termination_reasons": "; ".join(f"{k}: {v}" for k, v in reason.value_counts().items()),
            "mean_policy_entropy": float(upd["entropy"].mean()) if "entropy" in upd and len(upd) else np.nan,
            "final_policy_entropy": float(upd["entropy"].iloc[-1]) if "entropy" in upd and len(upd) else np.nan,
            "mean_action_std": float(upd["action_std"].mean()) if "action_std" in upd and len(upd) else np.nan,
            "final_action_std": float(upd["action_std"].iloc[-1]) if "action_std" in upd and len(upd) else np.nan,
        })
    return pd.DataFrame(rows)


def write_comparison(root: str = "assessment_results") -> pd.DataFrame:
    out = Path(root)
    df = collect(out)
    csv_path = out / "comparison.csv"
    df.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    items = [
        ("mean_episode_reward", "Mean episode reward", "Reward"),
        ("mean_velocity_mae", "Mean velocity tracking error", "MAE (m/s)"),
        ("mean_episode_length", "Mean episode length", "Steps"),
        ("early_termination_rate", "Early termination rate", "Fraction"),
        ("mean_policy_entropy", "Mean policy entropy", "Entropy"),
        ("mean_action_std", "Mean action standard deviation", "Std"),
    ]
    labels = ["Baseline", "Experiment A", "Experiment B"]
    for ax, (col, title, ylabel) in zip(axes.flat, items):
        ax.bar(labels, df[col], color=["#3973ac", "#5aa469", "#c98236"])
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Actual recorded experiment comparison (same seed and step budget)")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)

    columns = ["learning_rate", "entropy_coefficient", "training_steps", "episodes",
               "mean_episode_reward", "mean_velocity_mae", "mean_episode_length",
               "early_termination_rate", "mean_policy_entropy", "mean_action_std", "source"]
    lines = [
        "# Hyperparameter comparison", "",
        "All values below are calculated from the recorded per experiment CSV logs. Runs use seed 42 and a 16,384 step budget. Baseline and A are new CPU runs. Experiment B reuses the compatible `_diag_learn` run; its original files remain unchanged.", "",
        "No run achieved stable walking in the recorded evidence. Mean episode metrics are descriptive; this small comparison is not a statistical significance test.", "",
        "| Experiment | " + " | ".join(columns) + " |",
        "|---|" + "|".join(["---:"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                vals.append(f"{value:.4f}")
            else:
                vals.append(str(value))
        lines.append(f"| {row['experiment']} | " + " | ".join(vals) + " |")
    lines.extend(["", "## Reading the comparison", "",
                  "Lower velocity MAE means closer average velocity tracking. Episode length and early termination rate describe stability under this environment's termination rules. Entropy and action standard deviation describe policy randomness, not walking success. See each experiment folder for milestone videos, failure clips, raw logs, checkpoints, and time-series plots.", "",
                  "Comparison graph: `comparison.png`. Source table: `comparison.csv`."])
    (out / "comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


if __name__ == "__main__":
    frame = write_comparison()
    print(frame.to_string(index=False))
