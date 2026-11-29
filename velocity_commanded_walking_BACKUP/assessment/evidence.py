"""Persistence, plotting, and honest summaries for assessment experiments."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "velocity_walking_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from agent import PPOAgent
from environment import MSHumanWalkingEnv
from training.train import set_global_seeds
from video.render_trial import render_walking_trial


def prepare_experiment(config: Dict[str, Any], experiment_dir: str) -> Tuple[str, str]:
    """Save the resolved config and deterministic initial policy before training."""
    root = Path(experiment_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing assessment evidence: {root}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "videos").mkdir(exist_ok=True)
    with (root / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    seed = int(config.get("seed", 42))
    set_global_seeds(seed)
    env = MSHumanWalkingEnv(config=config)
    try:
        obs, _ = env.reset(seed=seed)
        agent = PPOAgent(
            obs_dim=int(obs.size),
            act_dim=int(env.action_space.shape[0]),
            config=config,
            num_envs=int(config.get("training", {}).get("num_envs", 1)),
        )
        initial = root / "checkpoints" / "initial_model.pt"
        agent.save(str(initial), metadata={
            "experiment_name": config.get("experiment_name"),
            "global_steps": 0,
            "obs_dim": int(obs.size),
            "act_dim": int(env.action_space.shape[0]),
            "seed": seed,
            "checkpoint_stage": "initial",
        })
    finally:
        env.close()

    video_path = root / "videos" / "initial_policy.mp4"
    video_meta = render_walking_trial(
        config, str(video_path), checkpoint_path=str(initial),
        command_velocity=0.50, max_steps=300, seed=seed, policy_mode="trained",
    )
    _write_json(root / "videos" / "initial_policy.json", video_meta)
    return str(initial), str(video_path)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _step_checkpoints(checkpoint_dir: Path) -> List[Tuple[int, Path]]:
    found: List[Tuple[int, Path]] = []
    for p in checkpoint_dir.glob("step_*.pt"):
        match = re.fullmatch(r"step_(\d+)\.pt", p.name)
        if match:
            found.append((int(match.group(1)), p))
    return sorted(found)


def _plot_series(path: Path, x: Iterable[Any], y: Iterable[Any], title: str,
                 xlabel: str, ylabel: str, label: Optional[str] = None) -> None:
    xv, yv = list(x), list(y)
    if not xv or not yv:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(xv, yv, linewidth=1.5, label=label)
    if label:
        ax.legend()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generate_plots(experiment_dir: str) -> List[str]:
    root = Path(experiment_dir)
    log_dir = root / "logs"
    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = log_dir / "episode_metrics.csv"
    updates_path = log_dir / "training_metrics.csv"
    if not episodes_path.exists() or not updates_path.exists():
        return []
    episodes = pd.read_csv(episodes_path)
    updates = pd.read_csv(updates_path)
    written: List[str] = []

    def episode_plot(file: str, col: str, title: str, ylabel: str) -> None:
        if col in episodes and len(episodes):
            target = plot_dir / file
            _plot_series(target, episodes["global_steps"], episodes[col], title,
                         "Training steps", ylabel)
            written.append(str(target))

    episode_plot("episode_reward.png", "episode_reward", "Episode reward", "Reward")
    episode_plot("episode_length.png", "episode_length", "Episode length", "Steps")
    episode_plot("velocity_tracking_error.png", "vel_mae", "Velocity tracking error", "Mean absolute error (m/s)")
    if len(episodes) and {"command_velocity", "mean_vx"}.issubset(episodes.columns):
        target = plot_dir / "commanded_vs_actual_velocity.png"
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.plot(episodes["global_steps"], episodes["command_velocity"], label="Commanded", alpha=0.8)
        ax.plot(episodes["global_steps"], episodes["mean_vx"], label="Actual mean", alpha=0.8)
        ax.set(title="Commanded vs actual velocity by episode", xlabel="Training steps", ylabel="Velocity (m/s)")
        ax.grid(True, alpha=0.25); ax.legend(); fig.tight_layout(); fig.savefig(target, dpi=150); plt.close(fig)
        written.append(str(target))

    for col, file, title, ylabel in [
        ("entropy", "policy_entropy.png", "Policy entropy", "Gaussian entropy (sum over actions)"),
        ("action_std", "action_standard_deviation.png", "Policy action standard deviation", "Mean action standard deviation"),
    ]:
        if col in updates and len(updates):
            target = plot_dir / file
            _plot_series(target, updates["global_steps"], updates[col], title, "Training steps", ylabel)
            written.append(str(target))

    if len(episodes) and "termination_reason" in episodes:
        counts = episodes["termination_reason"].fillna("unknown").value_counts()
        target = plot_dir / "termination_reasons.png"
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        counts.sort_values().plot.barh(ax=ax)
        ax.set(title="Episode termination reasons", xlabel="Episode count", ylabel="Reason")
        ax.grid(axis="x", alpha=0.25); fig.tight_layout(); fig.savefig(target, dpi=150); plt.close(fig)
        written.append(str(target))
        is_fall = episodes["termination_reason"].fillna("").astype(str).ne("time_limit")
        fall_rate = is_fall.astype(float).expanding().mean()
        target = plot_dir / "cumulative_fall_rate.png"
        _plot_series(target, episodes["global_steps"], fall_rate, "Cumulative early termination rate",
                     "Training steps", "Fraction of completed episodes ending early")
        written.append(str(target))

    if len(updates) and "mean_episode_reward" in updates:
        target = plot_dir / "update_reward.png"
        _plot_series(target, updates["global_steps"], updates["mean_episode_reward"],
                     "Mean recent episode reward by PPO update", "Training steps", "Mean reward")
        written.append(str(target))
    return written


def _record_video(config: Dict[str, Any], checkpoint: Path, output: Path,
                  stage: str, seed: int) -> Dict[str, Any]:
    meta = render_walking_trial(
        config, str(output), checkpoint_path=str(checkpoint), command_velocity=0.50,
        max_steps=300, seed=seed, fps=30, policy_mode="trained",
    )
    meta["checkpoint_stage"] = stage
    _write_json(output.with_suffix(".json"), meta)
    return meta


def finalize_experiment(config: Dict[str, Any], experiment_dir: str,
                        training_summary: Optional[Dict[str, Any]],
                        reused_diagnostic: bool = False) -> Dict[str, Any]:
    """Render milestone policies, make actual-data plots, and write interpretation."""
    root = Path(experiment_dir)
    ckpt_dir = root / "checkpoints"
    video_dir = root / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    training_summary = training_summary or {}
    videos: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    initial_meta_path = video_dir / "initial_policy.json"
    if initial_meta_path.exists():
        videos["initial"] = json.loads(initial_meta_path.read_text(encoding="utf-8"))

    step_paths = _step_checkpoints(ckpt_dir)
    target = int(config.get("training", {}).get("total_timesteps", 0)) // 2
    intermediate = min(step_paths, key=lambda x: abs(x[0] - target))[1] if step_paths else None
    requested: List[Tuple[str, Path]] = []
    if intermediate and intermediate.exists():
        requested.append(("intermediate", intermediate))
    for stage, key in [("best", "best"), ("final", "final")]:
        p = Path(training_summary.get("checkpoints", {}).get(key, ckpt_dir / f"{key}_model.pt"))
        if not p.is_absolute() and not p.exists():
            p = root / p
        if not p.exists():
            p = ckpt_dir / f"{key}_model.pt"
        if p.exists():
            requested.append((stage, p))
    if not any(stage == "intermediate" for stage, _ in requested):
        latest = Path(training_summary.get("checkpoints", {}).get("latest", ckpt_dir / "latest_model.pt"))
        if not latest.is_absolute() and not latest.exists(): latest = root / latest
        if not latest.exists(): latest = ckpt_dir / "latest_model.pt"
        if latest.exists(): requested.insert(0, ("intermediate_fallback", latest))

    for stage, checkpoint in requested:
        try:
            out = video_dir / f"{stage}_policy.mp4"
            videos[stage] = _record_video(config, checkpoint, out, stage, int(config.get("seed", 42)))
        except Exception as exc:  # Preserve other artifacts, then stop before the next experiment.
            errors.append(f"{stage} video: {type(exc).__name__}: {exc}")

    # At least preserve one actual failure clip when the policy produces one.
    training_failure = video_dir / "training_failure.mp4"
    if training_failure.exists():
        shutil.copy2(training_failure, video_dir / "failure_policy.mp4")
        detail_path = video_dir / "training_failure.json"
        detail = json.loads(detail_path.read_text(encoding="utf-8")) if detail_path.exists() else {}
        detail.update({"copied_actual_video": True, "source_video": "training_failure.mp4"})
        _write_json(video_dir / "failure_policy.json", detail)
    failure_clips = [m for m in videos.values() if m.get("terminated_early")
                     and m.get("termination_reason") not in ("time_limit", "healthy")]
    if not training_failure.exists() and failure_clips:
        source_name = next(name for name, meta in videos.items() if meta in failure_clips)
        source_mp4 = video_dir / f"{source_name}_policy.mp4"
        dest = video_dir / "failure_policy.mp4"
        if source_mp4.exists():
            shutil.copy2(source_mp4, dest)
            _write_json(video_dir / "failure_policy.json", {
                "source_video": source_mp4.name,
                "source_checkpoint_stage": source_name,
                "failure_reason": videos[source_name].get("termination_reason"),
                "copied_actual_video": True,
            })
    elif not training_failure.exists() and not failure_clips:
        search_checkpoint = next((p for _, p in requested if p.exists()), None)
        found_failure = False
        if search_checkpoint:
            for seed in range(int(config.get("seed", 42)) + 100, int(config.get("seed", 42)) + 104):
                attempt = video_dir / f".failure_search_{seed}.mp4"
                try:
                    meta = render_walking_trial(
                        config, str(attempt), checkpoint_path=str(search_checkpoint),
                        command_velocity=0.50, max_steps=500, seed=seed, fps=30,
                        policy_mode="trained", deterministic=False,
                    )
                    if meta.get("terminated_early") and meta.get("termination_reason") not in ("time_limit", "healthy"):
                        dest = video_dir / "failure_policy.mp4"
                        os.replace(attempt, dest)
                        meta["checkpoint_stage"] = "stochastic_failure_search"
                        meta["seed"] = seed
                        _write_json(video_dir / "failure_policy.json", meta)
                        found_failure = True
                        break
                    attempt.unlink(missing_ok=True)
                except Exception as exc:
                    errors.append(f"failure video seed {seed}: {type(exc).__name__}: {exc}")
                    attempt.unlink(missing_ok=True)
        if not found_failure:
            _write_json(video_dir / "failure_policy.json", {
                "captured": False,
                "note": "No early failure was reproduced in the available deterministic milestone clips or four stochastic policy trials.",
            })

    plots = generate_plots(str(root))
    ep_path = root / "logs" / "episode_metrics.csv"
    update_path = root / "logs" / "training_metrics.csv"
    episodes = pd.read_csv(ep_path) if ep_path.exists() else pd.DataFrame()
    updates = pd.read_csv(update_path) if update_path.exists() else pd.DataFrame()
    episodes_n = len(episodes)
    if episodes_n and "termination_reason" in episodes:
        reasons = episodes["termination_reason"].fillna("unknown").value_counts().to_dict()
        falls = int(episodes["termination_reason"].fillna("").astype(str).ne("time_limit").sum())
        fall_rate = falls / episodes_n
    else:
        reasons, falls, fall_rate = {}, 0, float("nan")
    if len(episodes) and "episode_reward" in episodes:
        half = max(1, len(episodes) // 2)
        first_reward = float(episodes["episode_reward"].iloc[:half].mean())
        last_reward = float(episodes["episode_reward"].iloc[half:].mean()) if len(episodes) > half else float("nan")
        mean_len = float(episodes["episode_length"].mean()) if "episode_length" in episodes else float("nan")
        mean_mae = float(episodes["vel_mae"].mean()) if "vel_mae" in episodes else float("nan")
    else:
        first_reward = last_reward = mean_len = mean_mae = float("nan")
    def fmt(x: float) -> str:
        return "not available" if not np.isfinite(x) else f"{x:.3f}"
    cfg_ppo = config.get("ppo", {})
    lines = [
        f"# Results summary — {config.get('experiment_name', root.name)}", "",
        f"- Status: {training_summary.get('status', 'reused diagnostic' if reused_diagnostic else 'complete')}",
        f"- Seed: {config.get('seed', 'unknown')}; training steps: {training_summary.get('global_steps_completed', config.get('training', {}).get('total_timesteps', 'unknown'))}",
        f"- PPO: learning rate {cfg_ppo.get('learning_rate')}; entropy coefficient {cfg_ppo.get('ent_coef')}",
        f"- Source: {'reused compatible prior diagnostic run (source retained unchanged)' if reused_diagnostic else 'new local run'}", "",
        "## Observed results", "",
        f"- Completed episodes: {episodes_n}; PPO update rows: {len(updates)}.",
        f"- Mean episode reward: first half {fmt(first_reward)}, second half {fmt(last_reward)}.",
        f"- Mean episode length: {fmt(mean_len)} steps; mean velocity MAE: {fmt(mean_mae)} m/s.",
        f"- Early termination rate: {fmt(fall_rate)} ({falls}/{episodes_n}); reasons: `{json.dumps(reasons, sort_keys=True)}`.",
        f"- Videos captured: {', '.join(videos.keys()) or 'none'}; failure video: {'present' if (video_dir / 'failure_policy.mp4').exists() else 'not reproduced'}.",
        "- The policy is not described as stable walking unless the recorded velocity tracking and episode outcomes support that conclusion.", "",
        "## Exploration and exploitation", "",
        "Policy entropy and mean action standard deviation are plotted from the recorded PPO update CSV. These describe policy randomness over training; their trend alone does not establish walking quality.", "",
        "## Evidence", "",
        "- Training logs: `logs/training_metrics.csv`, `logs/episode_metrics.csv`.",
        "- Checkpoints: `checkpoints/`.", "- Actual simulation videos: `videos/`.",
        "- Plots are generated only from the CSV data in this experiment folder.",
    ]
    if reused_diagnostic:
        lines.extend(["", "## Reused-run startup policy", "",
                      "The diagnostic run did not save its startup weights. Its initial-policy clip uses a policy reinitialized from the diagnostic's recorded seed and config; the original midpoint, best, and final checkpoints are preserved copies."])
    if errors:
        lines.extend(["", "## Evidence capture issues", "", *[f"- {e}" for e in errors]])
    if training_summary.get("error"):
        lines.extend(["", "## Training interruption", "", f"- {training_summary['error']}"])
    summary_path = root / "results_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {
        "experiment_name": config.get("experiment_name"),
        "training_summary": training_summary,
        "episodes": episodes_n,
        "termination_reasons": reasons,
        "early_termination_rate": fall_rate,
        "videos": videos,
        "plots": plots,
        "errors": errors,
        "reused_diagnostic": reused_diagnostic,
    }
    _write_json(root / "evidence_manifest.json", report)
    if errors:
        raise RuntimeError("Evidence capture incomplete: " + "; ".join(errors))
    return report
