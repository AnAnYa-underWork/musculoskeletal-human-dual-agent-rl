"""Fast integration test verifying training, eval, plots, video, and PDF report."""

import copy
import os
import sys
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from training.train import train_walking
from evaluation import evaluate_checkpoint
from visualization import (
    generate_training_plots,
    generate_velocity_plots,
    generate_gait_plots,
    generate_stability_plots,
)
from video.render_trial import render_walking_trial
from experiments.experiment_registry import write_experiment_yaml_files
from report import generate_pdf_report


def test_full_pipeline_smoke(tmp_path):
    with open("configs/baseline.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    write_experiment_yaml_files(cfg)
    assert os.path.exists("configs/learning_rate.yaml")
    assert os.path.exists("configs/entropy.yaml")
    assert os.path.exists("configs/reward_variations.yaml")

    cfg["experiment_name"] = "_int_smoke"
    cfg["training"]["num_envs"] = 2
    cfg["training"]["total_timesteps"] = 1024
    cfg["training"]["save_freq_steps"] = 512
    cfg["ppo"]["n_steps"] = 256
    cfg["ppo"]["batch_size"] = 128
    cfg["ppo"]["n_epochs"] = 2
    cfg["curriculum"]["enabled"] = False

    run_dir = str(tmp_path / "run")
    summary = train_walking(cfg, output_dir=run_dir)
    ckpt = summary["checkpoints"]["best"]
    if not os.path.exists(ckpt):
        ckpt = summary["checkpoints"]["final"]

    eval_dir = str(tmp_path / "eval")
    evaluate_checkpoint(
        checkpoint_path=ckpt,
        config=cfg,
        out_dir=eval_dir,
        velocities=[0.20, 0.50],
        trials_per_velocity=2,
        max_steps=80,
        run_command_change_trial=True,
    )
    assert os.path.exists(os.path.join(eval_dir, "eval_results.json"))

    gdir = str(tmp_path / "graphs")
    sub_g = os.path.join(gdir, "baseline")
    t_figs = generate_training_plots(summary["log_dir"], sub_g, prefix="baseline")
    v_figs = generate_velocity_plots(eval_dir, sub_g, prefix="baseline")
    g_figs = generate_gait_plots(eval_dir, sub_g, prefix="baseline")
    s_figs = generate_stability_plots(eval_dir, sub_g, prefix="baseline")
    assert len(t_figs) == 12
    assert len(v_figs) >= 5
    assert len(g_figs) >= 5
    assert len(s_figs) >= 3

    vpath = str(tmp_path / "videos" / "test.mp4")
    vmeta = render_walking_trial(cfg, vpath, checkpoint_path=ckpt, command_velocity=0.50, max_steps=30)
    assert os.path.exists(vpath)
    assert vmeta["frames_recorded"] >= 2

    import pandas as pd
    vcsv = str(tmp_path / "videos" / "video_metadata.csv")
    pd.DataFrame([vmeta]).to_csv(vcsv, index=False)

    pdf_path = str(tmp_path / "report.pdf")
    generate_pdf_report(
        output_pdf=pdf_path,
        baseline_log_dir=summary["log_dir"],
        baseline_eval_dir=eval_dir,
        exp_csv_path="",
        video_meta_csv=vcsv,
        graphs_dir=gdir,
    )
    assert os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 5000
