"""Automated ReportLab PDF report generator populated strictly from logged artifacts."""

import json
import os
from typing import Any, Dict, List
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawCentredString(letter[0] / 2.0, 0.45 * inch, f"Velocity-Commanded Musculoskeletal Walking RL Evaluation Report  |  Page {doc.page}")
    canvas.restoreState()


def _styled_table(data: List[List[Any]], col_widths: List[float], styles) -> Table:
    cell_style = ParagraphStyle("TblCell", parent=styles["Normal"], fontSize=8, leading=10)
    hdr_style = ParagraphStyle("TblHdr", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.white, fontName="Helvetica-Bold")
    wrapped = []
    for r_idx, row in enumerate(data):
        st = hdr_style if r_idx == 0 else cell_style
        wrapped.append([Paragraph(str(c), st) for c in row])
    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    return tbl


def generate_pdf_report(
    output_pdf: str = "results/reports/Velocity_Commanded_Walking_Evaluation_Report.pdf",
    baseline_log_dir: str = "logs/baseline",
    baseline_eval_dir: str = "results/metrics/baseline",
    exp_csv_path: str = "results/tables/experiment_comparison.csv",
    video_meta_csv: str = "results/videos/video_metadata.csv",
    graphs_dir: str = "results/graphs",
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_pdf)), exist_ok=True)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f4e79"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2c3e50"))
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=5)
    cap_style = ParagraphStyle("Caption", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"), spaceAfter=8)

    with open(os.path.join(baseline_log_dir, "training_summary.json"), "r", encoding="utf-8") as f:
        train_sum = json.load(f)
    with open(os.path.join(baseline_eval_dir, "eval_results.json"), "r", encoding="utf-8") as f:
        eval_res = json.load(f)

    ov = eval_res["overall_summary"]
    story: List[Any] = []

    story.append(Paragraph("Velocity-Commanded Musculoskeletal Walking via Proximal Policy Optimization", ParagraphStyle("Title", parent=styles["Title"], fontSize=18, leading=22, textColor=colors.HexColor("#1f4e79"))))
    story.append(Paragraph("Comprehensive RL Pipeline, Biomechanical Evaluation, Curriculum Analysis, and Hyperparameter Study on MS-Human-700", ParagraphStyle("Sub", parent=styles["Normal"], fontSize=10.5, textColor=colors.HexColor("#444444"), spaceAfter=12)))

    # 1-2. Introduction & Objectives
    story.append(Paragraph("1. Project Introduction & 2. Objectives", h1))
    story.append(Paragraph(
        "This report evaluates a velocity-commanded bipedal walking controller built on the MS-Human-700 Phase 2 musculoskeletal model in MuJoCo. "
        "Unlike the prior Sit-to-Stand squat setup (which welded heels and locked pelvic/hip/subtalar joints), this system unlocks full bipedal locomotion "
        "while preserving the 578 Hill-type muscle actuators, 36 kinematic degrees of freedom, and reference rendering configuration. "
        "The objective is to train a single command-conditioned PPO policy capable of tracking commanded forward speeds from 0.20 m/s to 0.80 m/s, "
        "handling mid-episode command changes, and systematically evaluating hyperparameter sensitivity.",
        body,
    ))

    # 3-6. Model, Architecture, Obs, Action
    story.append(Paragraph("3. MuJoCo Model & Environment, 4. RL Architecture, 5. Observation & 6. Action Spaces", h1))
    meta = eval_res.get("checkpoint_metadata", {})
    obs_dim = meta.get("obs_dim", "verified dynamically")
    act_dim = meta.get("act_dim", 578)
    story.append(Paragraph(
        f"Model: MS-Human-700-Walking.xml (derived from MS-Human-700-Phase2.xml; nq=36, nv=36, nu={act_dim} Hill-type muscle actuators, "
        f"ctrlrange=[0, 1], timestep=0.002s, frame_skip=5, dt=0.01s). "
        f"Observation space: modular {obs_dim}-dimensional vector (joint positions excluding pelvis_tx, joint velocities, pelvis relative position & height, "
        f"pelvis linear & angular velocities, trunk orientation quaternion & Euler angles, upper trunk angular velocity, bilateral heel/toe ground forces & contact flags, "
        f"578 muscle activation states, and target velocity command + tracking error), normalized via online Welford RunningMeanStd. "
        f"Action space: {act_dim}-dimensional continuous box [-1, 1] linearly mapped to [0, 1] with EMA action smoothing (alpha=0.25).",
        body,
    ))

    # 7-10. Reward, PPO, Training, Curriculum
    story.append(Paragraph("7. Reward Function, 8. PPO Hyperparameters, 9. Training Methodology & 10. Curriculum Learning", h1))
    story.append(Paragraph(
        "Reward structure: R_total = w_velocity * R_velocity + w_posture * R_posture + w_gait * R_gait + w_stability * R_stability - w_effort * C_effort - w_fall * C_fall, "
        "where R_velocity = exp(-((v_actual - v_commanded)^2) / sigma_v^2). "
        f"Baseline training ran {train_sum['global_steps_completed']} timesteps across {train_sum['episodes_completed']} episodes on {train_sum['device']} "
        f"in {train_sum['wall_time_sec']} s ({train_sum['mean_fps']} steps/s), using 4-stage curriculum learning (upright balance -> slow walk -> velocity range -> command transitions).",
        body,
    ))
    if train_sum.get("curriculum_transitions"):
        ct_rows = [["From Stage", "To Stage", "Global Steps", "Mean Ep Len", "Mean Vel MAE", "Reason"]]
        for ct in train_sum["curriculum_transitions"]:
            ct_rows.append([ct["from_stage"], ct["to_stage"], ct["global_steps"], f"{ct['mean_ep_len']:.1f}", f"{ct['mean_vel_mae']:.3f}", ct["reason"]])
        story.append(_styled_table(ct_rows, [1.1*inch, 1.1*inch, 0.8*inch, 0.8*inch, 0.8*inch, 2.2*inch], styles))
        story.append(Spacer(1, 8))

    # 11. Hyperparameter Experiments
    story.append(Paragraph("11. Hyperparameter Experiments", h1))
    if os.path.exists(exp_csv_path):
        df_exp = pd.read_csv(exp_csv_path)
        exp_rows = [["Experiment", "Status", "LR", "Ent", "Reward (Mean)", "Vel MAE (m/s)", "Success (%)", "Dur (s)"]]
        for _, r in df_exp.iterrows():
            exp_rows.append([
                r["experiment_name"],
                r["status"],
                f"{r['learning_rate']:.4g}",
                f"{r['ent_coef']:.3g}",
                f"{r.get('final_mean_reward', float('nan')):.1f}" if pd.notna(r.get("final_mean_reward")) else "N/A",
                f"{r.get('eval_vel_mae_mean', float('nan')):.3f}" if pd.notna(r.get("eval_vel_mae_mean")) else "N/A",
                f"{r.get('eval_walking_success_pct', float('nan')):.1f}%" if pd.notna(r.get("eval_walking_success_pct")) else "N/A",
                f"{r.get('eval_ep_duration_mean', float('nan')):.2f}" if pd.notna(r.get("eval_ep_duration_mean")) else "N/A",
            ])
        story.append(_styled_table(exp_rows, [1.5*inch, 0.75*inch, 0.65*inch, 0.55*inch, 0.85*inch, 0.85*inch, 0.8*inch, 0.65*inch], styles))
        story.append(Spacer(1, 8))

    # 12-18. Results Tables
    story.append(Paragraph("12. Training Results & 13-18. Velocity Tracking, Gait, Stability, Muscle & Metric Summary", h1))
    df_vel = pd.read_csv(os.path.join(baseline_eval_dir, "eval_summary.csv"))
    vel_rows = [["Cmd Vel (m/s)", "Actual Vx (m/s)", "MAE (m/s)", "RMSE (m/s)", "Success (%)", "Fall (%)", "Dur (s)", "Step Freq (Hz)", "Muscle Act"]]
    for _, r in df_vel.iterrows():
        vel_rows.append([
            f"{r['target_velocity']:.2f}",
            f"{r['mean_actual_vx_mean']:.3f} ± {r['mean_actual_vx_std']:.3f}",
            f"{r['vel_mae_mean']:.3f} ± {r['vel_mae_std']:.3f}",
            f"{r['vel_rmse_mean']:.3f}",
            f"{r['walking_success_mean']*100:.1f}%",
            f"{r['fell_mean']*100:.1f}%",
            f"{r['episode_duration_s_mean']:.2f}",
            f"{r['step_frequency_hz_mean']:.2f}",
            f"{r['mean_muscle_act_mean']:.3f}",
        ])
    story.append(_styled_table(vel_rows, [0.7*inch, 1.1*inch, 0.9*inch, 0.7*inch, 0.65*inch, 0.6*inch, 0.6*inch, 0.75*inch, 0.65*inch], styles))
    story.append(Spacer(1, 8))

    story.append(Paragraph(
        f"Overall Evaluation Summary across all independent trials (n={ov['vel_mae']['n']}): "
        f"Velocity MAE = {ov['vel_mae']['mean']:.4f} ± {ov['vel_mae']['std']:.4f} m/s (95% CI [{ov['vel_mae']['ci_low']:.4f}, {ov['vel_mae']['ci_high']:.4f}]), "
        f"RMSE = {ov['vel_rmse']['mean']:.4f} m/s, Walking Success Rate = {ov['walking_success']['mean']*100:.1f}%, "
        f"Fall Rate = {ov['fell']['mean']*100:.1f}%, Mean Episode Duration = {ov['episode_duration_s']['mean']:.2f} s, "
        f"Pelvis Height Std = {ov['pelvis_height_std']['mean']:.4f} m, Lateral Drift RMS = {ov['lateral_drift_rms_m']['mean']:.4f} m, "
        f"Cumulative Control Effort = {ov['cumulative_control_effort']['mean']:.2f}.",
        body,
    ))

    # 19. Embedded Graphs
    story.append(PageBreak())
    story.append(Paragraph("19. Logged Training, Evaluation, Biomechanical & Hyperparameter Graphs", h1))
    graph_candidates = []
    for sub in [os.path.join(graphs_dir, "baseline"), graphs_dir]:
        if os.path.isdir(sub):
            for fn in sorted(os.listdir(sub)):
                if fn.endswith(".png") and not fn.startswith("_"):
                    graph_candidates.append(os.path.join(sub, fn))
    for gpath in graph_candidates:
        story.append(Image(gpath, width=6.2 * inch, height=3.4 * inch))
        story.append(Paragraph(f"Figure: {os.path.basename(gpath)}", cap_style))

    # 20. Video References
    story.append(Paragraph("20. MuJoCo Rendered Video References", h1))
    if os.path.exists(video_meta_csv):
        df_vid = pd.read_csv(video_meta_csv)
        vrows = [["Video File", "Mode", "Cmd (m/s)", "Frames", "Duration (s)", "Mean Vx", "Vel MAE", "Reason"]]
        for _, r in df_vid.iterrows():
            vrows.append([
                r["video_file"], r["policy_mode"], r["command_velocity"],
                int(r["frames_recorded"]), f"{r['duration_s']:.2f}",
                f"{r['mean_actual_vx']:.3f}", f"{r['vel_mae']:.3f}", r["termination_reason"],
            ])
        story.append(_styled_table(vrows, [1.85*inch, 0.9*inch, 0.65*inch, 0.5*inch, 0.65*inch, 0.6*inch, 0.6*inch, 0.9*inch], styles))
        story.append(Spacer(1, 8))

    # 21-23. Limitations, Conclusion, Reproducibility
    story.append(Paragraph("21. Limitations, 22. Conclusion & 23. Reproducibility Details", h1))
    story.append(Paragraph(
        "Limitations: (1) MS-Human-700-Phase2.xml mounts the upper torso rigidly onto the pelvis with 0 spinal joints, meaning the 478 torso actuators "
        "do not generate spinal joint moments even though they remain part of the 578-actuator control vector. (2) Training in limited compute budgets "
        "(quick/moderate timesteps on CPU) yields partial locomotion/balancing improvement rather than asymptotic marathon gait convergence; any incomplete "
        "or short-horizon results are explicitly reported as observed above without extrapolation. "
        "Reproducibility: Exact package versions are pinned in requirements.txt, resolved YAML configs are saved in logs/<exp>/resolved_config.yaml, "
        "and deterministic seeds control environment resets, PyTorch weights, and evaluation trials.",
        body,
    ))

    doc = SimpleDocTemplate(output_pdf, pagesize=letter, leftMargin=0.6*inch, rightMargin=0.6*inch, topMargin=0.6*inch, bottomMargin=0.7*inch)
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return os.path.abspath(output_pdf)
