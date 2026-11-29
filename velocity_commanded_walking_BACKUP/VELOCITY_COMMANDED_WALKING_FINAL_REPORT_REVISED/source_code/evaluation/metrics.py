"""Biomechanical, gait, stability, and velocity-tracking evaluation metrics."""

from typing import Any, Dict, List
import numpy as np


def _compute_step_response_metrics(
    times: np.ndarray, vx: np.ndarray, v_cmd: np.ndarray
) -> Dict[str, float]:
    """Compute rise time, settling time (within +/-15% or 0.08 m/s), and overshoot."""
    if len(times) < 5:
        return {"rise_time_s": float("nan"), "settling_time_s": float("nan"), "overshoot_pct": 0.0}

    # Analyze relative to the first commanded velocity segment (or last step change)
    diffs = np.abs(np.diff(v_cmd))
    change_indices = np.where(diffs > 0.02)[0]
    start_idx = int(change_indices[-1] + 1) if len(change_indices) > 0 else 0

    t_seg = times[start_idx:] - times[start_idx]
    v_seg = vx[start_idx:]
    target = float(v_cmd[-1])
    v0 = float(vx[start_idx]) if start_idx > 0 else 0.0
    delta = target - v0

    if abs(delta) < 0.05:
        return {"rise_time_s": 0.0, "settling_time_s": 0.0, "overshoot_pct": 0.0}

    # Rise time: 10% -> 90% of step change
    v10 = v0 + 0.1 * delta
    v90 = v0 + 0.9 * delta
    if delta > 0:
        idx10 = np.where(v_seg >= v10)[0]
        idx90 = np.where(v_seg >= v90)[0]
        peak = float(np.max(v_seg))
        overshoot = max(0.0, (peak - target) / abs(delta)) * 100.0
    else:
        idx10 = np.where(v_seg <= v10)[0]
        idx90 = np.where(v_seg <= v90)[0]
        peak = float(np.min(v_seg))
        overshoot = max(0.0, (target - peak) / abs(delta)) * 100.0

    rise_time = float(t_seg[idx90[0]] - t_seg[idx10[0]]) if (len(idx10) > 0 and len(idx90) > 0 and idx90[0] >= idx10[0]) else float("nan")

    # Settling time: last time error exceeds max(0.15 * |target|, 0.08 m/s)
    tol = max(0.15 * abs(target), 0.08)
    outside = np.where(np.abs(v_seg - target) > tol)[0]
    if len(outside) == 0:
        settling_time = 0.0
    elif outside[-1] < len(t_seg) - 5:
        settling_time = float(t_seg[outside[-1] + 1])
    else:
        settling_time = float("nan")

    return {
        "rise_time_s": rise_time,
        "settling_time_s": settling_time,
        "overshoot_pct": float(overshoot),
    }


def _compute_gait_metrics(traj: Dict[str, np.ndarray]) -> Dict[str, float]:
    times = traj["sim_time"]
    r_con = traj["r_contact"] > 0.5
    l_con = traj["l_contact"] > 0.5
    r_fx = traj["r_foot_x"]
    l_fx = traj["l_foot_x"]

    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    r_duty = float(np.mean(r_con) * 100.0)
    l_duty = float(np.mean(l_con) * 100.0)

    # Detect heel-strike (0 -> 1 transitions) for each foot
    r_strikes = np.where((~r_con[:-1]) & r_con[1:])[0] + 1 if len(r_con) > 1 else np.array([], dtype=int)
    l_strikes = np.where((~l_con[:-1]) & l_con[1:])[0] + 1 if len(l_con) > 1 else np.array([], dtype=int)

    # Combine alternating strikes to estimate step duration and step length
    all_strikes = sorted([(int(idx), "R") for idx in r_strikes] + [(int(idx), "L") for idx in l_strikes])
    step_durations = []
    step_lengths = []
    for i in range(1, len(all_strikes)):
        idx_prev, side_prev = all_strikes[i - 1]
        idx_curr, side_curr = all_strikes[i]
        if side_curr != side_prev:
            dt_step = float(times[idx_curr] - times[idx_prev])
            if dt_step > 0.12:
                step_durations.append(dt_step)
                x_curr = r_fx[idx_curr] if side_curr == "R" else l_fx[idx_curr]
                x_prev = r_fx[idx_prev] if side_prev == "R" else l_fx[idx_prev]
                step_lengths.append(abs(float(x_curr - x_prev)))

    # Stride durations (same foot strike to strike)
    stride_durations = []
    for strikes in (r_strikes, l_strikes):
        for i in range(1, len(strikes)):
            dt_stride = float(times[strikes[i]] - times[strikes[i - 1]])
            if dt_stride > 0.25:
                stride_durations.append(dt_stride)

    step_dur = float(np.mean(step_durations)) if step_durations else float("nan")
    stride_dur = float(np.mean(stride_durations)) if stride_durations else float("nan")
    step_freq = float(1.0 / step_dur) if (step_durations and step_dur > 0) else 0.0
    step_len = float(np.mean(step_lengths)) if step_lengths else 0.0

    return {
        "n_steps_detected": int(len(step_durations)),
        "step_frequency_hz": step_freq,
        "step_duration_s": step_dur,
        "stride_duration_s": stride_dur,
        "step_length_m": step_len,
        "r_contact_duty_pct": r_duty,
        "l_contact_duty_pct": l_duty,
    }


def compute_trial_metrics(traj: Dict[str, np.ndarray], terminated: bool, max_steps: int) -> Dict[str, Any]:
    """Compute full suite of walking metrics for a single independent evaluation trial."""
    times = traj["sim_time"]
    v_cmd = traj["command_velocity"]
    vx = traj["actual_vx"]
    err = vx - v_cmd

    vel_mae = float(np.mean(np.abs(err)))
    vel_rmse = float(np.sqrt(np.mean(err ** 2)))
    mean_v_cmd = float(np.mean(v_cmd))
    mean_vx = float(np.mean(vx))
    vel_tracking_pct = float(max(0.0, 100.0 * (1.0 - vel_mae / max(mean_v_cmd, 0.1))))

    step_resp = _compute_step_response_metrics(times, vx, v_cmd)
    gait = _compute_gait_metrics(traj)

    n_steps = int(len(times))
    duration_s = float(times[-1]) if n_steps > 0 else 0.0
    fell = bool(terminated)
    distance_x = float(traj["pelvis_x"][-1] - traj["pelvis_x"][0]) if n_steps > 0 else 0.0
    # Walking success: survived full trial without falling AND moved forward meaningfully when v_cmd > 0.05
    survived = (not fell) and (n_steps >= int(0.95 * max_steps))
    progressed = True if mean_v_cmd <= 0.05 else (distance_x >= 0.35 * mean_v_cmd * duration_s)
    walking_success = bool(survived and progressed)

    pelvis_z = traj["pelvis_z"]
    pelvis_y = traj["pelvis_y"]
    roll_deg = np.degrees(traj["pelvis_roll"])
    pitch_deg = np.degrees(traj["pelvis_tilt"])

    hip_deg = np.degrees(0.5 * (traj["hip_r"] + traj["hip_l"]))
    knee_deg = np.degrees(0.5 * (traj["knee_r"] + traj["knee_l"]))
    ankle_deg = np.degrees(0.5 * (traj["ankle_r"] + traj["ankle_l"]))

    return {
        "command_velocity": mean_v_cmd,
        "mean_actual_vx": mean_vx,
        "distance_x_m": distance_x,
        "vel_mae": vel_mae,
        "vel_rmse": vel_rmse,
        "vel_tracking_pct": vel_tracking_pct,
        **step_resp,
        "walking_success": float(walking_success),
        "survived": float(survived),
        "fell": float(fell),
        "episode_steps": n_steps,
        "episode_duration_s": duration_s,
        "total_reward": float(np.sum(traj["reward"])),
        "pelvis_height_mean": float(np.mean(pelvis_z)),
        "pelvis_height_std": float(np.std(pelvis_z)),
        "lateral_drift_max_m": float(np.max(np.abs(pelvis_y))),
        "lateral_drift_rms_m": float(np.sqrt(np.mean(pelvis_y ** 2))),
        "trunk_roll_std_deg": float(np.std(roll_deg)),
        "trunk_pitch_mean_deg": float(np.mean(pitch_deg)),
        "trunk_pitch_std_deg": float(np.std(pitch_deg)),
        **gait,
        "hip_rom_deg": float(np.max(hip_deg) - np.min(hip_deg)),
        "knee_rom_deg": float(np.max(knee_deg) - np.min(knee_deg)),
        "ankle_rom_deg": float(np.max(ankle_deg) - np.min(ankle_deg)),
        "mean_muscle_act": float(np.mean(traj["mean_muscle_act"])),
        "max_muscle_act": float(np.max(traj["max_muscle_act"])),
        "leg_muscle_act": float(np.mean(traj["leg_muscle_act"])),
        "cumulative_control_effort": float(np.sum(traj["control_effort"])),
    }


def aggregate_trial_metrics(trials: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Aggregate independent trial metrics into mean, std, and 95% CI."""
    from evaluation.statistical_analysis import summarize_with_ci

    if not trials:
        return {}
    numeric_keys = [k for k, v in trials[0].items() if isinstance(v, (int, float))]
    summary: Dict[str, Dict[str, float]] = {}
    for k in numeric_keys:
        vals = [float(t[k]) for t in trials if np.isfinite(t[k])]
        summary[k] = summarize_with_ci(vals)
    return summary
