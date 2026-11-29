# Velocity-Commanded Musculoskeletal Walking Using RL & MuJoCo

Command-conditioned bipedal walking controller on the **MS-Human-700 Phase 2** musculoskeletal model (`36` DoFs, `578` Hill-type muscle actuators) trained with Proximal Policy Optimization (PPO) and 4-stage curriculum learning in MuJoCo.

---

## 1. Environment & Dependency Setup (Phase 0)

Verified working setup on Windows 11 with Python `3.12.4`:

```powershell
# 1. Create and activate dedicated virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned working dependencies
pip install -r requirements.txt

# 3. Verify MuJoCo, XML loading, and offscreen MP4 rendering
.\.venv\Scripts\python.exe tests/verify_phase0_and_models.py
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

> **Note on Offscreen Rendering**: The reference `MS-Human-700-Phase2.xml` specifies `shadowsize="8192"` and `offsamples="24"`. On Windows offscreen OpenGL contexts, `environment/model_builder.py:prepare_model_for_render` clamps `shadowsize <= 2048` and `offsamples <= 4` before instantiating `mujoco.Renderer` to prevent `Shadow framebuffer is not complete, error 0x8cd6`.

---

## 2. Project Structure

- `assets/musculoskeletal_model/`: MS-Human-700 XMLs, meshes, tendons, and muscles (`MS-Human-700-Walking.xml` derived from `MS-Human-700-Phase2.xml`).
- `configs/`: `baseline.yaml`, `learning_rate.yaml`, `entropy.yaml`, `reward_variations.yaml`, and `experiment_configs/`.
- `environment/`: `walking_env.py`, `observation.py`, `reward.py`, `termination.py`, `command_generator.py`, `model_builder.py`.
- `agent/`: `actor_critic.py`, `ppo_agent.py`, `rollout_buffer.py`, `checkpoint.py`.
- `training/`: `train.py`, `curriculum.py`, `callbacks.py`, `logger.py`.
- `experiments/`: `experiment_registry.py`, `run_experiments.py`, `compare_experiments.py`.
- `evaluation/`: `evaluate.py`, `metrics.py`, `statistical_analysis.py`.
- `visualization/`: `plot_training.py`, `plot_velocity.py`, `plot_gait.py`, `plot_stability.py`, `plot_hyperparameters.py`.
- `video/`: `render_trial.py`, `record_video.py`, `compare_videos.py`.
- `report/`: `generate_report.py`.
- `PROJECT_ANALYSIS.md`: Audited comparison against the Sit-to-Stand squat project.

---

## 3. Reproducible Execution Commands

### Train Policy (Smoke / Quick / Full)
```powershell
.\.venv\Scripts\python.exe train.py --mode smoke
.\.venv\Scripts\python.exe train.py --mode quick --timesteps 120000
.\.venv\Scripts\python.exe train.py --mode full --timesteps 250000
# Resume from checkpoint:
.\.venv\Scripts\python.exe train.py --mode full --resume checkpoints/baseline/latest_model.pt
```

### Evaluate Checkpoint Across Velocities (`0.20` – `0.80 m/s`)
```powershell
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints/baseline/best_model.pt --out-dir results/metrics/baseline --trials 5
```

### Run Hyperparameter Experiments (`quick` or `full`)
```powershell
.\.venv\Scripts\python.exe -m experiments.run_experiments --mode quick
.\.venv\Scripts\python.exe -m experiments.run_experiments --mode full --all-experiments
```

### Run Complete End-to-End Pipeline (Train + Evaluate + Plots + Videos + Experiments + PDF Report)
```powershell
.\.venv\Scripts\python.exe run_all_experiments.py --mode quick --baseline-steps 120000
```

### Launch TensorBoard
```powershell
.\.venv\Scripts\tensorboard.exe --logdir logs
```
