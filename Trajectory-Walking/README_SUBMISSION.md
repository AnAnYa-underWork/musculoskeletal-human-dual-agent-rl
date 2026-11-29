# Submission Package — Human Walking with a Powered Knee Exoskeleton

This is the corrected submission folder for the project you identified: human walking with an exoskeleton, trained with cooperative multi-agent reinforcement learning. The earlier human walking policy is included as context/dependency; the main trained result is the multi-agent human-muscle + exoskeleton-knee pair.

## Main contents

- `PROJECT_SUMMARY.md` — concise project description, method, measured results and limitations.
- `FILE_GUIDE.md` — purpose of each submitted source file, result artifact, video and model dependency folder.
- `train_exo_multiagent.py`, `exo_multiagent.py`, `play_exo_multiagent.py` — multi-agent training, action split and playback code.
- `exo_hip_ankle.py`, `train_exo_hip_ankle.py`, `train_walking.py`, `muscle_norm_wrapper.py` — environment, synergy and human-walking dependencies used by the main scripts.
- `MS-Human-700-Exo-KneeAssist.xml` and included model directories — powered-knee human/exoskeleton simulation model and its XML/mesh dependencies.
- `results/paired_evaluations.csv` — the five recorded paired-policy evaluations.
- `results/best/` — best saved human and exoskeleton policies with their observation normalizers.
- `videos/` — five paired-policy round videos plus one human-only checkpoint clip, clearly identified by filename.
- `results/tensorboard/` — training event files for both agents and all five rounds.

Only the best policy pair, round evaluation videos, event logs and summary CSV are included; the 54 per-agent checkpoint pairs and unrelated experiments are left in the main workspace.

## Recorded evaluation results

Each round evaluates the paired policies over three episodes. Values below are from `paired_evaluations.csv`.

| Round | Total agent steps | Mean return | Mean episode length | Right-knee MAE (rad) | Mean absolute torque (N·m) | Right/left contact match |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,000,000 | 1799.98 | 278 | 0.2194 | 37.75 | 0.908 / 0.897 |
| 2 | 2,000,000 | 2469.86 | 293 | 0.1096 | 25.38 | 0.986 / 0.944 |
| 3 | 3,000,000 | 2565.47 | 293 | 0.0906 | 17.62 | 0.990 / 0.957 |
| 4 | 4,000,000 | 2613.58 | 293 | 0.0650 | 14.34 | 0.997 / 0.957 |
| 5 | 5,000,000 | 2634.14 | 293 | 0.0698 | 16.77 | 0.995 / 0.954 |

These are logged simulation evaluations, not human-subject or hardware results. The motor range is ±60 N·m in simulation only; it is not a validated wearable-device setting.

## Run the saved pair

From this folder, install compatible Python dependencies and run:

```powershell
py -3.14 play_exo_multiagent.py --policy-dir .\results\best --output .\results\videos\submission_playback.mp4
```

Use `--gui` to open the MuJoCo viewer instead of recording a video. The five training-round videos are already available in the top-level `videos/` folder.

## Train

The source defaults to 5,000,000 total agent-environment steps, 5 alternating rounds, 4 parallel environments, seed 0, automatic device selection, and 3 evaluation episodes per round. For a fresh run:

```powershell
py -3.14 train_exo_multiagent.py --total-steps 5000000 --rounds 5 --envs 4 --device auto --log-dir .\logs\new_exo_multiagent_run
```

The human agent controls 87 muscle actuators; the exoskeleton agent controls one right-knee motor. Both policies receive the full observation and shared gait reward. Each agent’s own policy is updated while its partner acts using a fixed deterministic policy; the complete pair is evaluated after each alternating round.

Dependencies are external and must be installed: Python, MuJoCo, Gymnasium, msgym, Stable-Baselines3, DynSyn, PyTorch, NumPy, and imageio. The exact DynSyn revision and historical dependency lock were not retained.
