# Evidence mapping

| Report claims | Source evidence | Use in revised report |
|---|---|---|
| Model identity, 36 DoF, 578 controls, observation/action sizes | `source_code` package; walking XML and checkpoint metadata copied from the existing report evidence | Chapters 1, 3, 5; MDP table |
| PPO objective, diagonal Gaussian, learned log standard deviation, deterministic mean evaluation | Copied PPO agent and actor–critic source | Chapter 4, actor–critic diagram |
| Reward terms and weights | `source_code/environment/reward.py`; recorded Baseline/A/B and final YAML configurations | Chapter 3 reward equations; configuration comparison |
| Baseline/A/B/final training curves and end metrics | `figures/` and `tables/training_final_metrics.csv`, generated from the archived run CSVs | Chapters 6–7; F1–F10, F16–F21 |
| Shared independent command evaluation | `supplementary_results/all_eval_trials.csv`, per-command summary and protocol JSON | Chapter 7 and command comparison table; F11–F15 |
| Final-run budget/config/candidate evaluation | `FINAL_STABLE_WALKING.zip` and matching extracted final-run logs/config/evaluation records | Chapters 6–7; no stable success claim |
| Genuine MuJoCo behavior | `supplementary_videos/*.mp4`, `*.json`, `verification.json`, `velocity_video_index.json` | Failure behavior is described honestly; supplementary videos are not success demonstrations |
| Research statements | IEEE references list with DOI, publisher, or arXiv links | Chapter 2; exact direct provenance remains unverified |

## Video inventory

The supplementary folder contains the initial, intermediate, selected/best, final, training-failure, and five command-conditioned MP4 recordings. Metadata reports 640×480 frames and early `excessive_pitch` termination for the command-conditioned examples. The recorded checkpoints use the original MS-Human-700 walking model. No clip is interpreted as stable walking.

## Important result boundary

The final run stopped at 29,696 of 32,768 target steps and remained in curriculum stage 1 (0–0.05 m/s command range). The independent assessment is a separate deterministic evaluation of four checkpoints at commands 0.2–0.8 m/s, five trials per command, with a 500-step cap. These results do not show that the final run trained successfully at those commands; they show the checkpoints' behavior under a common assessment protocol.
