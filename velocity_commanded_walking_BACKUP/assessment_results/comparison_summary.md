# Hyperparameter comparison

All values below are calculated from the recorded per experiment CSV logs. Runs use seed 42 and a 16,384 step budget. Baseline and A are new CPU runs. Experiment B reuses the compatible `_diag_learn` run; its original files remain unchanged.

No run achieved stable walking in the recorded evidence. Mean episode metrics are descriptive; this small comparison is not a statistical significance test.

| Experiment | learning_rate | entropy_coefficient | training_steps | episodes | mean_episode_reward | mean_velocity_mae | mean_episode_length | early_termination_rate | mean_policy_entropy | mean_action_std | source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0003 | 0.0100 | 16384 | 271 | 153.6030 | 0.6847 | 59.9779 | 1.0000 | 533.0114 | 0.6086 | new local run |
| experiment_a | 0.0001 | 0.0100 | 16384 | 271 | 153.8102 | 0.6846 | 59.9742 | 1.0000 | 533.9407 | 0.6096 | new local run |
| experiment_b | 0.0003 | 0.0010 | 16384 | 271 | 153.6064 | 0.6847 | 59.9815 | 1.0000 | 531.3528 | 0.6068 | reused diagnostic |

## Reading the comparison

Lower velocity MAE means closer average velocity tracking. Episode length and early termination rate describe stability under this environment's termination rules. Entropy and action standard deviation describe policy randomness, not walking success. See each experiment folder for milestone videos, failure clips, raw logs, checkpoints, and time-series plots.

Comparison graph: `comparison.png`. Source table: `comparison.csv`.
