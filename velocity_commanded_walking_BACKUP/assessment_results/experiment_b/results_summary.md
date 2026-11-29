# Results summary — experiment_b

- Status: reused diagnostic
- Seed: 42; training steps: 16384
- PPO: learning rate 0.0003; entropy coefficient 0.001
- Source: reused compatible prior diagnostic run (source retained unchanged)

## Observed results

- Completed episodes: 271; PPO update rows: 16.
- Mean episode reward: first half 153.982, second half 153.233.
- Mean episode length: 59.982 steps; mean velocity MAE: 0.685 m/s.
- Early termination rate: 1.000 (271/271); reasons: `{"excessive_pitch": 271}`.
- Videos captured: initial, intermediate, best, final; failure video: present.
- The policy is not described as stable walking unless the recorded velocity tracking and episode outcomes support that conclusion.

## Exploration and exploitation

Policy entropy and mean action standard deviation are plotted from the recorded PPO update CSV. These describe policy randomness over training; their trend alone does not establish walking quality.

## Evidence

- Training logs: `logs/training_metrics.csv`, `logs/episode_metrics.csv`.
- Checkpoints: `checkpoints/`.
- Actual simulation videos: `videos/`.
- Plots are generated only from the CSV data in this experiment folder.

## Reused-run startup policy

The diagnostic run did not save its startup weights. Its initial-policy clip uses a policy reinitialized from the diagnostic's recorded seed and config; the original midpoint, best, and final checkpoints are preserved copies.
