# Results summary — experiment_a

- Status: complete
- Seed: 42; training steps: 16384
- PPO: learning rate 0.0001; entropy coefficient 0.01
- Source: new local run

## Observed results

- Completed episodes: 271; PPO update rows: 16.
- Mean episode reward: first half 154.182, second half 153.441.
- Mean episode length: 59.974 steps; mean velocity MAE: 0.685 m/s.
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
