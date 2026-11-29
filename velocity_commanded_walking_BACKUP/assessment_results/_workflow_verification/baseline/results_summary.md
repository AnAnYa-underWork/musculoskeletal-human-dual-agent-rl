# Results summary — baseline

- Status: complete
- Seed: 42; training steps: 4096
- PPO: learning rate 0.0003; entropy coefficient 0.01
- Source: new local run

## Observed results

- Completed episodes: 66; PPO update rows: 4.
- Mean episode reward: first half 152.637, second half 154.451.
- Mean episode length: 60.197 steps; mean velocity MAE: 0.691 m/s.
- Early termination rate: 1.000 (66/66); reasons: `{"excessive_pitch": 66}`.
- Videos captured: initial, intermediate, best, final; training failure and failure alias videos present.
- The policy is not described as stable walking unless the recorded velocity tracking and episode outcomes support that conclusion.

## Exploration and exploitation

Policy entropy and mean action standard deviation are plotted from the recorded PPO update CSV. These describe policy randomness over training; their trend alone does not establish walking quality.

## Evidence

- Training logs: `logs/training_metrics.csv`, `logs/episode_metrics.csv`.
- Checkpoints: `checkpoints/`.
- Actual simulation videos: `videos/`.
- Plots are generated only from the CSV data in this experiment folder.
