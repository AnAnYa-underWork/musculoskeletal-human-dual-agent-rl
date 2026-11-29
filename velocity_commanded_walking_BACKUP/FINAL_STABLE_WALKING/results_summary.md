# Results summary — final_stability_attempt

- Status: stopped_early_no_stability_gain
- Seed: 42; training steps: 29696
- PPO: learning rate 0.0001; entropy coefficient 0.001
- Source: new local run

## Observed results

- Completed episodes: 496; PPO update rows: 29.
- Mean episode reward: first half 281.105, second half 281.529.
- Mean episode length: 60.022 steps; mean velocity MAE: 0.316 m/s.
- Early termination rate: 1.000 (496/496); reasons: `{"excessive_pitch": 496}`.
- Videos captured: initial, intermediate, best, final; failure video: present.
- The policy is not described as stable walking unless the recorded velocity tracking and episode outcomes support that conclusion.

## Exploration and exploitation

Policy entropy and mean action standard deviation are plotted from the recorded PPO update CSV. These describe policy randomness over training; their trend alone does not establish walking quality.

## Evidence

- Training logs: `logs/training_metrics.csv`, `logs/episode_metrics.csv`.
- Checkpoints: `checkpoints/`.
- Actual simulation videos: `videos/`.
- Plots are generated only from the CSV data in this experiment folder.
