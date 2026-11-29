# Training summary

One stability-focused CPU run was started with a 32,768-step cap and stopped at 29,696 steps after episode duration remained near 60 steps with repeated excessive-pitch termination. Logged training time: 104.7s. No second run was started.

Changes: adaptive existing curriculum from upright balance to slow walking, initial commands limited to 0.20–0.30m/s, posture reward weight 1.5→2.5, initial log standard deviation -0.5→-0.8, learning rate 0.0001, entropy coefficient 0.001, five PPO epochs and target KL 0.002. The original MS-Human-700 walking model, muscle action space, termination limits, and other reward weights were retained.

Selected step_8192.pt by fall rate, then duration, then velocity MAE; it still fell in 10 of 10 evaluation episodes (mean survival 0.614s, mean velocity MAE 0.694m/s).

The policy did **not** achieve stable walking. Training episodes: 496; early terminations: {'excessive_pitch': 496}. The best available checkpoint is `checkpoints/best_stable_walking_model.pt`; its observed performance remains a failure.
