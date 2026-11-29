# Targeted stability configuration

- Seed 42; CPU; bounded 32,768 environment steps; periodic saves every 8,192 steps.
- Use the existing curriculum progressively from upright balance to slow walking and then the wider velocity range. Its stability thresholds must be met before each transition; each stage max is the full run budget so a failed stage does not force escalation during this run.
- Restrict initial walking commands to 0.20–0.30 m/s. The curriculum expands them only after survival and tracking criteria are reached.
- Increase posture reward weight from 1.5 to 2.5 because every prior episode terminated on excessive pitch and the logged posture term was comparatively weak. Other reward weights and termination thresholds stay unchanged.
- Lower initial policy log standard deviation from -0.5 to -0.8 because logged action standard deviation remained near 0.61. Use entropy coefficient 0.001, but treat it as a modest reduction in exploration, not a stability guarantee.
- Use learning rate 0.0001, five PPO epochs, and target KL 0.002 to limit large policy updates; earlier logs showed high approximate KL and clip fraction. Keep gamma, GAE, clipping range, network, and action smoothing unchanged.
- Evaluate three checkpoints (best training, midpoint, final) at 0.2, 0.3, 0.5, 0.7, and 0.8 m/s, two trials each, 500 steps maximum. Select by fall rate, then episode duration, then velocity MAE.
