# Assessment results

`baseline/`, `experiment_a/`, and `experiment_b/` each contain an exact run config, seed, CSV logs, PPO checkpoints, plots generated from that run's logs, MuJoCo videos, and a short interpretation. Experiment B imports the compatible prior diagnostic run into its own folder; the original `logs/_diag_learn/` and `checkpoints/_diag_learn/` remain unchanged.

`comparison.csv`, `comparison.png`, and `comparison_summary.md` are computed from those three folders. `_workflow_verification/` contains a separate 4,096-step evidence workflow pilot and is not included in the comparative results.
