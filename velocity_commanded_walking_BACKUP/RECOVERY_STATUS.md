# Recovery Status — Read-Only Project Audit

**Audit scope:** Phase 1 only. Source files, model files, existing logs, checkpoints, and output folders were inspected without starting training or launching MuJoCo. No dependencies were installed and no existing files were overwritten. This audit does not independently rerun the simulator.

## 1. Project structure

- `assets/musculoskeletal_model/`: walking and source MS-Human-700 XMLs, muscle/tendon/body/contact/equality XML includes, and 196 geometry files.
- `environment/`: Gymnasium walking environment, model builder, command generation, observation, reward, and termination logic.
- `agent/`: custom PPO actor-critic, rollout buffer, checkpoint utilities.
- `training/`: vectorized training loop, curriculum, logger, and checkpoint manager.
- `evaluation/`, `experiments/`, `visualization/`, `video/`, `report/`: evaluation/statistics, hyperparameter runners, plots, video recording, and report generation.
- `configs/`: baseline, learning-rate and entropy configs, reward variations, and many experiment configs.
- `logs/_diag_learn/` and `checkpoints/_diag_learn/`: one short existing training run and its checkpoints.
- `results/graphs/`: two model verification images. `results/videos/` is empty.
- `_reference_imports/MS-Human-700-main/`: bundled original Sit-to-Stand project, including its model source, geometry, code, reports, and old squat checkpoints.
- `.venv/`: existing Python 3.12.4 virtual environment. Its `pyvenv.cfg` points to a Python installation under the original Antigravity user profile, so portability in this current workspace has not been confirmed.

## 2. Original skeleton and assets

The required original MS-Human-700 skeleton is available locally. The bundled Sit-to-Stand project includes `MS-Human-700.xml`, `MS-Human-700-Phase2.xml`, and their included geometry, muscle, tendon, body, contact, and equality assets. The corresponding root copies of `MS-Human-700.xml`, `MS-Human-700-Phase2.xml`, and `MS-Human-700-Locomotion.xml` have the same SHA-256 hashes as the bundled reference copies.

Walking is configured to use `assets/musculoskeletal_model/MS-Human-700-Walking.xml`. The inspected model inventory records the Phase-2-style 36 DoF, 578-actuator model. `environment/model_builder.py` documents this walking XML as derived from Phase 2: it removes squat-only heel welds and pelvis/hip/subtalar locks while retaining the lower-body anatomical equality include. Thus the original musculoskeletal assets are present and the walking environment points at that model family; the walking variant is intentionally not byte-identical to the squat XML.

## 3. Existing RL implementation

The custom PPO implementation is substantially present:

- `agent/actor_critic.py`: separate actor and value MLPs, diagonal Gaussian continuous action distribution, learnable log standard deviation, and observation running statistics.
- `agent/rollout_buffer.py`: rollout storage and GAE/return calculation.
- `agent/ppo_agent.py`: stochastic/deterministic action selection, clipped PPO objective, value loss, entropy term, gradient clipping, target-KL stopping, learning-rate schedule, and update metrics.
- `agent/checkpoint.py` and `training/callbacks.py`: model/optimizer/normalizer checkpoint save and load plus best, periodic, latest, and final saves.
- `training/train.py`: environment stepping, rollout collection, policy updates, episode logging, evaluation hooks, and curriculum handling.

The action dimension is obtained from `model.nu`; the environment maps normalized continuous actions to muscle control ranges. Observation size is built from model data and configured muscle/action features. Reward and termination are split into dedicated modules.

## 4. Existing MuJoCo environment

`environment/walking_env.py` implements `MSHumanWalkingEnv` with configurable velocity commands, frame skipping, resets, observations, reward terms, and termination reasons. Defaults select `MS-Human-700-Walking.xml`. Existing `logs/model_inspection.json` records successful prior model inspection for related models, and the `_diag_learn` run logs 16,384 steps against the walking XML. This is evidence of prior model/environment use, but the environment was not independently loaded during this read-only audit.

## 5. Training and evaluation evidence

Existing actual run: `logs/_diag_learn/training_summary.json`, with 16,384/16,384 target steps, 271 completed episodes, 52.47 seconds, and mean throughput 312.3 logged steps/s. The run config uses seed 42, CPU, the walking XML, learning rate `0.0003`, entropy coefficient `0.001`, and four synchronous (`dummy`) environments.

The run completed policy updates and saved best/final/latest plus periodic checkpoints under `checkpoints/_diag_learn/`. Logs contain 16 PPO update rows and 271 episode rows, including reward terms, commanded/actual velocity, episode length, termination reason, policy entropy, action standard deviation, learning rate, and PPO diagnostics.

This run is not evidence of successful walking: all 271 logged episodes ended with `excessive_pitch`; final mean episode length was about 60 steps, and final mean velocity MAE was about 0.671 m/s. The policy did update, but performance remained unstable and did not track velocity well. Its 16,384 steps are shorter than the 200,000-step baseline config.

Evaluation, experiment, plotting, and video scripts exist, but no walking evaluation outputs or experiment result folders are present. The experiment configuration collection is broad; the requested three-way controlled comparison is not yet represented by a completed result set. Baseline config currently uses entropy coefficient `0.001`, while the requested assessment baseline specifies `0.01`; those settings must be reconciled before comparative results are generated.

## 6. Dependencies and local runtime

`requirements.txt` pins MuJoCo 4.0.1, Gymnasium 1.4.0, PyTorch 2.15.0, NumPy, pandas, matplotlib, imageio/imageio-ffmpeg, PyYAML, TensorBoard, and related packages. An existing `.venv` is present. The project README and `PROJECT_ANALYSIS.md` report prior Windows setup and offscreen rendering checks, including a renderer quality clamp; those claims are historical documentation and were not rerun for this audit. No package installation was performed.

## 7. What is already working vs. incomplete

**Present with prior run evidence:** original model assets; walking-specific XML; continuous muscle action space; observation/reward/termination modules; PPO rollout/update code; checkpoint save/load; CSV/TensorBoard logging; training CLI; evaluation/experiment/video scripts; an actual short training run and checkpoints.

**Still needed for the requested assessment:** establish current `.venv` usability; perform a small post-approval smoke verification of environment stepping and checkpoint loading; correct or explicitly document the baseline entropy coefficient; run short controlled baseline and comparison experiments; produce evaluation summaries and graphs from actual logs; record the two requested videos from the same original skeleton and actual policy; write a concise results summary. Current logs indicate the policy is falling early, so any final demo must report observed behavior honestly.

**Not present now:** completed hyperparameter comparison outputs, walking evaluation metrics/graphs, failure/final walking MP4s, and a final experimental results summary.

## 8. Minimum post-approval implementation and experiment plan

1. Reuse the existing PPO/environment; do not rebuild it. Confirm the current virtual environment, do a minimal step/update/checkpoint smoke pass, and fix only any demonstrated blocking defect.
2. Preserve the existing diagnostic logs/checkpoints. Create a separate organized assessment-results directory.
3. Run a short baseline and, if compute permits, the two requested one-factor variations (learning rate `0.0001`, entropy `0.01`; and learning rate `0.0003`, entropy `0.001`), keeping other settings and step budgets fixed. If the agreed baseline is `0.0003` / `0.01`, use that exact config and clearly label the existing `0.001` run as prior diagnostic evidence, not as that baseline.
4. Evaluate saved policies at fixed commanded velocities, then plot actual logged reward, velocity error, episode length/fall reasons, entropy, and action standard deviation. Reuse only data whose config and provenance match the comparison.
5. Record a genuine policy-driven failure clip and a best-checkpoint clip using `MS-Human-700-Walking.xml`, with matching camera/render settings. State explicitly if the result is still unstable.

No large search or full convergence run is necessary for the limited assessment target.

## 9. Rough local compute estimate

The existing diagnostic logged about 312 steps/s on this machine/configuration, or roughly 53 seconds for 16,384 training steps. At that observed rate, three 16,384-step runs would take about 2.6 minutes of training wall time. Evaluation, plotting, checkpoint I/O, and offscreen video rendering add overhead; a practical short assessment pass is likely several minutes. A 200,000-step single run would be about 11 minutes at the same measured rate. These are extrapolations from one short run, not guarantees; the 578-muscle model and rendering/evaluation load can change throughput.

---

**Audit conclusion:** the original skeleton and a mostly complete custom PPO walking pipeline are present, with real but poor-performing diagnostic training evidence. The assessment evidence still needs controlled runs, evaluation/plots, and genuine MuJoCo videos. No Phase 2 implementation or training was started.
