# CHAPTER 5 — SYSTEM DESIGN AND IMPLEMENTATION

## 5.1 Overall System Architecture

The code path is: YAML configuration → model builder and MuJoCo MjModel/MjData → walking environment → observation/reward/termination modules → PPO agent and rollout buffer → training logger/checkpoint saver → deterministic evaluator and video recorder. The supplied source appendix package contains the relevant code, XML, and configs.

The six diagrams in this chapter trace the actual code path from command through the 679-value observation and actor–critic to 578 muscle controls and the MuJoCo transition. They also distinguish training-time stochastic sampling from deterministic evaluation.

## 5.2 Software and Hardware Requirements

The project uses Python, MuJoCo, Gymnasium, NumPy, PyTorch, YAML configuration and Matplotlib-based visualizations. The final attempt was run locally on CPU. Exact CPU model, RAM and OS build are not recorded in the supplied run summary and are therefore left unspecified.

## 5.3 Development Environment and Libraries

Source code imports MuJoCo and Gymnasium for simulation/API, NumPy for numerical arrays, PyTorch for the actor–critic and optimization, and YAML/CSV/JSON for configuration and logs. Dependency versions are not captured in the final run evidence; the report does not invent version numbers.

## 5.4 Environment Design and Configuration

The environment loads the walking XML by name from the musculoskeletal assets. It has a random target velocity range per configuration, a 500-step horizon and five MuJoCo substeps per action. At each step it builds normalized state features, computes reward terms, applies action smoothing, advances physics and checks termination. Camera name `record_camera` and 640×480 dimensions appear in the recording configuration.

## 5.5 State and Action Encoding

The 679-value state includes joint kinematics, trunk and pelvis state, contact mechanics, muscle activation and command features. The 578 continuous action values correspond to model actuator channels. Actions are normalized at the policy interface, then linearly mapped to each actuator’s model-specific ctrlrange. The code keeps forward pelvis translation out of the position observation to preserve translation invariance.

## 5.6 Reward Function Implementation

The reward calculator is in `environment/reward.py` and emits component diagnostics. During walking, it scores support alternation and swing clearance and penalizes no-slip and effort proxies; the termination checker labels failures. Per-step rewards are logged into episode metrics, enabling post-run diagnosis. Episode returns must be read alongside terminations and duration.

## 5.7 Agent Implementation

`agent/actor_critic.py` defines the Gaussian actor–critic and observation normalizer. `agent/ppo_agent.py` implements the PPO update and learning-rate schedule; `agent/rollout_buffer.py` stores trajectories and computes returns/advantages; `agent/checkpoint.py` handles persistence. This implementation is confirmed from inspected source filenames and imports.

## 5.8 Training Pipeline

The early three runs each used seed 42 and 16,384 environment steps, with 16 PPO updates and 271 completed episodes recorded. The final attempt targeted 32,768 steps but stopped at 29,696 after repeated approximately 60-step excessive-pitch episodes; its summary gives 496 episodes. Four vectorized environments were configured. Training time reported was 104.7 seconds.

## 5.9 Model Saving and Loading

The evidence preserves initial, periodic, best-selected and final checkpoints in the original run directories, and a copy of the selected checkpoint in the report package for reproducibility. The selected checkpoint was chosen among available candidates by lowest fall rate, then longest duration, then lowest tracking error; because every candidate had 100% falls, the selection criterion only picked the longest short episode. It is not a stable-walking model.

## 5.10 Testing and Validation

The project contains environment and PPO smoke tests, and existing evidence records MuJoCo videos. This report relies on the supplied outputs and does not rerun the suite. A common inference-only protocol loaded four checkpoints in the same environment, used deterministic actions, five commands (0.2, 0.3, 0.5, 0.7, 0.8 m/s), five episodes per command and a 500-step cap. No model weights were changed during evaluation.