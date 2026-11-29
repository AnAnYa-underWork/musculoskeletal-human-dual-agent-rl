## Repository Structure & Core Files

### 1. Core RL Environment & Training Scripts
* **`ms_human_squat_env.py`**: Custom Gymnasium environment wrapping the MuJoCo MS-Human-700 musculoskeletal model. Implements the 7-term multi-objective reward formulation (r_joints, r_height, r_upright, r_pos, r_effort, r_alive, r_penalty), kinematic trajectory guidance, and ground contact collision detection.
* **`train_squat.py`**: High-throughput vectorized training pipeline using Stable-Baselines3 PPO across 8 parallel CPU worker environments (SubprocVecEnv), achieving 1089.6 simulation steps/second (FPS).
* **`finetune_upright.py`**: Postural balance fine-tuning script with unlocked pelvic tilt (MS-Human-700-TrainUnlockedTilt.xml), training active abdominal core co-contraction via targeted upright posture rewards and strict fall boundary penalties.
* **`run_coadaptation_experiment.py`**: Multi-Agent Reinforcement Learning (MARL) pipeline for Human-Exoskeleton Co-Adaptation. Simulates unilateral right knee paresis (12 biological muscles excised) assisted by an active knee exoskeleton motor (±60 Nm), evaluating bilateral symmetry, metabolic effort reduction, and Assist-as-Needed (AAN) torque.
* **`evaluate_squat.py`**: Quantitative evaluation harness computing episodic returns, peak knee flexion (79.96°), tracking RMSE (1.42°), and 100% success rate over 100 evaluation rollouts.

### 2. Analysis & Graph Generation Scripts
* **`generate_phase2_graphs.py`**: Generates Phase 2 evaluation figures including Cumulative Regret analysis (R_T), entropy ablation curves, action variance decay (1.15 -> 0.15), and Phase 1 vs. Phase 2 sample complexity overlays.
* **`generate_all_raw_graphs.py`**: Generates raw training diagnostics, including unfiltered episodic return traces, policy gradient and value loss spikes, step-level CoM height trajectories, and quartile boxplots.
* **`plot_part1_graphs.py`**: Generates Phase 1 baseline learning curves, value function convergence/explained variance (99.7%), multi-joint trajectory tracking, and performance radar charts.
* **`generate_graph5_tilt.py`**: Generates the 3-stage pelvic tilt balance ablation chart contrasting zero-shot backward collapse (82.1°), retrained active posture (18.8°), and kinematically locked baselines.
* **`render_phase2_video.py`**: Headless simulation rendering script recording deterministic policy evaluation rollouts into animated GIF and MP4 files.

### 3. MuJoCo Physics XML Models
* **`MS-Human-700-WeldedFeet.xml`**: Phase 1 baseline musculoskeletal model (100 lower-limb Hill-type muscles, bilateral calcaneus heel welds, locked non-sagittal degrees of freedom).
* **`MS-Human-700-Phase2.xml`**: Phase 2 scaled musculoskeletal model (578 continuous muscle actuators: 100 lower limbs + 478 thoracic, lumbar spine, and abdominal wall muscles).
* **`MS-Human-700-TrainUnlockedTilt.xml`**: Active balance ablation model with the pelvic tilt equality constraint omitted to evaluate sagittal pitch stabilization.
* **`MS-Human-700-Exo-Squat.xml`**: Phase 3 clinical co-adaptation model with unilateral right knee quadriceps/hamstrings paresis (12 muscles excised) and an active robotic knee torque actuator (exo_knee_motor_r_sim, ±60 Nm).
* **Supporting Folders (`Asset/`, `Body_Locomotion/`, `Contact/`, `Equality/`, `Exo/`, `Muscle/`, `Tendon/`)**: Contain anatomical bone meshes, contact properties, muscle parameters, and 3D tendon wrapping geometries required by MuJoCo.

### 4. Pre-Trained Neural Network Checkpoints
* **`ms_human_squat_ppo.zip`**: Converged Phase 1 / Phase 2 PPO policy network weights (200,000 timesteps; mean return: 2241.50 ± 0.62).
* **`ms_human_squat_perfect_upright_ppo.zip`**: Checkpoint fine-tuned under unlocked pelvic tilt with active abdominal co-contraction, eliminating backward lean.
* **`ms_human_squat_unlocked_tilt_ppo.zip`**: Intermediate checkpoint trained on the unlocked tilt model before precision upright penalty tuning.
