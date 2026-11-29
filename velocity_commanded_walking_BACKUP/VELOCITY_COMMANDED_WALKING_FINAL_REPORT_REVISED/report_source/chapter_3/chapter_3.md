# CHAPTER 3 — PROBLEM FORMULATION AND RL MODELLING

## 3.1 Description of the Problem Environment

The simulator advances the 3D musculoskeletal system using the walking XML and MuJoCo state. The environment uses a frame skip of five, command mode randomized within the configured range, up to 500 policy decisions per episode, and action smoothing of 0.25. Each decision returns a new observation, scalar reward, termination/truncation indicators and diagnostic values.

## 3.2 Identification of Agent and Environment

The agent is a PPO actor–critic MLP; the environment comprises MuJoCo dynamics, MS-Human-700 body and Hill-type muscle actuators, ground contacts, command generator, reward and termination checker. The model has 36 kinematic degrees of freedom and 578 continuous actuator controls. Checkpoint metadata verifies observation dimension 679 and action dimension 578.

## 3.3 Markov Decision Process Formulation

The task is represented by MDP M=(S,A,P,r,γ). At time t, the policy receives observation s_t, samples action a_t, and MuJoCo returns s_(t+1), reward r_t and done status. P captures the simulator’s forward dynamics, contacts, muscle activation and environmental command process. The objective is to maximize E[Σ_(t=0)^(T−1) γ^t r_t]. The command velocity is part of the observation, so the policy is conditioned on the requested task.

## 3.4 State Space Representation

The observation builder concatenates joint positions except forward pelvis translation, generalized joint velocities, pelvis relative position and velocity, pelvis angular velocity, trunk orientation and angular velocity, pelvis height, normalized heel/toe contact forces and flags, foot heights, muscle activation states, and the commanded velocity. The configured policy input has 679 values, normalized with running mean/variance and clipped to ±10. The command feature also includes the current command-minus-forward-velocity value; this feature is observed internally, while error-curve plots are excluded from this report.

Dimension audit: the implemented observation has 679 entries: joint position (35), generalized velocity (36), pelvis relative position (2), pelvis linear velocity (3), pelvis angular velocity (3), trunk orientation representation (8), trunk angular velocity (3), pelvis height (1), foot contact/force features (8), muscle activation state (578), and command features (2). Sum = 679. The 36 generalized velocity coordinates and 35 non-root joint positions are consistent with the XML/checkpoint dimensions. The configured command-relative tracking feature is part of observation construction; it is not plotted as an error metric. MDP components are tabulated below.

## 3.5 Action Space Definition

The policy emits a 578-dimensional continuous vector in [−1,1]. The environment clips actions, maps each component into the corresponding actuator control range, applies exponential-style smoothing using α=0.25, then steps MuJoCo five substeps. The actor is a diagonal Gaussian during stochastic training; evaluation uses its mean for deterministic execution.

## 3.6 Reward Function Design and Justification

The implemented total reward is R=w_v R_v+w_p R_p+w_g R_g+w_s R_s−w_e C_e−w_f C_f. Velocity reward is exp(−(v_x−v_cmd)^2/σ_v²), with an additional backward-motion penalty. Posture reward is exp(−6 tilt²−8 roll²−4 yaw²). Gait reward depends on single support, swing-foot clearance, alternating support and nonslip forward progress; stability includes upright and contact behavior. Effort cost combines squared actuator control, change in control and a small joint-velocity regularizer. A terminated episode incurs C_f=1. Baseline weights are (2.5, 1.5, 1.0, 1.0, 0.15, 10.0); final-run posture weight increases to 2.5. The reward’s positive alive and posture contributions can yield sizeable episode return even when every episode ends in a fall; return is therefore not a stand-alone stability measure.

Expanded implemented reward (configuration-dependent weights): R = w_v R_v + w_p R_p + w_g R_g + w_s R_s − w_e C_e − w_f C_f. R_v = exp(−(v_x−v_cmd)^2/σ_v^2); when v_cmd > 0.05 and v_x < 0, multiply this value by exp(3v_x), explicitly discouraging backward movement. R_p = exp(−6 tilt^2 − 8 roll^2 − 4 yaw^2), rewarding upright torso/pelvis alignment. Let r_height=exp(−20(z_pelvis−z_target)^2), r_lateral=exp(−3y_pelvis^2−4v_y^2), r_vz=exp(−2v_z^2−0.1Σω_i^2); then R_s=0.50r_height+0.30r_lateral+0.20r_vz+alive_bonus. Foot slip cost sums squared horizontal foot speeds during contact and r_no_slip=exp(−3 slip_cost). At standing commands (v_cmd≤0.05), R_g=0.6 mean(contact)+0.4r_no_slip. For walking, R_g=0.35 single_support +0.25 swing_clearance +0.20 alternation_bonus +0.20r_no_slip·forward_progress, where clearance scales swing-foot height above 0.025 m across 0.06 m and forward_progress=clip(v_x/max(v_cmd,0.1),0,1.2). C_e=0.65 mean(muscle_control²)+0.35 mean((current_control−previous_control)²)+min(0.001 mean(joint_velocity²),0.2). C_f=1 when terminated, otherwise 0. Baseline weights are w_v=2.5, w_p=1.5, w_g=1, w_s=1, w_e=0.15, w_f=10; final stability attempt changes w_p to 2.5. The configs set σ_v=0.25, target pelvis height=0.92 m, and alive bonus=0.6. Alive bonus and dense posture/contact rewards accrue before a fall, so a positive episode return can coexist with very short unstable behavior; the independent duration/fall criteria are essential.

## 3.7 State Transition Dynamics

A policy action is mapped to muscle controls, then the engine integrates the body, joint, muscle and contact dynamics. The state transition is nonlinear and hybrid: foot contact events alter the active constraints and forces. PPO treats this as a sampled black-box transition; no differentiable model of the simulator is used by the policy update.

## 3.8 Initial and Terminal State Definition

Reset randomizes initial conditions with small configured noise around a nominal upright state and initializes the command. A healthy state is one that remains finite and satisfies configured pelvis height, pitch, roll, yaw, torso-upright and contact checks. The observed dominant terminal condition is pitch exceeding its bound or torso-up alignment falling below the configured threshold.

The environment terminates for invalid state (non-finite qpos/qvel), pelvis height below 0.55 m or above 1.35 m, excessive pitch/upright failure (absolute tilt over 0.65 rad or torso-up z below 0.4), excessive roll (over 0.55 rad), excessive yaw (over 1 rad), or non-foot contact. A 500-policy-step horizon truncates otherwise continuing episodes. Reset restores the model state and samples task command according to the active configuration/curriculum; it does not reset model identity. The final stability run remained in curriculum stage 1, whose command range was 0–0.05 m/s.

## 3.9 Episode Definition and Termination Conditions

An episode ends on a fall condition, non-foot floor contact when enabled, numerical instability, or the 500-decision time limit. The final training summary reports 496 episodes and 496 excessive-pitch terminations. Evaluation logs likewise record excessive pitch in every tested trial. Although the maximum horizon is 500 decisions, observed episodes lasted roughly 60 decisions.

The 578-dimensional policy action is clipped to [−1,1] and linearly mapped to each actuator’s control range: ctrl_low + 0.5(a+1)(ctrl_high−ctrl_low). The environment applies its configured action smoothing (α=0.25), then clips against the model ctrlrange. Each policy action advances five MuJoCo integration steps. This provides a direct command-to-muscle control path; actions are not joint torques or kinematic targets.

## 3.10 Assumptions and Constraints

The evaluation assumes the simulated model and camera configuration represent the intended system. There is no evidence of domain randomization, sensory noise robustness, human subject matching, or hardware transfer. Training uses seed 42 in the compared logs; the independent evaluation uses deterministic actions, five commands and five repetitions per checkpoint, so inference is limited and seed generality is not established.