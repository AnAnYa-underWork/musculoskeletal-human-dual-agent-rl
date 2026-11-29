# Cooperative Human Walking with a Powered Knee Exoskeleton

## Project context

The workspace reflects a progression from human walking with the MS-Human model to cooperative walking with a simulated exoskeleton. The submission focuses on the exoskeleton-assisted human walking project identified by the student. The base human walking policy appears in `train_walking.py`; the main project extends this into a two-agent controller.

## Objective and system

The task is simulated human gait tracking using the MS-Human-700 lower-body model and a powered right-knee exoskeleton. The knee remains a free joint driven by a simulated torque actuator. The model disables right-side biological muscles crossing the knee and retains 37 right-side hip/ankle muscles plus 50 left-side muscles. A separate motor actuator commands the right knee, for 88 total controls.

The 88-dimensional joint action is split between two policies:

- **Human-muscle agent:** 87 muscle controls, trained with DynSyn-SAC and a 40-group muscle synergy mapping.
- **Exoskeleton agent:** 1 right-knee motor command, trained with standard SAC.

Both agents observe the full state and receive the same gait reward. Training alternates between agents: one agent learns while the partner’s deterministic policy is fixed. After each round, the paired policies are evaluated together and the best-scoring pair is saved. The selected `MS-Human-700-Exo-KneeAssist.xml` sets the simulated motor command/force bound to ±60 N·m. This value is simulation-only.

## Learning setup

Defaults in `train_exo_multiagent.py`:

- 5,000,000 total agent-environment steps, divided into 5 rounds and 2 agent phases (500,000 steps for each agent in each round).
- 4 vectorized environments; seed 0; device `auto`.
- Both policies use learning rate 0.0003, replay buffer 100,000, batch size 256, discount factor 0.98, target update τ=0.005, train frequency 1 and one gradient step per train step.
- Human actor uses `SAC_DynSyn`, MLP `[256,256]`, `dynsyn_log_std=0.5`, and DynSyn parameters `k=5e-9`, `a=5e6`.
- Exoskeleton actor uses Stable-Baselines3 SAC. Its network architecture and entropy settings are left to library defaults.
- Observation normalization enabled; reward normalization disabled; observation clipping at 10.
- Three evaluation episodes after each round. Evaluation resets with deterministic seeds and runs up to 500 policy steps per episode (10 simulated seconds at 50 Hz) unless terminated/truncated.

## Reward and evaluation

The gait reward in `exo_hip_ankle.py` combines reference-pose tracking, joint velocity tracking, foot path, explicit per-foot contact matching, forward-speed matching, torso uprightness, and survival. It penalizes motor effort, unexpected swing contact, missing expected stance contact, and falls. The paired-selection score is:

```text
score = mean_episode_return
      + 2 × right_contact_match
      + 2 × left_contact_match
```

The evaluation CSV records mean return, mean episode length, right-knee tracking MAE in radians, mean absolute knee torque, both foot contact-match rates, and the selection score. Round metrics are means over three episodes; they are simulated results, not physical-human measurements.

| Round | Total agent steps | Mean return | Mean length | Right-knee MAE (rad) | Mean absolute torque (N·m) | Contact match R / L | Score |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,000,000 | 1799.976 | 278 | 0.21940 | 37.752 | 0.90767 / 0.89688 | 1803.585 |
| 2 | 2,000,000 | 2469.858 | 293 | 0.10957 | 25.377 | 0.98635 / 0.94425 | 2473.719 |
| 3 | 3,000,000 | 2565.473 | 293 | 0.09063 | 17.621 | 0.98976 / 0.95677 | 2569.366 |
| 4 | 4,000,000 | 2613.578 | 293 | 0.06503 | 14.344 | 0.99659 / 0.95677 | 2617.485 |
| 5 | 5,000,000 | 2634.139 | 293 | 0.06979 | 16.773 | 0.99545 / 0.95449 | 2638.039 |

Across these recorded evaluations, mean return increased and right-knee tracking error fell from round 1 to round 5. Mean absolute torque was lower in round 5 than round 1, with a small increase from round 4. Foot-contact match remained high in later rounds. This is evidence of improvement on the logged simulation metrics; it is not evidence of safety, clinical benefit, or transfer to hardware.

## Evidence included

- Paired evaluation rows: `results/paired_evaluations.csv`.
- Evaluation video for each round: `videos/multiagent_round_01.mp4` through `videos/multiagent_round_05.mp4`.
- Raw TensorBoard events for human and exoskeleton agents: `results/tensorboard/`.
- Best paired policy weights and matching observation normalizers: `results/best/`.
- Source and model files are listed in `README_SUBMISSION.md`.

## Limitations

- Simulation-only model; the ±60 N·m motor range is not a servo specification or safe human-use limit.
- Only the right knee is powered; this task does not establish general whole-body exoskeleton assistance.
- Evaluation uses three episodes per round and no external human or hardware trials.
- No baseline comparison, multi-seed statistical analysis, or independent biomechanical validation is bundled.
- Historical launch command, exact dependency lock, source hash, and DynSyn package revision were not retained.
