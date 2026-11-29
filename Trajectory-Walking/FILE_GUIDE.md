# File Guide

## Project code

- `train_exo_multiagent.py` — main experiment entry point. Creates the human-muscle and exoskeleton agents, alternates training phases, evaluates each complete pair, writes round metrics/videos, and saves the best pair.
- `exo_multiagent.py` — action-splitting wrapper. Trains either the 87-control human agent or the 1-control exoskeleton agent while composing its action with the fixed partner’s action.
- `play_exo_multiagent.py` — loads a saved pair plus each observation normalizer and runs a deterministic simulation; can record an MP4 or open the GUI.
- `exo_hip_ankle.py` — shared gait environment setup, powered-knee action scaling, reward terms, knee/contact metrics and fall checks. Despite its filename, this module also constructs the powered-knee environment used by the multi-agent project.
- `train_exo_hip_ankle.py` — contains the `build_synergy_groups()` function imported by the multi-agent trainer; it also contains a separate hip/ankle training entry point.
- `train_walking.py` — earlier human-walking implementation and shared `SYNERGY_GROUPS`/video callback definitions imported by `train_exo_hip_ankle.py`.
- `muscle_norm_wrapper.py` — muscle-action normalization wrapper used by the related human-walking/hip-ankle code.

## Model

- `MS-Human-700-Exo-KneeAssist.xml` — active MuJoCo model for this project. It combines the human model, visual knee brace, and one right-knee motor with a ±60 N·m simulation limit.
- `Asset/` — MuJoCo mesh/material declarations referenced by the model, plus the marble texture asset.
- `Body_Locomotion/` — XML body fragments used to assemble the locomotion model.
- `Body_Primary/` — shared/alternate human body XML fragments retained with the model assets.
- `Contact/` — collision/contact definitions; the powered-knee model includes lower-body contact definitions.
- `Equality/` — kinematic equality constraints used by the model. It contains shared constraints for several model variants; only the includes named in the active XML are used by this run.
- `Geometry/` — STL/OBJ mesh files for the model’s bones/body visuals; mirrored files support left/right anatomy.
- `Muscle/` — base muscle actuator declarations. The synergy builder reads the right/left leg actuator names here to form its action groups.
- `Tendon/` — tendon path definitions used by the muscle model.
- `Exo/` — exoskeleton-specific body and muscle XML fragments. The active model includes `Exo/Body_Locomotion/Body_Leg_Foot_r.xml`, `_l.xml`, `Exo/Muscle/Muscle_Leg_r_HipAnkle.xml`, and `Exo/Muscle/Muscle_Leg_l.xml`.

The supporting XML and mesh files preserve the paths expected by the active model and scripts. They are model dependencies rather than separate experiments.

## Videos (`videos/`)

- `multiagent_round_01.mp4` — paired human/exoskeleton policy evaluation after round 1 (1M total agent steps).
- `multiagent_round_02.mp4` — paired evaluation after round 2 (2M steps).
- `multiagent_round_03.mp4` — paired evaluation after round 3 (3M steps).
- `multiagent_round_04.mp4` — paired evaluation after round 4 (4M steps).
- `multiagent_round_05.mp4` — paired evaluation after round 5 (5M steps; final recorded round).
- `human_agent_checkpoint_200000_steps.mp4` — human-agent checkpoint clip; this is an intermediate human-only checkpoint visualization, not one of the five final paired-round evaluations.

## Results (`results/`)

- `paired_evaluations.csv` — measured evaluation rows for all five rounds: total agent steps, mean return/episode length, right-knee tracking MAE, mean absolute torque, right/left contact match, and pair-selection score.
- `best/human.zip` and `best/exo.zip` — weights for the best evaluated human and exoskeleton policies.
- `best/human_vecnormalize.pkl` and `best/exo_vecnormalize.pkl` — matching observation-normalization statistics. Keep each normalizer paired with its own policy.
- `tensorboard/human/` — TensorBoard event files for the human agent’s five training rounds.
- `tensorboard/exo/` — TensorBoard event files for the exoskeleton agent’s five training rounds.

The full intermediate checkpoint history is intentionally not included; it remains under the original `logs/exo_multiagent/` in the main project workspace.

## Written summaries

- `README_SUBMISSION.md` — package overview, evaluation table, caveats and commands.
- `PROJECT_SUMMARY.md` — report-ready method, formulation, training settings, recorded results and limitations.
