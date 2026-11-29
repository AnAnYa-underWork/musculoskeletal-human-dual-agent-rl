# CHAPTER 8 — CONCLUSION AND FUTURE WORK

## 8.1 Summary of the Project

A command-conditioned PPO controller and evidence pipeline were applied to the original MS-Human-700 walking model in MuJoCo. Three controlled hyperparameter trials and one later stability-focused attempt were preserved and evaluated. The implementation included muscle-state observations, continuous actuator actions, shaped reward terms, termination checks, PPO updates, checkpoints and MuJoCo video capture.

## 8.2 Achievement of Project Objectives

The project achieved MDP formulation, implementation, experiment comparison, checkpoint evaluation and evidence capture. It did not achieve the primary outcome of stable velocity-commanded walking. The final model must therefore be described as the best available checkpoint from an unsuccessful stability attempt—not as a final stable walking policy.

## 8.3 Key Experimental Findings

All 271 episodes in each original experiment ended in excessive pitch. The final attempt stopped at 29,696 of 32,768 planned steps with 496 excessive-pitch episodes and no curriculum progression. Common deterministic evaluation produced 100 falls in 100 trials; mean forward velocities were negative for positive commands; average episode durations were about 0.62 s; and walking success was zero.

## 8.4 Contributions of the Proposed Approach

The work provides a source-verified PPO control pipeline for the 578-channel model, decomposed reward and termination logging, three single-factor hyperparameter comparisons, checkpoint selection and an incremental evidence bundle with videos and analysis. These are implementation and evaluation contributions; no algorithmic novelty or successful gait contribution is claimed.

## 8.5 Limitations

The evidence does not validate stable walking or command tracking. It is constrained to one seed per training setup, a short final attempt, early episode termination, limited deterministic evaluation and simulation-only evidence. The project has no verified human-subject gait comparison or sim-to-real result.

## 8.6 Future Enhancements

Future work should first validate reset state, coordinate conventions, command signs, actual-velocity computation, muscle/action mapping and the termination boundary in short deterministic rollouts. Then inspect reward-component scales and failure videos, and establish a curriculum that passes balance before increasing speed. A subsequent approved run should log stage transitions and evaluate longer survival at low commands before expanding the velocity range. Only after stable gait is verified should multi-seed robustness and biomechanical comparisons be attempted.