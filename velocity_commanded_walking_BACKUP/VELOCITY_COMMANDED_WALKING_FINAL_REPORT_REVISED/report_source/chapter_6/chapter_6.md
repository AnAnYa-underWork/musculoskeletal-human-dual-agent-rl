# CHAPTER 6 — EXPERIMENTAL SETUP AND EVALUATION

## 6.1 Experimental Objectives

The experiments ask whether seed-controlled changes to learning rate and entropy coefficient alter PPO learning outcomes, then whether a combined stability-oriented configuration with a curriculum progresses to sustained walking. Metrics include reward, duration, forward velocity, displacement, fall rate, termination reason, entropy, action spread and PPO update diagnostics.

## 6.2 Environment Description

All compared policies use the original MS-Human-700-Walking.xml derivative in MuJoCo. This ensures a shared model family and common control problem. The final independent assessment also used one common baseline scoring/environment configuration for all checkpoints; different training configurations remain attached to their policy evidence.

## 6.3 Experimental Configuration

The first three trials share seed 42, 16,384 steps, 256-step rollouts, batch size 256, ten epochs, γ=.99, GAE λ=.95, clipping .2, value coefficient .5, initial log std −.5 and target KL .02. Experiment A lowers the learning rate to .0001; Experiment B lowers entropy coefficient to .001. The final stability attempt uses seed 42, target 32,768 steps, lr .0001, entropy .001, five epochs, KL .002, log std −.8, posture weight 2.5 and an enabled four-stage curriculum.

## 6.4 Training Parameters and Hyperparameters

The final config sets n_steps=256, batch_size=256, n_epochs=5, γ=.99, λ=.95, clip=.2, vf_coef=.5, max_grad_norm=.5, target_kl=.002 and linear learning-rate decay. Command training range in the final base config is 0.2–0.3 m/s; the active curriculum stage begins with 0–0.05 m/s balance. The curriculum success gate for that stage requires 180 steps and low tracking deviation, whereas observed episodes are about 60 steps; the agent did not advance.

## 6.5 Number of Training Episodes and Independent Runs

Each original hyperparameter configuration is a single run with 271 completed episodes. These are episodes within one seed, not independent random-seed replications. The final attempt has 496 episodes in its summary, all ending from excessive pitch. The common independent assessment has 25 deterministic episodes per model (five commands times five trials), totaling 100 episodes.

## 6.6 Evaluation Metrics

Reported metrics are average actual forward velocity by command, forward displacement, episode duration, fall fraction, walking-success count and termination category. PPO diagnostics include reward, episode length, actor/critic losses, approximate KL, clip fraction, explained variance, entropy, action standard deviation and learning rate. Numerical velocity-error fields remain in the raw CSV for data integrity but are not plotted in this report.

## 6.7 Baseline Methods for Comparison

The baseline is the project’s own PPO configuration (lr .0003, entropy .01). A and B each vary one targeted parameter. The “final attempt” is the saved stability-focused policy. It is not a stable comparator. External methods from the literature are discussed qualitatively only because they use different models and evaluation setups.

Checkpoint provenance from the final-run summary: training completed 29,696/32,768 environment steps, but `latest_checkpoint_global_steps` and `final_model.pt` metadata both report 24,576; the saved latest weights therefore lag the logged completion by 5,120 steps. The selection rule chose candidate `step_8192.pt` (also recorded as the `best_stable_walking_model.pt` alias) after 10 evaluation episodes: 100% excessive-pitch falls, mean duration 0.614 s, success rate 0. The archive has no checkpoint with verified stable walking. The phrase best checkpoint refers only to that selection heuristic, not a successful gait or the last saved training state.

## 6.8 Experimental Scenarios and Test Cases

Each checkpoint was tested at commanded speeds 0.2, 0.3, 0.5, 0.7 and 0.8 m/s under deterministic execution. Five trials were conducted at each command. All were evaluated with a 500-step maximum horizon, although each trial terminated early from pitch failure.

## 6.9 Evaluation Protocol

The `protocol.json` states that evaluation used deterministic policy means, five episodes per command, the common baseline environment configuration, and no training or weight updates. This makes the four-checkpoint test directly comparable under that protocol. The five repeats are useful as a bounded check but too few and too correlated to establish broad statistical robustness.