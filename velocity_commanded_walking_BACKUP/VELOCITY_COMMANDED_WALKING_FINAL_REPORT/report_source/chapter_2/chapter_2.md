# CHAPTER 2 — LITERATURE REVIEW

## 2.1 Overview of Existing Approaches

Walking controllers range from trajectory optimization and reflex models to model-free policy learning and imitation. Trajectory and reflex approaches encode strong structure but may require model-specific design; RL can optimize feedback directly through interaction but requires substantial sampling and carefully chosen objectives. Human musculoskeletal models amplify both challenges because the action space is highly redundant and muscle activation dynamics shape the resulting forces.

## 2.2 Review of Relevant Research Papers

The reviewed works include PPO and GAE [1], [2], TRPO [3], MuJoCo [4], Gym interfaces [5], neuromechanical RL [6], natural walking on musculoskeletal models [7], the Learn to Run challenge [8], model-based human walking [9], demonstration-free high-dimensional musculoskeletal walking [10], biologically plausible walking objectives [11], physics-based character control [12], legged locomotion [13], massively parallel RL [14], and maximum-entropy methods [15], [16]. These studies show possible methods and reported outcomes in their own systems; they are not evidence that this project achieved the same results.

## 2.3 Identify the Paper or Papers Used to Design Our RL Formulation

The project source does not identify a single paper as the direct provenance of the reward or MDP. PPO mechanics are consistent with the clipped surrogate formulation [1] and GAE [2]. The closest domain precedents are the Learn to Move neuromechanical work [6], natural walking with musculoskeletal models [7], and the later model-based RL walking study [9]. Those papers are contextual analogues, not claimed direct copies.

## 2.4 Explain How the Original Research Was Adapted

The implementation adapts general policy-gradient learning to the local MuJoCo model, its 578 controls and its observation builder. The reward is project-specific: exponential command-velocity and posture terms, a contact-dependent gait score, a stability term, smoothed control-effort cost and terminal fall cost. Unlike reference-motion imitation, the available code does not track a recorded gait trajectory. The 2021 curriculum-based natural-walking paper [7] provides a useful design comparison, but the present project’s source does not reproduce its seven-term curriculum.

## 2.5 Traditional AI/ML Approaches

A manually designed reflex policy can encode phase-dependent muscle responses, and trajectory optimization can solve for actions under an explicit model. Both provide useful structure but require model-specific choices. Supervised imitation additionally requires reference trajectories and a reliable mapping into this model’s controls. The project uses neither a confirmed reference-motion dataset nor an explicit motion-tracking loss.

## 2.6 Reinforcement Learning-Based Approaches

On-policy policy gradients use fresh rollouts and can represent stochastic continuous feedback. Off-policy methods such as SAC reuse replay data and optimize reward plus entropy, potentially improving sample efficiency [15]. Musculoskeletal RL work demonstrates both the promise of learned motor control and the difficulty of achieving physiologically plausible and robust behavior [6]–[11]. Here the observed policy regresses to backward motion and falls early, so literature success cannot be transferred to this result.

## 2.7 Review of Selected RL Algorithms

PPO [1] uses a clipped probability-ratio objective and supports multiple minibatch epochs over each rollout. TRPO [3] constrains policy updates through a trust region. SAC [15] is an off-policy maximum-entropy actor–critic method, and the walking study in [16] illustrates entropy-regularized locomotion learning. The implemented method is PPO, verified in `agent/ppo_agent.py`; alternative algorithms were not run in this project.

## 2.8 Comparative Analysis of Existing Methods

PPO offers relatively straightforward implementation and bounded update ratios, but does not itself ensure stability or sample efficiency. Domain literature reports robust musculoskeletal gait under different rewards, model details, curricula and training budgets [7], [10], [11]. These comparisons identify plausible methods for future work; differences in model, actuation, observation, objective and evaluation prevent direct quantitative comparison with the present run.

## 2.9 Research Gap and Project Motivation

The project’s practical question is whether a command-conditioned PPO policy can control the supplied high-dimensional MS-Human-700 walking derivative with this reward and training setup. The experiments show that changing only learning rate or entropy coefficient does not solve early pitch failure. The gap demonstrated here is a local engineering gap: training does not pass the balance stage or meet the minimum episode duration criteria needed to progress through the configured curriculum.