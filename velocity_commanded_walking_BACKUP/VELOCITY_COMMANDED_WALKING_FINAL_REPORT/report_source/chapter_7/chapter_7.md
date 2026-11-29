# CHAPTER 7 — RESULTS AND DISCUSSION

## 7.1 Training Performance Analysis

The original baseline, A and B runs finish at 16,384 steps with nearly identical mean episode return (153.60, 153.81 and 153.61), episode length (about 60 steps) and fall rate (100%). Every one of 271 recorded episodes per run ended in excessive pitch. The final run reports a higher reward scale (284.39) and lower logged training tracking statistic, but its duration remained about 60 steps and all 496 episodes still terminated from excessive pitch. Reward scale and training phase therefore do not demonstrate task completion.

## 7.2 Cumulative Reward Analysis

The training-return curve describes reward accumulated by short trajectories, including shaping terms and alive reward. It improves numerically in the final stage, but the episode-length and termination plots show that episodes end after roughly 0.6 seconds. The correct interpretation is that the reward optimizer improved some local reward components without establishing viable gait or forward command following.

## 7.3 Learning Curve and Convergence Behaviour

The original experiments show little separation in reward or length under the two isolated hyperparameter changes. The final run has 29 logged updates over 29,696 steps, but no successful curriculum transition. Its PPO update metrics (actor/critic loss, KL, clipping and explained variance) show optimizer activity, not convergence to the walking objective. Limited duration and one seed prevent claims of statistical convergence.

## 7.4 Episode Length and Survival Analysis

The common evaluation mean duration is 0.619 s for the final attempt, 0.618 s for baseline, 0.630 s for A and 0.617 s for B. Each has 25 of 25 falls. At five commands, mean duration by model remains near 0.6 seconds. This is far below the 500-step maximum; it signals early termination rather than sustained locomotion.

## 7.5 Success Rate and Task Completion Analysis

Walking success was zero of 100 trials, and all 100 termination labels are excessive pitch. The final attempt therefore did not meet the primary objective. No figure or video in this report is described as a successful walking demonstration. Videos are supplied as genuine policy/failure evidence and must be viewed as such.

## 7.6 Exploration versus Exploitation Analysis

Entropy is the uncertainty of the action distribution; action standard deviation is a parameterization of that spread; the entropy coefficient scales the entropy bonus in the training objective. The original logs and plots show the measured entropy/action standard-deviation trajectory; the final run starts with a smaller action spread and lower entropy coefficient than baseline. At evaluation, all four policies act deterministically. A smaller spread could reduce exploratory variation but cannot by itself create a useful gait. Results do not support a simple claim that less exploration caused or solved the failures; posture, curriculum progression, reward signals and actuator coordination also matter.

## 7.7 Policy Performance in Different Scenarios

Across all five tested commands, the measured mean forward velocity is negative (approximately −0.18 to −0.21 m/s) while the requested command is positive. Mean forward displacement is also negative, around −0.12 to −0.15 m per episode. The policy has not learned the sign of desired progression in these test cases. Performance becomes no more successful at the slower commands; every tested speed still falls.

## 7.8 Comparative Evaluation

In the common evaluation, baseline mean actual velocity is −0.187 m/s, A −0.197 m/s, B −0.189 m/s, and the final attempt −0.196 m/s. Average duration is roughly 0.62 s for all. These differences are small compared with the common failure outcome and do not identify a better walking policy. The best candidate selection among final-run checkpoints used duration only after all candidates tied at 100% fall rate.

## 7.9 Hyperparameter Sensitivity Analysis

Changing lr from .0003 to .0001 (A) while keeping entropy .01 slightly changes reported mean return and duration but does not change 100% fall rate. Changing entropy from .01 to .001 (B) with lr .0003 also leaves the outcome unchanged. Since there is one seed per configuration and outcomes are floor-limited by universal early falls, the evidence is insufficient for precise sensitivity or causal claims. Parameters not varied in a controlled experiment are discussed theoretically, not as measured effects.

## 7.10 Performance Consistency

Within the common deterministic test, the command-specific actual velocities cluster around backward motion and all episodes end with the same reason. This is consistency of failure, not robustness. Repeated trials are only five per command and share one checkpoint and simulator; results do not establish generalization to new initializations or model variations.

## 7.11 Stability Analysis and Improvements

The final configuration increased posture weight, reduced initial Gaussian spread, lowered the entropy coefficient, tightened target KL and enabled curriculum. Nevertheless, the run stayed at stage 1 and ended early after the configured stability-gain condition was not met. Mean episode length around 60 decisions is below the stage-1 180-step progression criterion. The evidence therefore shows attempted stability-focused changes but no realized stability improvement.

## 7.12 Interpretation of Experimental Results

Several apparently positive training metrics are not aligned with the terminal outcome. Shaped rewards can increase through posture and alive terms even when forward displacement remains negative and episodes fail. Training MAE values depend on the active command curriculum; in the final run this statistic was collected during balance-stage commands and should not be equated with the independent 0.2–0.8 m/s evaluation. The common test is the stronger direct test of command following.

## 7.13 Limitations and Challenges

The sample is small and single-seed; the final run is incomplete against its step target; the curriculum did not progress; no stable walking was recorded; and no human kinematic or EMG validation was available. The report sample PDF is missing from the supplied accessible files, so formatting follows the eight-chapter hierarchy described in the prompt rather than visually matching that PDF. Student names, registration numbers, guide details and contributions remain placeholders. External literature uses different models and cannot validate this controller.