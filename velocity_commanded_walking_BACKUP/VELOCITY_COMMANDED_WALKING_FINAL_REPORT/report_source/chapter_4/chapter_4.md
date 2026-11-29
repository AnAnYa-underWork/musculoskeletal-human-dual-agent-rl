# CHAPTER 4 — PROPOSED REINFORCEMENT LEARNING METHODOLOGY

## 4.1 Overview of the Proposed Methodology

Training alternates between collecting fixed-length on-policy rollouts and optimizing an actor–critic network on minibatches. The final run uses four parallel environment instances in a dummy vector wrapper, rollout length 256, minibatch size 256 and five PPO epochs. Checkpoints are periodically saved and a limited set of candidates is evaluated.

## 4.2 Selection and Justification of RL Algorithm

PPO is verified by the local source and offers a practical implementation for continuous controls. It supports stochastic exploration and multiple update passes while clipping the policy ratio to reduce destructive changes. This is an implementation rationale, not a claim PPO is always superior for musculoskeletal control.

## 4.3 Mathematical Foundation

For old and new policies, the ratio is ρ_t(θ)=π_θ(a_t|s_t)/π_θold(a_t|s_t). PPO maximizes L^CLIP=E[min(ρ_t A_t, clip(ρ_t,1−ε,1+ε)A_t)] + c_ent E[H(π_θ(·|s_t))], together with a value-regression term weighted by c_v=0.5. The value target uses squared error. GAE estimates advantages as δ_t=r_t+γV(s_(t+1))−V(s_t), A_t=Σ_(l=0)^∞(γλ)^l δ_(t+l). Here γ=0.99, λ=0.95, ε=0.2. For a diagonal Normal policy, H is the summed differential entropy across action dimensions.

## 4.4 Agent Architecture

The actor and critic are separate MLP heads with two hidden layers of 256 units and tanh activation. The policy outputs means for the 578 action dimensions and uses a learnable per-action log standard deviation. The critic estimates a scalar value. Orthogonal/controlled layer initialization and running observation normalization are present in the local actor–critic implementation.

## 4.5 Policy Representation

The stochastic policy is diagonal Normal: a_t∼N(μ_θ(s_t), diag(σ_θ²)), where log σ is a learned vector clamped to [−4,1]. Initial log standard deviation is −0.5 for the three original trials and −0.8 for the final stability attempt. A deterministic evaluation returns μ_θ(s) rather than sampling. These modes answer different questions: stochastic action collection explores; deterministic trials measure repeatable deployment behavior under the fixed protocol.

## 4.6 Value Function Estimation

The critic learns to predict discounted return using PPO rollout targets. Its loss, approximate KL, clip fraction and explained variance are logged. The final run shows a high critic loss and low/near-zero explained variance in the supplied update series, indicating value prediction is not yet a reliable summary of the unstable task. The exact loss scale depends on reward scale and target construction.

## 4.7 Exploration–Exploitation Strategy

Exploration means trying varied muscle actions to discover useful balance and stepping patterns; exploitation means using actions already believed to earn return. The entropy coefficient c_ent controls the weight of policy entropy in the PPO objective. Policy entropy is the distribution’s uncertainty, while standard deviation is the Gaussian spread parameter, and the coefficient is a scalar multiplier—these are related but not interchangeable. Larger c_ent generally sustains more stochasticity; reducing it generally favors exploitation. The learned log standard deviation can change even with a fixed coefficient. Training logs show entropy and action-scale trends; the final run’s deterministic 100-trial evaluation shows that a lower entropy coefficient alone did not produce stable forward gait.

## 4.8 Learning and Policy Update Mechanism

Each rollout stores observations, actions, log probabilities, values, rewards and terminal masks. GAE computes advantage targets. The minibatch update optimizes the clipped policy objective and critic regression while adding entropy regularization; gradients are norm-clipped. Approximate KL may stop further epochs when it exceeds the configured target. The learning rate is linearly annealed in the final configuration.

## 4.9 Hyperparameter Selection

The original comparison holds seed, step budget and most settings fixed while changing either learning rate or entropy coefficient. Baseline=(0.0003, 0.01); A=(0.0001, 0.01); B=(0.0003, 0.001). The final attempt=(0.0001, 0.001), with five rather than ten epochs, target KL 0.002 rather than 0.02, a reduced initial log standard deviation, increased posture weight, and staged curriculum. Because several dimensions changed together, the final run is a stability-focused configuration attempt, not a controlled one-factor ablation.

## 4.10 Algorithmic Workflow and Pseudocode

Initialize environment, normalizer, policy, critic and optimizer. Repeat until the step cap or stop criterion: collect rollout using sampled actions; compute GAE and returns; for each PPO epoch/minibatch update actor and critic with clipping and entropy regularization; log metrics; save periodic checkpoints; run limited deterministic evaluation at selection points; stop if episode duration and fall metrics do not improve. This describes the executed design; the final run was stopped early after persistent short pitch-failure episodes.

## 4.11 Computational Complexity Analysis

For observation size d_s=679, action size d_a=578, and two 256-unit hidden layers, a forward pass is dominated by dense matrix products of order O(d_s·256+256²+256·d_a), in addition to MuJoCo’s multibody and contact computations. PPO update cost scales with rollout samples times epochs and network forward/backward cost. The recorded final attempt completed 29,696 environment steps in 104.7 seconds on CPU; this throughput is environment- and host-specific.