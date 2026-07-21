---
title: "PPO: Proximal Policy Optimization"
date: 2026-07-17
permalink: /ppo-overview/
excerpt: "Notes on Proximal Policy Optimization — the clipped surrogate objective, GAE, and the training loop."
categories:
  - reinforcement-learning
tags:
  - ppo
  - policy-gradient
  - gae
toc: true
toc_label: "On this page"
toc_icon: "file-alt"
toc_sticky: true
---

## Paper

- Schulman et al., ["Proximal Policy Optimization Algorithms"](https://arxiv.org/abs/1707.06347) (2017)

## Motivation

Standard policy gradient methods perform one gradient update per data sample, then discard the data. PPO enables **multiple epochs of minibatch updates** on the same batch, making it far more sample-efficient — while a clipped objective keeps the repeated updates from destabilizing the policy.

Why not existing alternatives?

- **Q-learning**: fails even on simple continuous-control problems.
- **TRPO**: incompatible with architectures that use noise (e.g. dropout) or parameter sharing between policy and value function, and its constrained optimization is complex to implement.

## Notation

| Symbol | Meaning |
|--------|---------|
| $N$ | number of parallel actors collecting data |
| $T$ | timesteps each actor runs per iteration (batch size = $NT$) |
| $K$ | number of epochs over the batch |
| $M$ | minibatch size, $M \le NT$ |
| $\gamma$ | discount factor (property of the *problem*) |
| $\lambda$ | GAE parameter (property of the *estimator*) |
| $\varepsilon$ | clip range |

## The algorithm

### 1. Choose hyperparameters

Pick $N$, $T$, $K$, $M$, learning rate, $\gamma$, $\lambda$, $\varepsilon$. Typical values: $K = 3$–$10$, $\gamma \approx 0.99$, $\lambda \approx 0.95$, $\varepsilon = 0.2$.

### 2. Collect rollout with $\pi_{\text{old}}$

Run the current policy $\pi_{\theta_\text{old}}$ (the **actor**) in $N$ parallel environments for $T$ steps each. For every timestep, store:

- state $s_t$, action $a_t$, reward $r_t$
- done flag (did the episode end?)
- log-probability $\log \pi_{\theta_\text{old}}(a_t \mid s_t)$
- value estimate $V_{\theta_\text{old}}(s_t)$ from the **critic**

The stored log-probs and values are the frozen reference quantities that the later epochs compare against.

### 3. Compute GAE advantages — once

The advantage is computed **recursively, backwards** from the end of the trajectory:

$$
\hat{A}_t = \delta_t + \gamma \lambda \, \hat{A}_{t+1}
$$

seeded with $\hat{A}$ at the boundary set to $0$. The TD error $\delta_t$ splits into two cases:

$$
\delta_t =
\begin{cases}
r_t - V(s_t) & \text{if } s_{t+1} \text{ is terminal} \\
r_t + \gamma V(s_{t+1}) - V(s_t) & \text{otherwise}
\end{cases}
$$

or equivalently in one line with a done mask:

$$
\delta_t = r_t + \gamma \, V(s_{t+1}) \, (1 - \text{done}_t) - V(s_t)
$$

**What are $\gamma$ and $\lambda$?**

- $\gamma$ (discount factor) defines how much future reward is worth relative to immediate reward. It is part of the return itself.
- $\lambda$ (GAE parameter) tunes the **bias–variance tradeoff** of the advantage estimate. $\lambda = 0$ reduces to the one-step TD error (low variance, high bias — fully trusts the critic); $\lambda = 1$ reduces to the Monte Carlo return minus baseline (unbiased, high variance — fully trusts observed rewards). Intermediate values blend exponentially weighted $n$-step estimates.

The advantages $\hat{A}_t$ and the value targets $V_t^{\text{targ}} = \hat{A}_t + V_{\theta_\text{old}}(s_t)$ are now **frozen** for the rest of the iteration.

### 4. Optimize for $K$ epochs of minibatches

For $K$ epochs, sample minibatches of size $M$ from the frozen batch and take one gradient step per minibatch, **minimizing** the combined loss:

$$
\mathcal{L}(\theta) = -L^{CLIP}(\theta) + c_1 L^{VF}(\theta) - c_2 S[\pi_\theta](s_t)
$$

The signs mean: maximize $L^{CLIP}$, minimize the value error $L^{VF}$, maximize the entropy $S$.

**The probability ratio.** $L^{CLIP}$ is built on

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}
$$

— **new policy in the numerator**, probability of the action given the state. Semantically: how much the updated policy has changed its mind about the action that was actually sampled. $r_t = 1.3$ means the action is now 30% more likely than under the collecting policy. In code this is computed in log-space for numerical stability:

$$
r_t = \exp\!\big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_\text{old}}(a_t \mid s_t)\big)
$$

**The clipped surrogate objective:**

$$
L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \Big[ \min\big( r_t(\theta)\,\hat{A}_t,\; \text{clip}(r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon)\,\hat{A}_t \big) \Big]
$$

**Why the minimum of both terms?** The clip alone caps the ratio; the $\min$ makes the objective *pessimistic*, and the asymmetry is the point:

- $\hat{A}_t > 0$ (good action): the unclipped term grows with $r_t$, but the clipped term flattens at $(1+\varepsilon)\hat{A}_t$. The min goes flat past the clip boundary — zero gradient — so there is **no incentive to over-increase** the action's probability.
- $\hat{A}_t < 0$ (bad action): if the policy has drifted to make a bad action much more likely, the unclipped term is *more negative* than the clipped one, and the min picks it. The **full penalty still applies** and the gradient pushes back.

Improvements are capped; damage is not forgiven. This one-sided conservatism is what lets PPO run many epochs on stale data without TRPO's expensive trust-region machinery.

**The value loss** $L^{VF} = (V_\theta(s_t) - V_t^{\text{targ}})^2$ trains the critic. The *target* is frozen from step 3; the *prediction* $V_\theta(s_t)$ is recomputed with the current $\theta$ at every step and is dragged toward the target. (Frozen target, live prediction — only one of them moves.)

**The entropy bonus** $S$ measures how spread out the action distribution is. High entropy = more exploration; adding it as a bonus delays premature collapse onto a single action.

### 5. Loop

After $K$ epochs: set $\theta_\text{old} \leftarrow \theta$, discard the batch, and return to step 2. The improved critic yields better value estimates on the next rollout, which yield better GAE advantages, which yield a better policy update.

## Key takeaways

- GAE runs **once per rollout**; the gradient step runs **per minibatch × $K$ epochs**. The frozen advantages are reused, never recomputed, within an iteration.
- PPO is essentially **on-policy**: the only off-policyness is the small lag between $\pi_\text{old}$ and $\pi_\theta$ within one iteration, which the ratio + clip corrects for.
- $K$ trades sample efficiency against policy drift: too high and the ratios saturate the clip, gradients vanish or go stale.

