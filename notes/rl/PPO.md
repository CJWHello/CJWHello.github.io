# PPO 学习笔记

> PPO（Proximal Policy Optimization）是最常用的在线策略优化算法之一。它的核心是：允许策略变好，但限制每次更新不要离旧策略太远。

## 1. 为什么需要 PPO

普通 Policy Gradient 直接增大高奖励动作的概率，步长过大时会让策略突然崩坏。PPO 用旧策略 πold 采样，并用 probability ratio 衡量新旧策略差异：

\[
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\]

若 r 太大或太小，说明更新过猛。

## 2. Clipped Objective

\[
\mathcal L_{\mathrm{PPO}}=
\mathbb E_t
\left[
\min
\left(
r_t A_t,\ 
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t
\right)
\right].
\]

- At 大于 0：希望提高动作概率，但 r 超过 1+ε 后不再给额外收益；
- At 小于 0：希望降低动作概率，但 r 小于 1-ε 后不再鼓励继续降低；
- ε 是可接受的更新范围。

这不是硬性禁止策略改变，而是给过大的单步更新截断激励。

## 3. Advantage 与 Critic

PPO 通常使用 Actor-Critic：

\[
A_t=G_t-V_\phi(s_t).
\]

Actor 是策略 πθ，决定动作分布；Critic 是价值函数 Vφ，预测从当前状态开始的期望回报。Advantage 表示这次动作比 Critic 预期好多少。

实践中常用 GAE 估计 Advantage，在偏差和方差之间折中。

## 4. LLM 中的 PPO

~~~mermaid
flowchart TD
  P["prompt"] --> A["policy generates response"]
  A --> R["Reward Model / verifier"]
  R --> ADV["return and advantage"]
  ADV --> PPO["PPO clipped update"]
  REF["reference policy"] --> KL["KL penalty"]
  A --> KL
  KL --> PPO
~~~

LLM 中的一条 response 是一条 trajectory，每个 token 是一个 action。常见总目标还会加入：

\[
\mathcal L=
\mathcal L_{\mathrm{PPO}}
-\beta\,\operatorname{KL}
\left(
\pi_\theta\parallel\pi_{\mathrm{ref}}
\right).
\]

KL 项防止模型为了奖励而偏离 SFT/reference model 太多。

## 5. 优缺点

| 优点 | 缺点 |
| ---- | ---- |
| 稳定、通用、工程成熟 | 常需要 Value Model / Critic |
| 适合在线交互和 RLHF | 在线采样成本高 |
| clip 易于实现 | 多轮更新时仍需监控 KL 和 ratio |

## 6. 面试速记

**PPO 为什么稳定？** 用 ratio clip 限制新旧策略的单次偏移，并常配合 KL 约束。

**PPO 为什么需要 Critic？** Critic 提供 baseline，降低 policy gradient 的方差，并构造 Advantage。

**PPO 与 DPO 的区别？** PPO 需要在线采样奖励；DPO 在离线偏好对上直接训练。

## 参考资料

Schulman et al. *Proximal Policy Optimization Algorithms*, 2017.

