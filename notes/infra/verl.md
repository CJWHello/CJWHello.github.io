# verl 学习笔记

> verl 是面向 LLM 强化学习后训练的开源训练框架，重点解决 PPO、GRPO 等算法在多 GPU 环境下的 rollout、训练和资源调度问题。

## 1. 它解决什么问题

LLM RL 训练同时包含生成、打分和更新：

~~~text
Prompt -> Actor rollout -> Reward / Verifier -> Advantage -> Policy update
~~~

这些阶段的算力特征不同：rollout 偏推理与 KV Cache，训练偏反向传播和激活显存。verl 将它们组织为可扩展的分布式流水线。

~~~mermaid
flowchart LR
  P["prompts"] --> A["Actor rollout"]
  A --> R["Reward Model / verifier"]
  R --> ADV["advantage"]
  ADV --> U["PPO / GRPO update"]
  U --> A
~~~

## 2. 核心角色

| 角色 | 职责 |
| ---- | ---- |
| Actor | 生成回答，计算新策略 log probability |
| Rollout Engine | 高吞吐生成，常接 vLLM 等引擎 |
| Critic | PPO 中估计 Value；GRPO 通常不需要 |
| Reference Policy | 提供 KL 约束基准 |
| Reward / Verifier | 给回答评分，例如规则校验或 Reward Model |

## 3. 为什么适合 LLM RL

- 支持 PPO、GRPO 等后训练流程；
- 将 rollout 与训练解耦，便于使用不同后端；
- 支持分布式并行、显存优化和权重同步；
- 可接入规则奖励，适合数学、代码等 RLVR 任务。

## 4. 使用时的关注点

- rollout 吞吐通常决定整体训练速度；
- 奖励无方差的 group 对 GRPO 没有有效梯度；
- Actor、Reference、Reward、Critic 可能同时占显存；
- 要监控 KL、奖励分布、回答长度、有效样本率。

## Cheat Sheet

verl 不是一个新的 RL 算法，而是把 LLM 的 rollout、奖励计算和策略更新高效组织起来的训练系统。

