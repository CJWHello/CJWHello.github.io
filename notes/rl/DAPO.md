# DAPO 学习笔记

> DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）是面向 LLM RLVR 的在线策略优化方法。它围绕采样效率、长回答和 token-level 训练稳定性改造 GRPO 类流程。

## 1. 它要解决的问题

在可验证奖励任务中，GRPO 的 group 可能出现两种低效情况：

- 全部回答正确或全部错误，组内奖励方差为零，无法构造有效 Advantage；
- 回答过长会挤占 batch token 预算，甚至造成长度偏置；
- token-level ratio 的截断范围不对称或过窄时，正负方向更新可能不均衡。

DAPO 关注的是：把有限 rollout 预算更多分配给“有区分度、能产生梯度”的 group。

## 2. 常见核心设计

不同实现细节应以原论文为准，但 DAPO 的代表性设计包括：

| 设计 | 作用 |
| ---- | ---- |
| Dynamic Sampling | 跳过奖励全相同的 group，补采样直到获得有效 group 或达到预算 |
| Clip-Higher | 解耦 ratio 的上下裁剪边界，给正向更新更合适的空间 |
| Token-level Policy Gradient | 在 token 粒度累计策略梯度，改善长回答训练 |
| Overlong Reward Shaping | 对过长回答施加平滑惩罚，避免无效拖长 |

### Dynamic Sampling

若一个 group 的奖励集合为 {ri}，且：

\[
\max_i r_i=\min_i r_i,
\]

则组内 Advantage 全为零，没有有效梯度。Dynamic Sampling 会丢弃或补充该 group，而不是把 compute 花在零信号样本上。

### Decoupled Clip

PPO/GRPO 常使用对称 clip：

\[
\operatorname{clip}(r,1-\epsilon,1+\epsilon).
\]

DAPO 类方法会允许上下界独立设置：

\[
\operatorname{clip}(r,1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}}).
\]

这样可以根据训练中正、负 Advantage 的不平衡程度调节策略更新空间。具体数值不是算法定义的一部分，应随任务和实现调参。

### Overlong Reward Shaping

对接近或超过长度上限的回答给平滑惩罚，避免模型通过冗长推理投机获得奖励。目标不是简单鼓励“越短越好”，而是避免无信息的超长输出。

## 3. 训练流程

~~~mermaid
flowchart TD
  Q["prompt"] --> S["sample response group"]
  S --> V["verifier scores"]
  V --> Z{"reward variance > 0?"}
  Z -- "no" --> DS["dynamic resampling"]
  DS --> S
  Z -- "yes" --> A["group relative advantage"]
  A --> C["decoupled clip + token-level loss"]
  C --> L["length shaping"]
  L --> U["policy update"]
~~~

## 4. 与 GRPO 的关系

GRPO 提供了“无 Critic 的 group relative advantage”主框架；DAPO 在该框架上重点优化样本利用率和长序列训练稳定性。

| 维度 | GRPO | DAPO |
| ---- | ---- | ---- |
| Advantage | group relative | group relative |
| 无效 group | 可能仍参与 batch | dynamic sampling 尽量过滤 |
| Clipping | 通常对称 | 可解耦上下界 |
| 长度问题 | 需额外处理 | 显式 overlong shaping |

## 5. 面试速记

**DAPO 最重要的工程价值？** 不只改 loss，还提高在线 rollout 的有效样本比例，减少全对或全错 group 浪费的计算。

**Dynamic Sampling 为什么有用？** group 奖励无方差时 Advantage 为零，继续反传没有学习信号。

**DAPO 和 GSPO 的侧重点？** GSPO 聚焦 sequence-level ratio 的稳定性；DAPO 聚焦有效 group 采样、clip 和长度控制。

## 参考资料

ByteDance Seed. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, 2025. 具体 loss 与超参数应以论文和开源实现为准。

