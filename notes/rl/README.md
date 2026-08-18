# 强化学习与 LLM 后训练总览

> 强化学习（Reinforcement Learning，RL）的目标不是拟合一个固定标签，而是学习一个策略 Policy，使它在环境交互中获得更高的长期回报。LLM 后训练把“环境”具体化为提示词、模型回答和奖励信号。

## 1. 基本对象

| 概念 | 含义 | LLM 后训练中的对应 |
| ---- | ---- | ---- |
| State，s | 当前环境状态 | prompt、已生成的 token |
| Action，a | 当前动作 | 下一个 token |
| Policy，πθ | 动作分布 | LLM 的 next-token 分布 |
| Reward，r | 反馈信号 | 规则验证、Reward Model、偏好标签 |
| Return，G | 累积奖励 | 一条回答或一段轨迹的总分 |
| Advantage，A | 动作比基线好多少 | 回答比组内平均表现好多少 |

策略梯度的基本形式：

\[
\nabla_\theta J(\theta)=
\mathbb E\left[
\nabla_\theta\log\pi_\theta(a\mid s) A(s,a)
\right].
\]

直觉是：高 Advantage 的动作提高概率，低 Advantage 的动作降低概率。

## 2. 学习路线

~~~mermaid
flowchart LR
  A["Policy Gradient"] --> B["Actor-Critic / GAE"]
  B --> C["PPO"]
  C --> D["GRPO"]
  D --> E["GSPO / DAPO"]
  F["Preference pairs"] --> G["DPO"]
  G --> H["无需在线采样的偏好优化"]
  C --> I["RLHF"]
  D --> J["RLVR: verifiable rewards"]
~~~

建议顺序：

1. 先理解 REINFORCE、baseline 与 Advantage；
2. 学 PPO，理解 importance ratio、clipping、KL 约束；
3. 学 GRPO，理解为什么 LLM 可以用组内相对奖励替代 Critic；
4. 再看 GSPO、DAPO 的稳定性与采样改进；
5. 将 DPO 单独理解为 offline preference optimization 路线。

## 3. 算法地图

| 算法 | 数据/奖励 | 是否在线采样 | 是否需要 Critic | 关键点 |
| ---- | ---- | ---- | ---- | ---- |
| DPO | 偏好对 chosen/rejected | 否 | 否 | 直接优化偏好，不显式训练 Reward Model |
| PPO | 环境/Reward Model 奖励 | 是 | 通常需要 | clipped policy objective |
| GRPO | 一组回答的奖励 | 是 | 否 | group relative advantage |
| GSPO | 一组回答的奖励 | 是 | 否 | sequence-level importance ratio |
| DAPO | 可验证或规则奖励 | 是 | 否 | dynamic sampling 与 token-level 优化 |

## 4. 选择建议

- 只有离线偏好对：优先 DPO；
- 有 Reward Model 或可交互环境，且需要成熟稳定的通用算法：PPO；
- LLM 推理任务有可验证奖励，且 Critic 成本高：GRPO；
- 长 CoT、MoE 或在线训练不稳定：关注 GSPO；
- 数学/代码等可验证任务，希望提高样本利用率：关注 DAPO。

## 5. 共通风险

- Reward hacking：策略钻奖励函数空子；
- KL 过大：新策略偏离参考模型太远，语言质量退化；
- Reward variance 大：梯度估计不稳定；
- 长回答偏置：长度本身影响概率、奖励或优势；
- 训练分布偏移：在线采样策略不断改变，旧数据不能无限复用。

## Cheat Sheet

~~~text
DPO：离线偏好对，直接提升 chosen 相对 rejected 的概率。
PPO：在线采样 + Critic，使用 clip 限制策略更新。
GRPO：多次回答同一问题，用组内相对奖励作 Advantage，不训练 Critic。
GSPO：将 token-level ratio 换成 sequence-level ratio，降低长序列更新不稳定性。
DAPO：动态筛选有效 group，加 token-level loss 和长度控制，提高 RLVR 训练效率。
~~~

## 参考资料

1. Sutton & Barto. *Reinforcement Learning: An Introduction*.
2. Schulman et al. *Proximal Policy Optimization Algorithms*, 2017.
3. Rafailov et al. *Direct Preference Optimization*, 2023.
4. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024.

