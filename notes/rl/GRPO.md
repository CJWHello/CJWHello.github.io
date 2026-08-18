# GRPO 学习笔记

> GRPO（Group Relative Policy Optimization）面向 LLM 的在线策略优化方法。它对同一个 prompt 一次采样多条回答，用组内相对奖励构造 Advantage，因此不需要单独训练 Critic。

## 1. 为什么不用 Critic

PPO 常需要 Value Model 估计 V(s)，但在大 LLM 中 Critic 会增加显存、训练复杂度和不稳定性。GRPO 让同一 prompt 的多条回答相互作为 baseline。

对一个 prompt q，采样 G 条回答，每条奖励为 ri：

\[
\mu=\frac{1}{G}\sum_{i=1}^{G}r_i,
\qquad
\sigma=\sqrt{\frac{1}{G}\sum_{i=1}^{G}(r_i-\mu)^2}.
\]

组内相对 Advantage：

\[
A_i=\frac{r_i-\mu}{\sigma+\varepsilon}.
\]

回答比组平均好，Ai 为正；比组平均差，Ai 为负。

## 2. 优化目标

GRPO 仍借鉴 PPO 的 importance ratio 和 clipping。对 response 中第 t 个 token：

\[
r_{i,t}(\theta)=
\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}
{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})}.
\]

简化目标：

\[
\mathcal L_{\mathrm{GRPO}}=
\mathbb E
\left[
\frac{1}{|o_i|}
\sum_t
\min
\left(
r_{i,t}A_i,\ 
\operatorname{clip}(r_{i,t},1-\epsilon,1+\epsilon)A_i
\right)
\right]
-\beta\,\mathrm{KL}.
\]

这里同一回答的每个 token 共享一个组级 Advantage，KL 项约束策略不要远离 reference model。

## 3. 训练流程

~~~mermaid
flowchart TD
  Q["prompt q"] --> S["sample G responses"]
  S --> R["verifier / Reward Model scores"]
  R --> A["group mean and std -> advantage"]
  A --> O["clipped policy update + KL"]
  O --> N["new policy"]
~~~

## 4. 适用场景与局限

适合数学、代码、逻辑推理等有规则验证器的 RLVR 场景。奖励可来自答案对错、单元测试、格式检查等。

局限：

- 需要同一 prompt 多次采样，生成成本较高；
- 若一个 group 的奖励完全相同，Advantage 接近零，几乎没有学习信号；
- 组内相对好不代表绝对质量足够高；
- 长回答的 token-level ratio 仍可能带来训练不稳定。

## 5. 面试速记

**GRPO 的核心改进？** 用 group relative reward 替代 Critic baseline，省掉 Value Model。

**GRPO 和 PPO 的关系？** 都使用 on-policy rollout、ratio、clipping 与 KL；区别主要是 Advantage 的估计方式。

## 参考资料

Shao et al. *DeepSeekMath*, 2024.

