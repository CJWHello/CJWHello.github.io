# GSPO 学习笔记

> GSPO（Group Sequence Policy Optimization）是面向 LLM 长序列在线强化学习的策略优化方法。它保留 group relative advantage，但将 token-level importance ratio 改为 sequence-level ratio，以降低长回答中逐 token 比率累积带来的不稳定。

## 1. 动机

GRPO 的目标通常在每个 token 上计算 ratio。对长 CoT 或 MoE 模型，个别 token 的比率波动可能被放大，造成训练不稳定、样本权重失真或 token 级 clipping 过于碎片化。

GSPO 的关键观点是：奖励通常评价的是整段回答，因此策略更新的权重也可以在 response sequence 层面计算。

## 2. Sequence-level Ratio

对回答 o，序列概率为：

\[
\pi_\theta(o\mid q)=
\prod_{t=1}^{|o|}
\pi_\theta(o_t\mid q,o_{<t}).
\]

直接相除会随长度指数变化，因此常用长度归一化的 sequence ratio：

\[
r_{\mathrm{seq}}(\theta)=
\exp
\left(
\frac{1}{|o|}
\sum_{t=1}^{|o|}
\log\pi_\theta(o_t\mid q,o_{<t})
-
\log\pi_{\mathrm{old}}(o_t\mid q,o_{<t})
\right).
\]

它可以理解为每个 token importance ratio 的几何平均，减少回答长度本身造成的尺度差异。

## 3. 目标与流程

使用 group relative advantage Ai，并在 sequence 层应用 clipping：

\[
\mathcal L_{\mathrm{GSPO}}=
\mathbb E_i
\left[
\min
\left(
r_{\mathrm{seq},i}A_i,\
\operatorname{clip}(r_{\mathrm{seq},i},1-\epsilon,1+\epsilon)A_i
\right)
\right]
-\beta\,\mathrm{KL}.
\]

~~~mermaid
flowchart LR
  A["same prompt"] --> B["sample a group of responses"]
  B --> C["score responses"]
  C --> D["group relative advantages"]
  D --> E["sequence-level ratios"]
  E --> F["clip + KL update"]
~~~

## 4. 与 GRPO 的区别

| 维度 | GRPO | GSPO |
| ---- | ---- | ---- |
| Advantage | group relative | group relative |
| Ratio 粒度 | token level | sequence level |
| 主要动机 | 去掉 Critic | 稳定长序列更新 |
| 适合 | 通用 RLVR | 长 CoT、MoE、比率波动明显的训练 |

## 5. 面试速记

**GSPO 改了什么？** 不再让每个 token 单独决定重要性比率，而是用回答整体的长度归一化 sequence ratio 做策略更新权重。

**为什么有帮助？** 奖励通常给整段回答；sequence-level 比率更贴近奖励粒度，也能减少长序列 token 比率的噪声。

## 参考资料

Qwen Team. *Group Sequence Policy Optimization*, 2025. 使用时应以具体实现的 ratio、KL 与长度归一化定义为准。

