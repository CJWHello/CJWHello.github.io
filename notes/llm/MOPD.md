---
title: "MOPD 学习笔记"
cover: "./assets/images/project-dashboard.svg"
excerpt: "多教师在线策略蒸馏：用多个领域 RL Teacher 合并能力，面向 LLM 后训练的面试回答版。"
tags: ["LLM", "MOPD", "OPD", "Post-training", "蒸馏"]
type: "Note"
---

# MOPD 学习笔记

> MOPD（Multi-Teacher On-Policy Distillation）一句话概括：**让 Student 在自己的生成轨迹上，同时向多个领域 Teacher 学习，把多种专项能力合进一个模型。**

面试回答可以这样开场：

> MOPD 是 LLM 后训练阶段的一种多能力融合方法。它先分别训练数学、代码、工具调用等领域 Teacher，再让 Student 自己 rollout，Teacher 对 Student 的每个 token 给出分布监督，最后用 KL 类损失把多个 Teacher 的能力蒸馏进 Student。核心价值是减少离线蒸馏的分布偏移，同时缓解多任务 RL 的能力冲突。

---

# 1. 为什么需要 MOPD

多能力后训练常见问题：

| 方法 | 问题 |
| ---- | ---- |
| 多任务混合 RL | 不同任务 reward 冲突，训练互相干扰 |
| 顺序 RL | 后学任务可能覆盖先学能力 |
| Off-policy SFT / KD | 数据来自 Teacher，Student 推理时分布不一致 |
| 参数合并 | 简单但不可控，能力融合不稳定 |

MOPD 的目标：

- 每个领域单独训强 Teacher。
- Student 统一继承多个 Teacher 的能力。
- 用 Student 自己的输出分布训练，降低 exposure bias。
- 用 token-level 监督替代稀疏 reward，训练信号更密。

---

# 2. 核心流程

```
共享 SFT 底座
  → 按领域训练多个 RL Teacher
  → Student 按 prompt 自己生成回答
  → 选择对应领域 Teacher 打分
  → 计算 token-level KL / logprob gap
  → 更新 Student
```

关键点：

- **Teacher 是专项强模型**：如 Math Teacher、Code Teacher、Tool Teacher。
- **Student rollout 是 on-policy**：训练样本来自 Student 当前策略。
- **Teacher 提供 dense supervision**：不是只给最终 reward，而是每个 token 都给学习信号。
- **Prompt routing**：根据样本领域选择对应 Teacher。

---

# 3. On-policy 是什么

普通蒸馏：

\[
y\sim \pi_T(\cdot|x)
\]

Student 学 Teacher 生成的数据。

MOPD：

\[
y\sim \pi_S(\cdot|x)
\]

Student 先自己生成，再让 Teacher 评价 Student 生成轨迹上的 token。

面试重点：

> On-policy 的意义是让训练分布贴近 Student 推理时真实会遇到的分布，避免 Student 一旦偏离 Teacher 轨迹就不知道怎么纠正。

---

# 4. 蒸馏目标

对 Student 生成序列 \(y=(y_1,\dots,y_T)\)，Teacher 和 Student 都计算每个 token 的 logprob：

\[
\log \pi_T(y_t|x,y_{<t}),\quad
\log \pi_S(y_t|x,y_{<t})
\]

常见优化方向是缩小两者差距：

\[
L_{MOPD}
=
\sum_t
D_{KL}\big(
\pi_S(\cdot|s_t)
\|
\pi_T(\cdot|s_t)
\big)
\]

也可以理解为让 Student 在自己的状态 \(s_t=(x,y_{<t})\) 上接近 Teacher。

在 GRPO 风格实现里，可把 Teacher-Student logprob gap 当成 token 级优势：

\[
\hat A_t=
\mathrm{sg}\left[
\log\pi_T(y_t|s_t)
-
\log\pi_S(y_t|s_t)
\right]
\]

如果 Teacher 对某个 token 概率更高，Student 就被鼓励提高该 token 概率；反之则降低。

---

# 5. 多 Teacher 怎么融合

最常见做法是按 prompt 领域路由：

| Prompt 类型 | Teacher |
| ----------- | ------- |
| 数学推理 | Math Teacher |
| 代码生成 | Code Teacher |
| 工具调用 | Tool Teacher |
| 通用对话 | General Teacher |

训练时每条样本只用最匹配的 Teacher，避免多个 Teacher 对同一问题给出冲突信号。

更复杂的做法：

- 按领域权重混合多个 Teacher。
- 用 router 判断 Teacher 选择。
- 对冲突样本降权或过滤。
- 保留少量通用 SFT / RL loss 防止风格漂移。

---

# 6. MOPD vs OPD

| 维度 | OPD | MOPD |
| ---- | --- | ---- |
| Teacher 数量 | 单个 Teacher | 多个领域 Teacher |
| 目标 | 继承一个策略 | 融合多种能力 |
| 数据来源 | Student rollout | Student rollout |
| 监督信号 | token-level KL | 分领域 token-level KL |
| 主要挑战 | Teacher 质量 | Teacher 路由与能力冲突 |

一句话区分：

> OPD 解决“怎么高效学一个 Teacher”，MOPD 解决“怎么把多个强 Teacher 合成一个 Student”。

---

# 7. 和多任务 RL 的区别

多任务 RL：

\[
L = \sum_i \lambda_i L_{RL}^{(i)}
\]

问题是不同任务 reward 尺度不一致，梯度方向可能冲突。

MOPD：

\[
L = \sum_i \lambda_i L_{KD}^{(i)}
\]

Teacher 已经在各自领域通过 RL 学好，Student 只需要做能力吸收。

面试表达：

> MOPD 把“能力探索”和“能力整合”解耦。探索阶段交给各领域 Teacher，整合阶段用蒸馏把能力迁移到 Student，因此比直接混合 RL 更稳定、更省试错成本。

---

# 8. 优点与风险

优点：

- 训练信号密集，样本效率高。
- On-policy 数据减少分布偏移。
- 多领域 Teacher 可并行开发。
- 比参数合并更可控，比混合 RL 更稳定。

风险：

- Teacher 质量决定上限。
- 路由错误会给错监督。
- Teacher 之间风格或策略冲突。
- Student 容量不足时会出现能力压缩损失。

---

# 9. 面试速答模板

如果被问 “MOPD 是什么”：

> MOPD 是多教师在线策略蒸馏。它把多个经过 RL 强化的领域 Teacher，比如数学、代码、工具调用 Teacher，通过 on-policy distillation 蒸馏到一个 Student 里。训练时不是直接学习 Teacher 生成的数据，而是让 Student 自己生成 rollout，再让对应 Teacher 在 Student 的轨迹上给 token-level KL 监督。这样既保留 on-policy 的分布一致性，又比 RL 的稀疏 reward 更高效。

如果被问 “为什么不用多任务 RL”：

> 多任务 RL 容易出现 reward 冲突和能力互相覆盖。MOPD 先让每个 Teacher 在单领域内训强，再做统一蒸馏，相当于把探索和融合拆开，所以稳定性更好。

如果被问 “MOPD 的关键难点”：

> 主要是 Teacher 路由、领域数据配比、Teacher 冲突处理和 Student 容量。如果路由错了，监督信号会偏；如果 Student 太小，多能力融合会丢能力。

---

# 10. 要点速记

- MOPD = **Multi-Teacher + On-Policy + Distillation**。
- Student 自己生成轨迹，Teacher 在该轨迹上给 token 级监督。
- 多个领域 Teacher 负责不同能力，Student 负责统一吸收。
- 核心收益：减少 exposure bias，降低多任务 RL 干扰，提高能力融合稳定性。
- 面试关键词：**多教师、on-policy rollout、token-level KL、能力融合、后训练、Teacher 路由**。
