# DPO 学习笔记

> DPO（Direct Preference Optimization）直接利用偏好数据训练 LLM：提高 chosen 回答的概率，降低 rejected 回答的概率，不显式训练 Reward Model，也不需要在线 RL rollout。

## 1. 数据形式

一条偏好数据为：

~~~text
prompt x
chosen response yw
rejected response yl
~~~

目标不是“chosen 的概率绝对最大”，而是让 chosen 相对 rejected 更符合人类偏好，同时不要偏离 reference policy 太远。

## 2. 核心目标

\[
\mathcal L_{\mathrm{DPO}}=
-\log\sigma
\left(
\beta
\left[
\log\frac{\pi_\theta(y_w\mid x)}
{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}
{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]
\right).
\]

- πθ：待训练策略；
- πref：冻结参考模型，通常是 SFT 模型；
- yw：chosen response；
- yl：rejected response；
- β：偏好强度或 KL 正则强度；
- σ：sigmoid。

括号内越大，表示新策略相对 reference 更偏向 chosen 而非 rejected，loss 越小。

## 3. 为什么说它绕开 Reward Model

传统 RLHF 常见链路是：

~~~text
preference data -> Reward Model -> PPO online optimization
~~~

DPO 将偏好建模与策略优化合并为一个分类式目标：

~~~text
preference pair -> DPO loss -> update policy
~~~

它不是没有奖励思想，而是把隐式 reward 写进了新旧策略 log probability 的差中。

## 4. 一个直觉例子

对同一 prompt，若训练前 chosen 与 rejected 的 log probability 差不大，DPO 会增加 chosen 的 token log probability，并降低 rejected 的 token log probability。若 chosen 已明显更优，sigmoid 饱和，梯度会变小。

## 5. 优缺点

| 优点 | 局限 |
| ---- | ---- |
| 简单稳定，不需 Critic | 依赖离线偏好数据质量 |
| 不需在线 rollout | 难直接优化可验证环境回报 |
| 训练成本通常低于 PPO | 不能天然探索新的高奖励解 |

## 6. 面试速记

**DPO 和 SFT 的区别？** SFT 只模仿 chosen；DPO 同时利用 chosen 与 rejected 的相对信息。

**DPO 和 PPO 的区别？** DPO 是 offline preference optimization；PPO 是基于在线采样奖励的 policy optimization。

## 参考资料

Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, 2023.

