# OPD 学习笔记

> OPD（Online Policy Distillation，在线策略蒸馏）核心思想是：让一个Student Policy通过模仿一个更优的Teacher Policy或自身历史策略，实现策略能力迁移与性能提升。

知识蒸馏完整执行链路：

```
Teacher输出分布-Student输出分布-KL散度计算距离-蒸馏损失 L_KD-反向传播求梯度-更新Student网络参数-循环迭代收敛
```

OPD（Online Policy Distillation）算法在基础知识蒸馏的基础上，额外融合强化学习环境奖励损失，使模型同时具备Teacher 策略模仿能力、环境交互优化能力、自主探索能力

# 知识蒸馏KD

## 输出动作概率分布

输入同一个状态s，分别送入教师网络和学生网络，得到两个策略输出分布。本示例包含三个动作：

| 动作 | 含义 |
| ---- | ---- |
| A    | 攻击 |
| B    | 防御 |
| C    | 逃跑 |


---


\[
Teacher 输出:P_T=[0.7,0.2,0.1]\\
Student 初始输出:P_S=[0.4,0.4,0.2]
\]

## 基于 KL 散度衡量策略差距

为了衡量 Student 与 Teacher 的策略分布差异，采用 KL 散度。


蒸馏损失：

\[
L_{KD}
=
KL(P_T||P_S)
\]


公式：

\[
L_{KD}
=
\sum_i
P_T(i)
\log
\frac{P_T(i)}
{P_S(i)}
\]


其中：

- \(P_T\)：Teacher 输出概率分布
- \(P_S\)：Student 输出概率分布


KL 散度不是简单概率相减，而是：

> 通过 Teacher 概率作为权重，对两个分布的相对差异进行衡量。


---

## 计算蒸馏损失分量





\[

\]

\[
L_{KD}
=0.7
\times
\log
\left(
\frac{0.7}{0.4}
\right)+0.2
\times
\log
\left(
\frac{0.2}{0.4}
\right)+0.1\times\log(0.5)\\
=0.392-0.139-0.069得到：
\]

\[
\boxed{
L_{KD}=0.184
}
\]


---

0.184 表示当前 Student 策略与 Teacher 策略之间的分布距离。


训练目标：

\[
L_{KD}\rightarrow0
\]


意味着：Student策略越来越接近Teacher策略


---

> 注意：蒸馏损失本身不能直接修改网络参数。真正驱动模型更新的是梯度信号。

## 反向传播

> 计算梯度更新信号

KL 蒸馏损失对 Student logits 的梯度（只需要对Student相关求导）：

\[
\begin{aligned}
L_{\text{KD}}
&=\sum_i P_T(i)\log\frac{P_T(i)}{P_S(i)}
=\sum_i P_T(i)\log P_T(i)-\sum_i P_T(i)\log P_S(i)\\[4pt]
\frac{\partial L_{\text{KD}}}{\partial P_S(i)}
&=-\frac{P_T(i)}{P_S(i)}\\[4pt]
\frac{\partial P_S(i)}{\partial z_S(j)}
&=P_S(i)\big(\delta_{ij}-P_S(j)\big)\\[4pt]
\frac{\partial L_{\text{KD}}}{\partial z_S(j)}
&=\sum_i \frac{\partial L_{\text{KD}}}{\partial P_S(i)}\frac{\partial P_S(i)}{\partial z_S(j)}
=\sum_i \Big(-\frac{P_T(i)}{P_S(i)}\Big)\cdot P_S(i)\big(\delta_{ij}-P_S(j)\big)\\[4pt]
&=-\sum_i P_T(i)\big(\delta_{ij}-P_S(j)\big)
=-\sum_i P_T(i)\delta_{ij}+\sum_i P_T(i)P_S(j)\\[4pt]
&=-P_T(j)+P_S(j)\\[4pt]
\frac{\partial L_{\text{KD}}}{\partial z_S}
&=P_S-P_T
\end{aligned}
\]


代入：

Student：

\[
P_S=[0.4,0.4,0.2]
\]


Teacher：

\[
P_T=[0.7,0.2,0.1]
\]


得到：

\[
\nabla L
=
[0.4-0.7,
0.4-0.2,
0.2-0.1]
\]


最终：

\[
\boxed{
\nabla L=[-0.3,0.2,0.1]
}
\]


---

## 梯度下降更新参数，完成单轮迭代

$$
梯度下降规则，沿负梯度方向更新：\theta
=
\theta-\eta\nabla L
$$


设置学习率：

\[
\eta=0.1
\]


参数更新：

\[
\theta
=
\theta-\eta\nabla L
\]


更新后：

重新输入状态：

\[
s
\]


得到新的 Student 输出：

\[
P_S=[0.55,0.30,0.15]
\]


重新计算 KL：

原始：

\[
L_{KD}=0.184
\]


更新后：

\[
L_{KD}\approx0.05
\]


说明：一次梯度更新后Student已经明显靠近Teacher

---

## 迭代收敛

普通知识蒸馏迭代收敛经过大量训练最终完成策略蒸馏。
\[
KL(P_T||P_S)\rightarrow0
\]


普通 KD只解决学习Teacher策略。但是强化学习还需要：环境奖励、探索能力、长期收益，因此 OPD 增加强化学习损失。


---

# OPD 

## OPD总损失公式


\[
\boxed{
L=L_{RL}+\lambda L_{KD}
}
\]


其中：

| 符号        | 含义         |
| ----------- | ------------ |
| \(L_{RL}\)  | 强化学习损失 |
| \(L_{KD}\)  | 蒸馏损失     |
| \(\lambda\) | 蒸馏权重     |


---

假设：$L_{RL}=0.8,\ L_{KD}=0.2,\ \lambda=0.5$ 总损失： $$L = L_{RL}+\lambda L_{KD}=0.8 + 0.5\times 0.2 = \boxed{0.9}$$ 用总损失 $L$ 反向传播，更新Student网络参数。 

---

