# GRPO：

> GRPO，也就是 Group Relative Policy Optimization，核心思路是：针对同一个问题，让模型一次生成一组答案，然后通过奖励模型或者规则给这些答案打分，再用**组内相对奖励**来判断哪些答案更好，从而计算优势值。



## GRPO 流程

```mermaid
flowchart LR
  Q[问题 prompt] --> P[当前模型生成 G 份答案]
  P --> R[规则或奖励模型打分]
  R --> A[和同组平均分比较]
  A --> U[更新当前模型的权重]
  U --> P
```

### **Prompt 输入模块**

 给模型一个问题 q。

### **Group Sampling 模块**

 当前策略模型针对同一个 q 生成 G 个回答：$y_1,y_2,…,y_G$

### **Reward 计算模块**

 用 Reward Model  给每个回答打分：$r_1,r_2,…,r_G$

### **Advantage 计算模块**

 在 group 内进行相对比较，通常做标准化：
$$
A_i=\frac{r_i−mean(r)}{std(r)}\\
mean=\frac{1}{N}\sum_{i=1}^Nr_i\\
std标准差= \sqrt{\frac{1}{N}\sum_{i=1}^N(r_i-\bar r)^2}
$$
所以**高于组平均水平的回答，Advantage 为正；低于平均水平的为负**。

GRPO 不使用 PPO 中单独的 Value Model 来估计“这道题本来应该得多少分”。它直接拿**同组答案的平均分**当作临时参照。

例如，同一个问题生成 4 份答案，分数是：

```text
答案 A：1 分
答案 B：0 分
答案 C：1 分
答案 D：0 分
```

平均分为：

$$
\mu = \frac{1+0+1+0}{4}=0.5
$$

比平均分高的答案得到正的学习信号，比平均分低的答案得到负的学习信号：

$$
A_i = \frac{r_i-\mu}{\sigma+\varepsilon}
$$

- $r_i$：第 $i$ 份答案的奖励；
- $\mu$：同组奖励平均值；
- $\sigma$：同组奖励标准差；
- $A_i$：advantage，优势值；
- $\varepsilon$：防止除以 0 的很小数字。

如果只看正负，A、C 的 $A_i>0$，B、D 的 $A_i<0$。这就是“相对好坏”，所以叫 **Group Relative**。

### **Policy Optimization 模块**

 用这个 Advantage 更新策略模型，同时通常加入 **KL 惩罚**，限制新模型不要偏离 reference model 太远。

#### KL约束

Policy 对 response 计算 log probability，Reference Model 对同一个 response 计算 log probability，计算 **KL penalty**，结合 Advantage 计算 GRPO/PPO-style loss，**只更新 Policy，Reference 冻结**

## 三个模型

| 名字 | 做什么 | 是否更新权重 |
|---|---|---|
| Policy model | 生成答案，并且被训练得越来越好 | 更新 |
| Reference model | 作为“原来的自己”，防止模型跑偏太远 | 不更新 |
| Reward model | 给答案打分 | 通常不更新 |



### 一个更直观的数字例子

假设一组奖励为 `[1, 2, 3]`，平均值为 $2$。暂时忽略标准差：

```text
奖励 1：低于平均分，减少它的概率
奖励 2：和平均分一样，基本不调整
奖励 3：高于平均分，提高它的概率
```

注意：GRPO 学到的是“同一组里谁更好”，不是单凭一个绝对分数判断好坏。

## 4. 模型究竟怎样更新权重？

模型生成答案中的每一个 token 都有一个概率。例如模型生成 `2 + 2 = 4`，模型会分别给这些 token 一个概率。训练时希望：

- 整份答案奖励高：提高这些 token 的概率；
- 整份答案奖励低：降低这些 token 的概率。

新旧 policy 的概率比为：

$$
\rho_{i,t}(\theta)=
\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}
{\pi_{\text{old}}(o_{i,t}\mid q,o_{i,<t})}
$$

- $q$：问题；
- $o_{i,t}$：第 $i$ 个答案的第 $t$ 个 token；
- $o_{i,<t}$：它前面的 token；
- $\pi_\theta$：正在训练的新 policy；
- $\pi_{old}$：本轮采样答案时使用的旧 policy。

如果优势 $A_i>0$，希望 $\rho_{i,t}$ 变大；如果 $A_i<0$，希望它变小。但不能让概率一次改变太多，所以使用 PPO 风格的 clipping：

$$
L_{\text{policy}}=
\mathbb{E}\left[
\min\left(
\rho_{i,t}A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i
\right)\right]
$$

这句话可以翻译成：**想变好可以，但每次不要跨太大一步。**

随后通过反向传播计算梯度，再由 Adam 调整 policy 的权重：

```text
loss -> 计算梯度 -> Adam 调整权重 -> policy 变成稍微更会答题的新 policy
```

## 5. KL 惩罚：为什么不能无限追求奖励？

如果只追求 reward，模型可能学会投机：格式看起来对，但语言能力退化，或者输出奇怪内容。因此还要惩罚 policy 和 reference model 的差异：

$$
L = L_{\text{policy}} - \beta L_{\text{KL}}
$$

常见的 token-level KL 估计可以写成：

$$
L_{\text{KL}}\approx
\frac{1}{|o_i|}\sum_t
\left(\log\pi_\theta(o_{i,t})-
\log\pi_{\text{ref}}(o_{i,t})\right)
$$

工程实现中的 KL 估计方式可能不同，但核心思想不变：**奖励学习方向，KL 约束不要偏离原模型太远。**

- $\beta$ 大：更保守，较不容易跑偏，但学习慢；
- $\beta$ 小：更敢学习，但可能不稳定。

## 6. 一轮 GRPO 训练的完整流程

```mermaid
flowchart TD
  Q[一批问题 q] --> OLD[旧 Policy 采样]
  OLD --> O[G 个回答 o1...oG]
  O --> SCORE[Reward / Verifier 打分 r1...rG]
  SCORE --> STAT[计算组内均值和标准差]
  STAT --> ADV[得到每个回答的 Advantage]
  O --> LP[Policy 计算 token log probability]
  O --> REF[Reference 计算 token log probability]
  ADV --> CLIP[PPO clipping 目标]
  LP --> CLIP
  REF --> KL[KL 约束]
  LP --> KL
  CLIP --> LOSS[合成 loss]
  KL --> LOSS
  LOSS --> BACK[反向传播 + Adam]
  BACK --> NEW[更新 Policy 权重]
```

每轮都可以概括为：

```text
采样 -> 打分 -> 组内比较 -> 算 loss -> 反向传播 -> 更新 policy
```

reference model 在“算 KL”时使用，始终冻结。

## 7. GRPO 和 PPO 有什么区别？

| 对比项 | PPO | GRPO |
|---|---|---|
| Advantage 从哪里来 | Value Model / Critic | 同一问题的多份答案的相对奖励 |
| 是否需要 Value Model | 通常需要 | 通常不需要 |
| 采样方式 | 按轨迹估计 | 同一 prompt 采样一组 response |
| 显存 | 需要额外保存 Critic | 少一个 Value Model，通常更省显存 |
| 共同点 | ratio、clipping、KL、策略梯度 | ratio、clipping、KL、策略梯度 |

不要说“GRPO 不需要 reward”：它仍然需要 reward；它主要是不需要单独的 **Value Model**。

## 8. 什么问题适合 GRPO？

GRPO 特别适合有明确检查标准的问题，也就是 RLVR（Reinforcement Learning with Verifiable Rewards）：

- 数学题：答案是否正确；
- 代码题：单元测试是否通过；
- 逻辑题：结论是否正确；
- 格式题：是否符合指定格式。

如果“好答案”很主观，只用简单规则打分就不够，通常需要更可靠的 Reward Model 或人工偏好数据。

## 9. 常见问题与坑

### 为什么一组奖励都一样时学不到东西？

因为大家一样好或一样差，没有相对差异，优势值接近 0，更新信号很弱。

### 组越大越好吗？

不一定。组大一些，平均分更稳定，但同一问题要生成更多答案，显存和生成时间也会上升。

### 高奖励一定代表答案绝对正确吗？

不一定。GRPO 依赖 reward 的质量；如果 verifier 有漏洞，模型可能学会钻漏洞。

### GRPO 会直接修改 reference model 吗？

不会。reference 一般冻结，只用于计算 KL。真正更新的是 policy。

### GRPO 是把高分答案直接做 SFT 吗？

不是。它利用答案概率、advantage 和策略梯度更新概率分布，不只是把答案当普通 SFT 标签。

## 10. 面试速记 Cheat Sheet

```text
GRPO = Group Relative Policy Optimization

同一个 prompt
  -> 采样 G 个回答
  -> reward / verifier 打分
  -> 组内算平均分和标准差
  -> 高于平均分：提高概率
  -> 低于平均分：降低概率
  -> PPO clipping 防止一步走太远
  -> KL(reference) 防止 policy 跑偏
  -> 只更新 policy，不更新 reference
```

一句面试回答：

> GRPO 是一种面向大语言模型的策略优化方法。它对同一个 prompt 采样一组回答，用组内相对奖励代替 PPO 中 Critic 提供的 baseline，从而不需要单独训练 Value Model；随后结合 PPO clipping 和 reference-model KL 约束，通过反向传播更新 policy。

## 参考资料

1. Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024。
2. Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017。
