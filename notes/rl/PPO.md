# PPO 学习笔记

> PPO 全称 Proximal Policy Optimization，近端策略优化，RLHF 第三阶段的核心强化学习算法，用来把 SFT 模型对齐人类偏好。
>
> “近端” 含义：策略每次只能小步更新，不能和旧策略差太远，防止训练崩盘。

PPO 是 Actor‑Critic 架构的策略梯度算法，核心是用 clip 截断约束策略更新幅度，解决传统策略梯度更新步长不好控制、容易训崩的问题；在 RLHF 中，用奖励模型打分作为 reward，让大模型生成更符合人类偏好的回答，同时通过约束避免模型乱生成、遗忘原有能力。

## PPO训练

PPO 训练中通常包含四个模型：Actor（当前策略模型）、Old Actor（旧策略模型，用于计算重要性采样比例）、Reference（参考模型，用于计算 KL 散度防止模型退化）和 Critic（价值模型，用于评估状态价值）。

这四个模型通常分为两组：**“正在训练的模型”** 和 **“冻结参数的模型”**。

### **1. Actor Model**（策略模型）

**状态： 可训练** (Trainable)

**来源：** 初始化自 SFT（Supervised Fine-Tuning）后的模型。

**作用：**这是我们最终想要得到的模型。它负责根据输入的 Prompt 生成回答（Action）。在训练过程中，它的参数会不断更新，目的是让生成的回答获得更高的奖励分数。

### **2. Critic Model / Value Model**

**状态： 可训练** (Trainable)

**来源：** 通常初始化自 Reward Model 或 SFT 模型（将最后的输出层改为标量回归头）。

**作用：**它是一个“价值函数”估计器（Value Function）。它不生成文本，而是接收当前的输入（Prompt + Actor 生成的部分回答），预估当前状态未来能获得多少总收益（Value）。

**核心功能：** 它的预测值用于计算**优势函数（Advantage）**，告诉 Actor 这一步走得是“好于预期”还是“差于预期”，从而指导 Actor 的梯度更新方向。

### **3. Reward Model**（奖励模型）

**状态： 冻结** (Frozen)

**来源：** 在 RLHF 第二阶段，使用成对的人类偏好数据（Ranker）训练出来的模型。

**作用：**它是“考官”或“裁判”。当 Actor 生成一句完整的回答后，Reward Model 会给这个回答打一个分数（ScalarScore）。这个分数反映了回答符合人类偏好的程度。

### **4. Reference Model**（参考模型）

**状态： 冻结** (Frozen)

**来源：** Actor Model 在开始 PPO 训练之前的完全拷贝（即 SFT 模型）。

**作用：**

它是“锚点”。**防止模型崩坏（Reward Hacking）**： 如果完全由 Reward Model 指挥，Actor 可能会为了高分输出乱码或钻空子。Reference Model 用来计算 **KL** **散度（**KL Divergence）。我们希望 Actor 在优化的同时，不要偏离原始 SFT 模型太远，保持语言的流畅性和基本能力。

# PPO训练举例

![PPO框架图](../notes_img/PPO框架图.png)

> **背景：** 我们现在要用 PPO 对齐文生视频大模型，让生成的视频更加符合人类偏好：**画面稳定、物体不形变、符合 Prompt 语义、没有闪烁和崩坏**。
>
> **固定示例 Prompt：**
>
> ```
> q = "一只橘猫在草地上缓慢追逐蝴蝶
> ```

| 图中符号            | 对应含义                                          | 本例角色                                                     |
| ------------------- | ------------------------------------------------- | ------------------------------------------------------------ |
| q                   | Text Prompt（文本提示词）                         | `一只橘猫在草地上缓慢追逐蝴蝶`                               |
| **Policy Model**    | 待优化的文生视频模型，即 SFT 后的视频生成模型     | 不断迭代优化的视频生成主干模型，目标是生成更好的视频         |
| o                   | Policy 输出的完整视频，即逐帧 latent / 像素帧序列 | Policy 输出一段 5 秒视频：橘猫追蝴蝶，但可能存在抖动、猫脸变形等问题 |
| **Reference Model** | SFT 原始基线视频模型，不参与训练                  | 训练前未经 PPO 优化的原始模型，用于计算 KL 散度，防止 Policy 学歪 |
| **Reward Model**    | 视频奖励模型，对生成视频进行人类偏好打分          | 根据物体一致性、帧间稳定性、Prompt 对齐度等指标给视频评分    |
| **Value Model**     | 视频价值评估网络                                  | 预测当前视频状态未来能够获得多少总奖励                       |
| `⊕`                 | 奖励融合                                          | 将 Reward Model 的正向奖励与 KL 惩罚结合起来                 |
| r                   | 时序奖励                                          | 视频生成过程中每个时间步对应的奖励                           |
| v                   | Value Model 输出的状态价值                        | 预测当前视频状态未来能够获得的累计回报                       |
| **GAE**             | Generalized Advantage Estimation，广义优势估计    | 根据奖励 r 和价值 v 计算每个时间步的优势 A                   |
| A                   | Advantage，优势函数                               | 衡量当前生成行为相对于预期水平到底是更好还是更差             |

------

## 步骤

## Step 1：输入 Prompt，Policy 生成视频 

![image-20260819150949821](C:\Users\ASUS\AppData\Roaming\Typora\typora-user-images\image-20260819150949821.png)

> **视频虽然“看起来像” Prompt 描述的内容，但还没有很好地符合人类偏好。**

------

# Step 2：生成的视频 o 并行送入 3 个模型进行评估

生成视频 o 后，它会被送入三个不同的模块：

1. **Reference Model**
2. **Reward Model**
3. **Value Model**

需要特别注意：

> Reference Model 和 Reward Model 是**冻结的**；
>
> Value Model 和 Policy Model 是**可训练的**。

------

## 2.1 Reference Model：负责计算 KL 约束

Reference Model 是训练前的原始 SFT 视频模型。

它不负责判断：

> “这个视频好不好？”

而是负责回答：

> “现在的 Policy 和原来的模型相比，偏离了多少？”

核心是计算：

$$
\mathrm{KL}
\left(
\pi_{\text{policy}}
\parallel
\pi_{\text{ref}}
\right)
$$

其中：

- \pi_{\text{policy}}：当前正在训练的视频生成 Policy；
- \pi_{\text{ref}}：冻结的原始 SFT 视频模型。

### 为什么需要 Reference Model？

因为如果完全只追求 Reward Model 的高分，Policy 可能会出现**奖励黑客（Reward Hacking）**。

例如：

```text
Policy：
“怎样才能让 Reward Model 给我最高分？”
↓
发现某种奇怪的视频模式能够骗过 Reward Model
↓
开始大量生成这种视频
↓
Reward 很高
↓
但视频已经偏离原始模型能力和 Prompt 语义
```

Reference Model + KL 惩罚的作用就是：

> **允许模型变好，但不能一下子偏离原始模型太远。**

可以把它理解成一个“安全护栏”。

------

## 2.2 Reward Model：负责判断视频“好不好”

Reward Model 是提前利用人类偏好数据训练好的视频评分模型。

它可以综合评价：

- Prompt 与视频语义是否一致；
- 猫的身份是否保持一致；
- 物体是否发生形变；
- 视频是否稳定；
- 是否存在闪烁；
- 动作是否连贯；
- 镜头是否自然；
- 整体视觉质量是否符合人类偏好。

例如：

### 当前视频比较差

```text
橘猫脸部变形
+ 蝴蝶突然消失
+ 草地闪烁
+ 镜头抖动
```

Reward Model 可能给：

```text
r_RM = +2.0
```

而如果生成的视频：

```text
橘猫从头到尾外观一致
+ 蝴蝶持续存在
+ 动作自然
+ 镜头稳定
+ 完全符合 Prompt
```

Reward Model 可能给：

```text
r_RM = +8.5
```

因此：

> **Reward Model 负责提供“人类喜欢什么”的训练信号。**

------

## 2.3 Value Model：负责预测“未来能拿多少分”

Value Model，也叫 Critic。

它不是直接生成视频，也不是直接评价视频最终好不好。

它主要负责预测：

> **从当前状态继续生成下去，未来大概能够获得多少累计奖励？**

可以理解为：

```text
Policy：
“我要怎么生成视频？”

Value：
“按照现在这个情况，继续生成下去大概能拿多少分？”
```

例如：

```text
当前视频状态：
橘猫已经稳定跑了 2 秒
↓
Value Model
↓
预测未来累计回报 ≈ 6.8
```

Value Model 的作用主要是给 PPO / GAE 提供一个**基线（baseline）**，帮助降低策略梯度估计的方差。

------

# Step 3：融合 Reward 和 KL，得到最终奖励 r

Reward Model 给出的是正向奖励。

Reference Model 则产生 KL 惩罚。

因此最终的强化学习奖励可以抽象表示为：

# $$ r_t

## r_{\text{RM},t}

\beta
\cdot
\mathrm{KL}_t
$$

其中：

- r_{\text{RM},t}：Reward Model 在时间步 t 给出的奖励；
- \mathrm{KL}_t：Policy 与 Reference Model 的偏离程度；
- \beta：KL 惩罚系数；
- r_t：最终用于 PPO 优化的奖励。

图中的：

```text
⊕
```

本质上就是在做这种奖励融合：

```text
Reward Model 正向奖励
        +
KL 惩罚（负奖励）
        ↓
最终 RL Reward
```

### 举个具体例子

假设：

```text
Reward Model：
+2.0

KL 惩罚：
-1.2
```

那么：

$$
r = 2.0 - 1.2 = 0.8
$$

也就是说：

> 虽然当前视频从人类偏好角度看有一定价值，但由于 Policy 已经明显偏离 Reference Model，所以最终奖励被 KL 惩罚压低。

### KL 的核心作用

一句话：

> **让模型在“变好”和“别学歪”之间保持平衡。**

------

# Step 4：GAE 接收 r 和 v，计算 Advantage A

得到奖励序列之后，需要判断：

> “视频中的哪些生成行为值得鼓励？哪些应该被抑制？”

这时候就需要 **GAE（Generalized Advantage Estimation）**。

GAE 接收：

```text
奖励序列：
r₁, r₂, r₃, ..., rₜ

Value：
v₁, v₂, v₃, ..., vₜ
```

然后计算：

```text
A₁, A₂, A₃, ..., Aₜ
```

也就是每个时间步的 Advantage。

------

## 什么是 Advantage？

可以简单理解成：

> **当前这个行为到底比“正常预期”好多少？**

经典形式可以写成：

# $$ A_t

## Q(s_t,a_t)

V(s_t)
$$

其中：

- Q(s_t,a_t)：执行当前动作后预期能获得的回报；
- V(s_t)：不考虑具体动作时，这个状态通常能获得的回报。

因此：

### A_t > 0

说明：

> 当前生成行为比预期好。

例如：

```text
这一帧：
橘猫脸部稳定
+ 身体比例正常
+ 运动轨迹连续
```

那么：

```text
A_t > 0
```

PPO 会倾向于：

> **增加类似生成行为出现的概率。**

------

### A_t < 0

说明：

> 当前生成行为比预期差。

例如：

```text
这一帧：
猫脸突然变形
+ 蝴蝶消失
+ 画面出现闪烁
```

那么：

```text
A_t < 0
```

PPO 会倾向于：

> **降低类似生成行为出现的概率。**

------

# 为什么视频生成尤其需要 GAE？

因为视频是一个很长的序列。

例如：

```text
5 秒视频
×
24 FPS
=
120 帧
```

甚至实际训练中可能涉及更长的视频序列和 latent token 序列。

如果只使用最终总奖励：

```text
整段视频
↓
最终得分 = 8.5
```

模型很难知道：

> 到底是第 12 帧的问题，还是第 57 帧的问题？

例如：

```text
Frame 1   正常
Frame 2   正常
...
Frame 50  正常
Frame 51  猫脸突然变形
Frame 52  变形继续
...
Frame 120 正常
```

最终只给：

```text
Video Reward = 2.0
```

这个训练信号非常粗。

GAE 的作用就是：

> **利用 Reward + Value，将长期回报转化成更细粒度的 Advantage 信号。**

从而帮助 PPO 判断：

```text
哪些生成行为值得增加
哪些生成行为值得减少
```

------

# Step 5：利用 Advantage A 进行 PPO 反向更新

计算出 Advantage 之后，就进入 PPO 的核心优化阶段。

这里最重要的是：

> **只更新黄色的可训练模型。**

也就是：

```text
Policy Model
Value Model
```

而蓝色模型保持冻结：

```text
Reference Model  → 冻结
Reward Model     → 冻结
```

------

## 5.1 更新 Policy Model（Actor）

Policy Model 是真正负责生成视频的模型。

PPO 根据 Advantage 调整 Policy：

### 如果 A_t > 0

说明：

```text
这个生成行为很好
```

于是：

```text
提高类似行为的生成概率
```

例如：

```text
猫脸稳定
↓
A > 0
↓
鼓励类似生成轨迹
```

### 如果 A_t < 0

说明：

```text
这个生成行为很差
```

于是：

```text
降低类似行为的生成概率
```

例如：

```text
猫脸变形
↓
A < 0
↓
抑制类似生成轨迹
```

------

## 5.2 为什么 PPO 还需要 Clip？

PPO 最核心的思想之一就是：

> **不要让一次更新把模型改得太狠。**

策略更新通常会关注新旧 Policy 的概率比：

# $$ r_t(\theta)

\frac{
\pi_\theta(a_t|s_t)
}{
\pi_{\theta_{\text{old}}}(a_t|s_t)
}
$$

然后使用 Clipped Objective 限制更新幅度：

# $$ L^{CLIP}

\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)
\right]
$$

直观理解：

```text
Advantage：
“这个行为应该多鼓励一点！”

PPO Clip：
“可以鼓励，但别一下子改太多。”
```

对于视频生成模型尤其重要。

否则可能出现：

```text
一次更新过猛
↓
Policy 大幅改变
↓
视频生成分布崩掉
↓
画质下降 / 时序不稳定 / 模型退化
```

所以 PPO Clip 相当于给 Policy 更新加了一道保险。

------

# Step 6：同时更新 Value Model（Critic）

除了 Policy，Value Model 也需要更新。

它的目标是：

> **让预测出来的 v 越来越接近真实回报。**

例如最开始：

```text
Value Model 预测：
v = 3.0

实际回报：
G = 7.0
```

说明 Value Model 预测得很差。

经过训练后：

```text
Value Model 预测：
v = 6.7

实际回报：
G = 7.0
```

预测越来越准确。

这样下一轮 GAE 就能得到更准确的 Advantage：

```text
Value 更准确
↓
Advantage 更准确
↓
Policy 更新更准确
↓
视频质量越来越好
```

------

# 三、整个 PPO 视频对齐流程串起来

把整个过程压缩成一条链：

```text
Prompt q
   │
   ▼
Policy Model
（可训练）
   │
   │ 生成
   ▼
视频 o
   │
   ├──────────────────┐
   │                  │
   ▼                  ▼
Reward Model      Reference Model
（冻结）           （冻结）
   │                  │
   │ Reward           │ KL
   ▼                  ▼
   └───────┬──────────┘
           │
           ▼
      奖励融合
    Reward - β·KL
           │
           ▼
      最终奖励 r
           │
           │
           ▼
      GAE + Value
           │
           ▼
      Advantage A
           │
           ▼
     PPO Clip Objective
           │
      ┌────┴────┐
      ▼         ▼
   Policy     Value
   更新        更新
      │
      └──────┬──────┘
             │
             ▼
       新一轮视频生成
             │
             ▼
          重复训练
```

------

# 四、这一架构解决了视频生成的哪些核心痛点？

## 1. 只使用 Reward Model，容易出现 Reward Hacking

如果没有 Reference Model + KL 约束：

```text
Policy
↓
疯狂寻找 Reward Model 的漏洞
↓
找到某种“投机取巧”的视频分布
↓
Reward 很高
↓
但视频质量/语义已经崩坏
```

例如：

```text
Prompt：
“一只橘猫在草地上缓慢追逐蝴蝶”

Reward Model：
觉得某种简单、重复、稳定的视觉模式很好

Policy：
开始大量生成这种模式

结果：
Reward ↑
但 Prompt 对齐度 ↓
```

Reference Model 的 KL 约束就是为了限制：

> **Policy 不要为了追求 Reward 而无限偏离原始 SFT 模型。**

------

# 2. 视频是长序列，Reward 通常稀疏且噪声大

一段视频可能有几十、几百甚至更多时间步。

如果最终只有一个视频级 Reward：

```text
整段视频
↓
Reward = 8.5
```

那么训练信号非常粗。

GAE 可以把长期回报转换成更细粒度的 Advantage：

```text
视频整体质量
       ↓
长期回报
       ↓
GAE
       ↓
A₁, A₂, A₃, ..., Aₜ
```

从而帮助模型学习：

> 哪些时间步/生成行为应该被强化，哪些应该被抑制。

------

# 3. Policy 和 Value 分工，提高训练稳定性

两者的职责不同：

### Policy

负责：

> **“怎么生成视频？”**

也就是学习生成策略。

### Value

负责：

> **“现在这个状态未来大概能获得多少奖励？”**

也就是估计长期回报。

二者结合：

```text
Policy
负责做决策
   +
Value
负责提供基线
   ↓
GAE
   ↓
Advantage
   ↓
PPO
```

这样可以降低策略梯度估计的方差，使训练更加稳定。

------

# 五、传统游戏 PPO vs 视频 RLHF PPO

| 对比项          | 传统游戏 PPO     | 文生视频 RLHF PPO                            |
| --------------- | ---------------- | -------------------------------------------- |
| 输入            | 游戏状态         | Text Prompt + 当前生成状态                   |
| Agent           | 游戏 Agent       | 视频生成 Policy                              |
| Action          | 游戏动作         | 视频生成过程中的 token / latent / 去噪决策等 |
| Environment     | 真实游戏环境     | 通常没有真实环境                             |
| Reward          | 游戏环境直接返回 | Reward Model 预测人类偏好                    |
| Reference Model | 通常没有         | 有，用于 KL 约束                             |
| Reward Model    | 通常没有         | 有，用于模拟人类评价                         |
| Value Model     | 有               | 有                                           |
| GAE             | 有               | 有                                           |
| PPO Clip        | 有               | 有                                           |
| 优化目标        | 游戏累积回报     | 视频质量 + 人类偏好 + Prompt 对齐            |

因此可以把视频 RLHF PPO 理解为：

> **把“真实游戏环境”替换成“生成模型 + Reward Model”，再增加 Reference Model 提供 KL 约束。**

------

# 六、一个非常直观的“橘猫追蝴蝶”训练过程

假设第一轮：

```text
Prompt：
一只橘猫在草地上缓慢追逐蝴蝶
```

Policy 生成：

```text
猫脸变形
蝴蝶消失
草地闪烁
镜头抖动
```

Reward：

```text
RM = 2.0
KL Penalty = -1.2
Final Reward = 0.8
```

于是 GAE 发现：

```text
猫脸变形 → A < 0
蝴蝶消失 → A < 0
画面稳定 → A > 0
物体一致 → A > 0
```

然后 PPO 更新：

```text
减少：
“猫脸突然变形”的生成倾向

减少：
“蝴蝶突然消失”的生成倾向

增加：
“猫保持稳定”的生成倾向

增加：
“运动连续”的生成倾向
```

经过很多轮训练：

### 第 1 轮

```text
🐈 猫脸变化明显
🦋 蝴蝶偶尔消失
📹 镜头抖动
```

### 第 100 轮

```text
🐈 猫基本保持一致
🦋 蝴蝶持续存在
🌱 草地稳定
📹 镜头更加平滑
```

### 第 N 轮

```text
🐈 橘猫身份稳定
🦋 蝴蝶运动连贯
🌱 草地纹理稳定
🎥 镜头平滑
📝 Prompt 语义高度符合
```

这就是 PPO 对齐最终希望达到的效果：

> **让 Policy 学会更倾向于生成“人类喜欢”的视频。**

------

# 七、一个重要的理解：PPO 并不是直接“修改某一帧图片”

这里需要特别注意一个容易产生误解的地方。

在视频生成模型中，Policy 往往不是简单地：

```text
Frame 1 → Frame 2 → Frame 3
```

这样逐像素生成。

以现代 Diffusion / Transformer 类视频生成模型为例，实际训练和 RL 建模时，Action / State 的定义可能对应：

- Video latent；
- Diffusion timestep；
- Denoising trajectory；
- Transformer token；
- latent token sequence；
- 某个生成阶段的概率分布；
- 或者更高层级的视频生成决策。

因此：

> **“逐帧奖励”是为了帮助理解 PPO 的时序信用分配，不代表实际工程中一定严格按照像素帧逐帧执行 PPO。**

实际的 RL 建模粒度取决于具体的视频生成架构和 PPO 实现。

------

# 八、最终把整张图记成 6 句话

可以把整个视频 RLHF-PPO 流程记成：

### ① Policy：先生成

```text
Prompt
↓
Policy
↓
Video
```

### ② Reward Model：判断人类喜不喜欢

```text
Video
↓
Reward Model
↓
Human Preference Reward
```

### ③ Reference Model：防止模型学歪

```text
Policy vs Reference
↓
KL
↓
Penalty
```

### ④ Value Model：预测未来能拿多少分

```text
Current State
↓
Value
↓
Expected Return
```

### ⑤ GAE：计算“这个行为到底好不好”

```text
Reward + Value
↓
GAE
↓
Advantage A
```

### ⑥ PPO：根据 Advantage 更新模型

```text
Advantage
↓
PPO Clip
↓
更新 Policy + Value
↓
生成更好的视频
```

------

# 九、一句话总结

> **输入文本 Prompt 后，待优化的视频 Policy 模型生成视频；生成视频经过冻结的 Reward Model 获得人类偏好奖励，同时与冻结的 Reference Model 比较得到 KL 约束，再结合 Value Model 的价值估计，通过 GAE 计算 Advantage；最后利用 Advantage 和 PPO Clip 目标更新 Policy 与 Value，使模型逐渐减少视频中的形变、闪烁、抖动和语义偏差，同时保持原始模型的生成能力，最终生成更加稳定、连贯且符合人类偏好的视频。**

------

## 十、最核心的一张“脑图”

```text
                         Prompt q
                            │
                            ▼
                  ┌──────────────────┐
                  │   Policy Model   │
                  │   Actor / 可训练  │
                  └────────┬─────────┘
                           │
                           │ 生成
                           ▼
                    Video / Latent o
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
       Reference RM      Reward       Value
         Model           Model        Model
        （冻结）         （冻结）      （可训练）
              │            │            │
              │            │            │
              ▼            ▼            ▼
             KL          Reward         V
              │            │            │
              └──────┬─────┘            │
                     ▼                  │
              Reward - β·KL             │
                     │                  │
                     ▼                  │
                     r ─────────────────┘
                     │
                     ▼
                    GAE
                     │
                     ▼
              Advantage A
                     │
                     ▼
               PPO Clip Loss
                     │
              ┌──────┴──────┐
              ▼             ▼
          Policy 更新     Value 更新
              │             │
              └──────┬──────┘
                     │
                     ▼
                新的 Policy
                     │
                     ▼
              生成更好的视频
                     │
                     └──────→ 下一轮训练
```

> **一句最简单的记忆方式：**
>
> **Policy 负责“生成”，Reward Model 负责“打分”，Reference Model 负责“拉住别跑偏”，Value Model 负责“预测未来得分”，GAE 负责“算好坏”，PPO 负责“根据好坏调整 Policy”。**

