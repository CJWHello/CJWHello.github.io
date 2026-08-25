# 文生图（Text-to-Image，T2I）学习笔记

> 文生图的核心不是“让模型直接画图”，而是学习：给定文本条件 c，如何从随机噪声逐步生成与文本语义一致的图像。

现代 T2I 常采用 Latent Diffusion：先用 VAE 将图像压缩到 latent space，在 latent 上训练 Diffusion denoiser，最后再由 VAE Decoder 恢复图片。

整体流程

<img src="./notes/notes_img/T2I-1.png" style="zoom:50%;" />

| 模块 | 作用 |
| ---- | ---- |
| Text Encoder | 将 prompt 变成条件 embedding |
| VAE | image 与 latent 之间压缩/解码 |
| Denoiser | 预测噪声、推动反向去噪 |
| Scheduler | 定义 timestep、噪声日程和采样更新公式 |

---

## 第一部分：训练

### 训练数据

训练数据是一对图文样本：image x₀ + caption / prompt c

### 文本编码器

> 一般来说，经典文生图模型最常用的就是 CLIP 的文本编码器，尤其是 Stable Diffusion 系列。\

### **图像编码器**

> 扩散模型，主流图像编码器为VAE。作用：图片压缩成latent，用 latent 表示图片的视觉信息，并且将latent还原成图片。

\[
图像先编码为 latent：z_0=E_{\mathrm{VAE}}(x_0).
\]

### **前向加噪**

随机采样 timestep t 和高斯噪声 ε，并得到带噪 latent：
\[
z_t=
\sqrt{\bar\alpha_t}z_0+
\sqrt{1-\bar\alpha_t}\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I).
\]

### 反向去噪

> **Denoiser为去噪网络， 一般为  U-Net / DiT，真正负责“从噪声中生成图像内容”**

接收 zₜ、t 与文本条件 c，预测加入的噪声：
\[
\hat\epsilon=
\epsilon_\theta(z_t,t,c).
\]

最常见 loss：

\[
\mathcal L_{\mathrm{noise}}=
\mathbb E_{z_0,\epsilon,t,c}
\left[
\left\|\epsilon-\epsilon_\theta(z_t,t,c)\right\|_2^2
\right].
\]

训练时并没有从纯噪声完整地跑到图像；每个 batch 只随机选择一个 t，学习该噪声等级上的去噪方向。

#### 文本进入 Denoiser

文本经过 tokenizer 和 Text Encoder：

\[
c=E_{\mathrm{text}}(prompt)
\in\mathbb R^{B\times L\times D}.
\]

其中 B 是 batch size，L 是文本 token 数，D 是文本 hidden size。Denoiser 常通过 Cross-Attention 读取条件：

\[
Q=H W_Q,\qquad
K=cW_K,\qquad
V=cW_V,
\]

\[
\operatorname{CrossAttn}(H,c)=
\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_h}}\right)V.
\]

H 是图像/latent feature，c 是文本 feature。这样每个图像位置可以选择关注不同文字 token，例如“red”“cat”“on grass”。

#### Classifier-Free Guidance 训练

若只训练条件模型，推理时不容易平衡“遵从文本”和“自然多样性”。Classifier-Free Guidance，CFG，在训练时随机丢弃一部分文本条件：

\[
c=
\begin{cases}
\varnothing, & \text{with probability }p_{\mathrm{drop}},\\
E_{\mathrm{text}}(prompt), & \text{otherwise}.
\end{cases}
\]

同一个网络因此学会：

- conditional prediction：有 prompt 时如何去噪；
- unconditional prediction：没有 prompt 时如何去噪。

### 训练流程图

<img src="./notes/notes_img/T2I-2.png" style="zoom:50%;" />

> 训练中真正更新什么?

常见设置中：

- VAE 通常冻结；
- Text Encoder 可能冻结，也可能端到端微调；
- Denoiser 是主要训练对象；
- 若使用 LoRA，只更新 Denoiser 或 Text Encoder 上的低秩参数。

训练数据质量至关重要。图片与 caption 不匹配、caption 太短、审美偏差和版权数据偏差都会直接影响生成结果。

---

## 第二部分：推理

### 文本输入与文本编码

文生图推理首先从用户输入的 text prompt 开始。例如：一只金毛犬在夕阳下的草地上奔跑，首先经过 Tokenizer，将文本转换成 token：
$$
P \rightarrow [token_1, token_2,\cdots,token_n]
$$
然后送入 Text Encoder得到文本 embedding：
$$
c = E_{\mathrm{text}}(P)
$$
这个 embedding 不直接生成图像，而是作为 **condition（条件信息）**提供给后面的 Denoiser。

因此：
$$
\boxed{
\text{Prompt}
\rightarrow
\text{Tokenizer}
\rightarrow
\text{Text Encoder}
\rightarrow
c
}
$$
其中：

- $P$：文本 Prompt；
- $E_{\mathrm{text}}$：文本编码器；
- $c$：文本条件 embedding。

------

### 从随机噪声开始

推理阶段没有真实图像，模型首先直接采样一个纯高斯随机噪声：$$
z_T\sim\mathcal N(0,I)
$$，这个 $z_T$ 就是生成过程的起点。随后从较大的时间步 $T$ 开始，不断进行反向去噪：
$$
z_T
\rightarrow
z_{T-1}
\rightarrow
\cdots
\rightarrow
z_1
\rightarrow
z_0
$$
与训练阶段不同，推理阶段不是从真实图片得到 $z_0$，而是试图从随机噪声逐步恢复出一个符合文本条件的 latent。

### Denoiser 根据文本预测噪声

在每一个时间步 $t$，Denoiser 接收：

- 当前 noisy latent：$z_t$
- 当前 timestep：$t$
- 文本条件：$c$

并预测当前 latent 中应该去除的噪声：$$\hat\epsilon=\epsilon_\theta(z_t,t,c)$$

因此，文生图中的 Denoiser 与普通 DDPM Denoiser 的一个重要区别是：
$$
\epsilon_\theta(z_t,t)
\quad\rightarrow\quad
\epsilon_\theta(z_t,t,c)
$$
也就是说，文本条件 $c$ 会影响 Denoiser 的噪声预测。在 Stable Diffusion 一类模型中，文本条件通常通过 Cross-Attention 等机制注入 Denoiser。

可以理解为：

> Denoiser 根据“当前 latent 是什么状态 + 当前是第几步 + 用户想生成什么”，判断当前应该往哪个方向去噪。

------

### CFG 如何让图片更遵从文本

实际文生图推理中，经常使用 **Classifier-Free Guidance（CFG）** 来增强文本控制能力。对于同一个 $z_t$，Denoiser 通常进行两次预测。

##### 无条件预测

不提供文本条件：$$ \hat\epsilon_{\mathrm{uncond}}=\epsilon_\theta(z_t,t,\varnothing)$$,其中 $\varnothing$ 表示空文本条件。它可以理解为：如果没有具体 Prompt，模型认为当前 latent 应该往什么方向去噪？

##### 有条件预测

提供文本条件：$$ \hat\epsilon_{\mathrm{cond}}\epsilon_\theta(z_t,t,c)
$$,它表示根据当前 Prompt，模型认为应该往什么方向去噪？

##### CFG 组合

然后将两次预测组合：
$$
 \boxed{ \hat\epsilon_{\mathrm{cfg}}\hat\epsilon_{\mathrm{uncond}} + s \left(\hat\epsilon_{\mathrm{cond}}

\hat\epsilon_{\mathrm{uncond}}
\right)
}
\
$$
其中 $s$ 是 **guidance scale**。

可以把：
$$
\hat\epsilon_{\mathrm{cond}}
\hat\epsilon_{\mathrm{uncond}}
$$
理解为：

> 文本 Prompt 相对于“无条件生成”所带来的方向。

而 $s$ 决定这个文本方向被放大的程度。

| Guidance Scale | 常见表现                                    |
| -------------- | ------------------------------------------- |
| 太低           | 图片自然，但可能不够遵从 Prompt             |
| 适中           | 文本一致性与自然度较平衡                    |
| 太高           | 更听 Prompt，但可能过饱和、失真，多样性下降 |

因此，CFG 的作用不是重新训练模型，而是在推理时**重新组合 Denoiser 的两次噪声预测**，从而增强文本条件的影响。

------

### Scheduler 根据噪声预测更新 latent

> Scheduler 做什么

Scheduler 并不是负责理解文本，也不是负责预测噪声。

它的核心任务是：

> **根据当前 timestep、噪声预测和采样算法，把 $z_t$ 更新成 $z_{t-1}$。**

不同 Scheduler 的主要区别包括：

- 使用多少个 inference steps；
- 每一步如何计算 $z_{t-1}$；
- 是否在采样过程中重新注入随机噪声；
- 速度、质量和随机性的折中方式。

常见的采样方法包括：

- **DDPM**
- **DDIM**
- **Euler**
- **DPM-Solver**

它们可以在一定条件下使用同一个已经训练好的 Denoiser，但需要保证 **模型的 parameterization 与 Scheduler 的设置兼容**。

得到最终用于采样的噪声预测:$$\hat\epsilon_{\mathrm{cfg}}$$之后并不是直接把噪声减掉。而是由 **Scheduler** 根据当前 timestep、噪声日程以及具体采样算法，计算下一步的 latent：$$z_t\rightarrow$$$$z_{t-1}$$可以抽象表示为：
$$
z_{t-1}
=
f_{\mathrm{scheduler}}
\left(
z_t,
\hat\epsilon_{\mathrm{cfg}},
t
\right)
$$
因此可以把 Denoiser 和 Scheduler 的职责区分开：

> **Denoiser：预测“应该往哪里去”。**

> **Scheduler：根据采样公式决定“具体怎么走一步”。**

Denoiser 本身通常输出噪声或者其他等价的 parameterization，例如：

- $\epsilon$-prediction；
- $x_0$-prediction；
- $v$-prediction。

Scheduler 则负责利用这些预测结果进行实际的 latent 更新。

------

不断重复去噪完成一次：
$$
z_t\rightarrow z_{t-1}
$$
之后，继续进入下一次循环。

例如：
$$
z_{100}
\rightarrow
z_{99}
\rightarrow
z_{98}
\rightarrow
\cdots
\rightarrow
z_1
\rightarrow
z_0
$$
在每一个 timestep 都会重复：

$$
\boxed{
z_t
\rightarrow
\text{Denoiser}
\rightarrow
\hat\epsilon
\rightarrow
\text{CFG}
\rightarrow
\text{Scheduler}
\rightarrow
z_{t-1}
}
$$

而文本 embedding $c$ 通常在整个采样过程中保持不变，并持续作为条件输入 Denoiser。

因此，Prompt 并不是只在生成开始时影响一次模型，而是会参与**每一个去噪步骤**。

------

### VAE Decoder 将 latent 转换成图像

当所有去噪步骤完成后，得到最终的 clean latent：$z_0$,然后将 $z_0$ 输入 VAE Decoder：
$$
 $$ \boxed{ image

D_{\mathrm{VAE}}(z_0)
}
\$$
$$
最终得到生成图像。

完整过程可以概括为：

$$
\boxed{
\text{Prompt}
\rightarrow
\text{Tokenizer}
\rightarrow
\text{Text Encoder}
\rightarrow
c
}
$$

同时：

$$
\boxed{
z_T\sim\mathcal N(0,I)
}
$$

然后不断循环：
$$
\boxed{
z_t
\xrightarrow[\ c\ ]{\text{Denoiser}}
\hat\epsilon
\xrightarrow{\text{CFG}}
\hat\epsilon_{\mathrm{cfg}}
\xrightarrow{\text{Scheduler}}
z_{t-1}
}
$$
最终：
$$
\boxed{
z_T
\rightarrow
\cdots
\rightarrow
z_0
\rightarrow
D_{\mathrm{VAE}}
\rightarrow
\text{Image}
}
$$
整个文生图推理过程可以浓缩成一句话：

> **Text Encoder 将 Prompt 转换为条件 embedding；Denoiser 在每个 timestep 根据当前 latent、时间步和文本条件预测噪声；CFG 强化文本条件；Scheduler 根据噪声预测逐步更新 latent，最终得到 $z_0$，再通过 VAE Decoder 还原成图像。**

### 5. 关键推理参数

| 参数 | 影响 |
| ---- | ---- |
| prompt | 语义、主体、构图和风格条件 |
| negative prompt | 希望避免的概念或质量问题 |
| seed | 初始噪声；相同设置下用于复现 |
| inference steps | 更多步骤通常更慢，质量不一定线性提升 |
| guidance scale | 文本遵从度与自然度的平衡 |
| height / width | 图像尺寸；影响 latent token 数、显存和构图 |
| scheduler | 速度、随机性、细节的不同折中 |

---

## 三、训练与推理的区别

| 维度 | 训练 | 推理 |
| ---- | ---- | ---- |
| 起点 | 真实 image/latent z₀ | 随机噪声 zT |
| timestep | 每样本随机选一个 t | 从大到小遍历多个 t |
| 目标 | 预测已知噪声 ε，计算 loss | 用预测噪声更新 latent |
| 梯度 | backward 更新参数 | 无梯度，只做 forward |
| 文本条件 | 可随机 dropout 训练 CFG | cond/uncond 两次预测后组合 |
| 输出 | 标量 loss | 最终图片 |

最重要的差异：

~~~text
训练：已知干净 latent 与加入的噪声，学习“这一步噪声是什么”
推理：只有随机噪声，反复使用模型预测，逐步“把噪声去掉”
~~~

---

## 四、常见误区与速记

1. 文生图不是一次前向直接输出图片，而是多步反向去噪。
2. DDPM 是过程，U-Net 或 DiT 是执行去噪预测的网络。
3. CFG 不是训练额外模型；通常是同一模型在有条件和无条件下各运行一次。
4. negative prompt 不是严格的负样本标签，本质仍是条件文本。
5. inference steps 更多不保证必然更好，取决于 scheduler 和模型。
6. seed 相同只在模型、scheduler、prompt、参数和随机实现一致时才可复现。
7. VAE 的压缩失真、Text Encoder 的理解边界、Denoiser 的能力上限都会限制最终图片。
