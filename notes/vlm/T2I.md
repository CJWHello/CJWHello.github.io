# 文生图（Text-to-Image，T2I）学习笔记

> 文生图的核心不是“让模型直接画图”，而是学习：给定文本条件 c，如何从随机噪声逐步生成与文本语义一致的图像。

现代 T2I 常采用 Latent Diffusion：先用 VAE 将图像压缩到 latent space，在 latent 上训练 Diffusion denoiser，最后再由 VAE Decoder 恢复图片。

## 目录

- [一、整体系统](#一整体系统)
- [第一部分：训练](#第一部分训练)
- [第二部分：推理](#第二部分推理)
- [三、训练与推理的区别](#三训练与推理的区别)
- [四、常见误区与速记](#四常见误区与速记)

## 一、整体系统

~~~mermaid
flowchart LR
  T["text prompt"] --> TOK["tokenizer"]
  TOK --> TE["Text Encoder"]
  I["training image"] --> VE["VAE Encoder"]
  VE --> Z0["clean latent z₀"]
  Z0 --> N["forward noise"]
  N --> ZT["noisy latent zₜ"]
  TE --> D["conditional denoiser"]
  ZT --> D
  D --> EP["noise prediction ε̂"]
  EP --> R["reverse diffusion at inference"]
  R --> ZH["generated latent"]
  ZH --> VD["VAE Decoder"]
  VD --> O["generated image"]
~~~

| 模块 | 作用 |
| ---- | ---- |
| Text Encoder | 将 prompt 变成条件 embedding |
| VAE | image 与 latent 之间压缩/解码 |
| Denoiser | 预测噪声、推动反向去噪 |
| Scheduler | 定义 timestep、噪声日程和采样更新公式 |

---

## 第一部分：训练

### 1. 训练目标

训练数据是一对图文样本：

~~~text
image x₀ + caption / prompt c
~~~

图像先编码为 latent：

\[
z_0=E_{\mathrm{VAE}}(x_0).
\]

随机采样 timestep t 和高斯噪声 ε，并得到带噪 latent：

\[
z_t=
\sqrt{\bar\alpha_t}z_0+
\sqrt{1-\bar\alpha_t}\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I).
\]

denoiser 接收 zₜ、t 与文本条件 c，预测加入的噪声：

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

### 2. 文本条件如何进入 Denoiser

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

### 3. Classifier-Free Guidance 训练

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

### 4. 训练流程

~~~mermaid
flowchart TD
  I["image x₀"] --> V["VAE Encoder"]
  V --> Z0["z₀"]
  T["sample timestep t"] --> N["add noise"]
  E["sample ε"] --> N
  Z0 --> N
  P["text prompt"] --> TE["Text Encoder"]
  TE --> DROP["random condition dropout"]
  N --> D["Denoiser"]
  DROP --> D
  D --> H["ε̂"]
  E --> L["MSE(ε̂, ε)"]
  H --> L
  L --> U["backward and optimizer update"]
~~~

### 5. 训练中真正更新什么

常见设置中：

- VAE 通常冻结；
- Text Encoder 可能冻结，也可能端到端微调；
- Denoiser 是主要训练对象；
- 若使用 LoRA，只更新 Denoiser 或 Text Encoder 上的低秩参数。

训练数据质量至关重要。图片与 caption 不匹配、caption 太短、审美偏差和版权数据偏差都会直接影响生成结果。

---

## 第二部分：推理

### 1. 从随机噪声开始

推理没有真实图像 z₀。先采样纯高斯噪声：

\[
z_T\sim\mathcal N(0,I).
\]

然后从大时间步到小时间步反复调用 denoiser：

\[
z_T\rightarrow z_{T-1}\rightarrow\cdots\rightarrow z_0.
\]

最后解码：

\[
image=D_{\mathrm{VAE}}(z_0).
\]

### 2. CFG 如何让图片更遵从文本

推理时对同一个 zₜ 做两次预测：

\[
\hat\epsilon_{\mathrm{uncond}}
=\epsilon_\theta(z_t,t,\varnothing),
\]

\[
\hat\epsilon_{\mathrm{cond}}
=\epsilon_\theta(z_t,t,c).
\]

再组合：

\[
\hat\epsilon_{\mathrm{cfg}}
=\hat\epsilon_{\mathrm{uncond}}
+s\left(
\hat\epsilon_{\mathrm{cond}}
-\hat\epsilon_{\mathrm{uncond}}
\right).
\]

s 是 guidance scale：

| guidance scale | 常见表现 |
| ---- | ---- |
| 太低 | 图片自然，但可能不遵从 prompt |
| 适中 | 文本一致性与自然度较平衡 |
| 太高 | 更听 prompt，但可能过饱和、失真或多样性下降 |

### 3. Scheduler 做什么

denoiser 只输出噪声或相关 parameterization；Scheduler 根据噪声日程和采样公式，将 zₜ 更新到 zₜ₋₁。

不同 Scheduler 的差异主要是：

- 用多少个 inference steps；
- 更新中是否再注入随机噪声；
- 质量、速度与随机性如何折中。

DDPM、DDIM、Euler、DPM-Solver 等都可以搭配同一个已训练 denoiser，前提是 parameterization 和 scheduler 设置兼容。

### 4. 推理流程

~~~mermaid
flowchart TD
  P["prompt / negative prompt"] --> T["Text Encoder"]
  N["random noise zT"] --> LOOP["for t = T ... 1"]
  T --> CU["conditional prediction"]
  N --> CU
  N --> UU["unconditional prediction"]
  CU --> CFG["CFG combine"]
  UU --> CFG
  CFG --> S["Scheduler step"]
  S --> LOOP
  LOOP --> Z0["final latent z₀"]
  Z0 --> V["VAE Decoder"]
  V --> I["image"]
~~~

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

### 6. 为什么分辨率会影响显存

latent 高宽变大后，Denoiser 中 feature map 或 Attention token 数也会变大。以 Transformer denoiser 为例：

\[
N=\frac{HW}{p^2},
\qquad
\text{Attention cost}\sim O(N^2D).
\]

因此宽高翻倍时，像素数约 4 倍；若 token 网格也同比变大，Attention 的主要成本可能增长更快。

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

## Cheat Sheet

~~~text
训练：
image + prompt
  -> VAE Encoder -> clean latent z₀
  -> random t + random noise -> noisy zₜ
  -> Text Encoder + Denoiser -> ε̂
  -> MSE(ε̂, ε) -> backward

推理：
prompt -> Text Encoder
random zT -> Denoiser + CFG + Scheduler -> z₀
z₀ -> VAE Decoder -> image
~~~

## 相关笔记

- VAE：VAE.md
- DDPM：DDPM.md
- DiT：DiT.md
- CLIP：CLIP.md
- VLM 总览：VLM总览.md

