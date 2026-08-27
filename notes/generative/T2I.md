# 文生图（Text-to-Image，T2I）学习笔记

> 文生图的核心不是“让模型直接画图”，而是学习：给定文本条件 c，如何从随机噪声逐步生成与文本语义一致的图像。

现代 T2I 常采用 Latent Diffusion：先用 VAE 将图像压缩到 latent space，在 latent 上训练 Diffusion denoiser，最后再由 VAE Decoder 恢复图片。

## 整体流程

<img src="./notes/notes_img/T2I-1.png" style="zoom:50%;" />

| 模块 | 作用 |
| ---- | ---- |
| Text Encoder | 将 prompt 变成条件 embedding |
| VAE | image 与 latent 之间压缩/解码 |
| Denoiser | 预测噪声、推动反向去噪 |
| Scheduler | 定义 timestep、噪声日程和采样更新公式 |

---

## 文生图训练

一句话概括：将图文对分别编码为文本特征和图像 latent，对 latent 随机加噪，再让 Denoiser 根据噪声 latent、时间步和文本条件预测噪声，通过预测噪声与真实噪声的误差反向传播更新模型，最终学会“根据文字生成对应图像”。

<img src="./notes/notes_img/T2I-2.png" style="zoom:50%;" />

**训练数据模块**：准备图文对 ，即 **image + prompt**，随机采样 batch。

**文本编码模块**：Tokenizer → Text Encoder（如 CLIP），将文本转换为条件特征。一般来说，经典文生图模型最常用的就是 CLIP 的文本编码器，尤其是 Stable Diffusion 系列。

**图像编码模块（VAE Encoder）**：将图像压缩到 latent 空间。扩散模型，主流图像编码器为VAE，图像先编码为 latent。

**前向扩散模块（加噪）**：随机采样时间步 t 和高斯噪声 ϵ，得到带噪 latent

**条件注入模块**：将 **文本特征 c** 和 **时间步 t** 输入 Denoiser，通常通过 Cross-Attention 和 Time Embedding 注入。

**Denoiser 模块（去噪）****：U-Net / DiT 根据文本特征 c 和 时间步 t 预测噪声 ϵ^。Denoiser为去噪网络， 一般为  U-Net / DiT，真正负责“从噪声中生成图像内容”。接收 zₜ、t 与文本条件 c，预测加入的噪声：
$$
\hat\epsilon=
\epsilon_\theta(z_t,t,c).
$$

**损失与优化模块**：比较真实噪声和预测噪声L,然后反向传播，使用 AdamW 等优化器更新 **Denoiser 参数**。最常见 loss为MSE：
$$
\mathcal L_{\mathrm{noise}}=
\mathbb E_{z_0,\epsilon,t,c}
\left[
\left\|\epsilon-\epsilon_\theta(z_t,t,c)\right\|_2^2
\right].
$$

训练时并没有从纯噪声完整地跑到图像；每个 batch 只随机选择一个 t，学习该噪声等级上的去噪方向。

## 文生图推理

一句话概述：将文本编码为条件特征，从随机噪声 latent 出发，让 Denoiser 在文本和时间步条件下逐步去噪得到干净 latent，最后通过 VAE Decoder 将 latent 解码成图像。**文本编码 → 噪声初始化 → 条件去噪 → Scheduler 迭代采样 → VAE 解码。**

**文本编码模块：**输入 Prompt，得到文本条件 (c)，告诉模型**要生成什么**。

**随机噪声初始化：**在 latent 空间随机采样高斯噪声，作为生成的起点。推理阶段不是从真实图片得到 $z_0$，而是试图从随机噪声逐步恢复出一个符合文本条件的 latent。

> 注意：推理时通常**不需要先经过 VAE Encoder**，因为没有真实图片输入。

**Denoiser 模块（去噪）：**U-Net / DiT 根据文本特征 c 和 时间步 t 预测噪声 ϵ^。文生图中的 Denoiser 与普通 DDPM Denoiser 的一个重要区别是：
$$
\epsilon_\theta(z_t,t)
\quad\rightarrow\quad
\epsilon_\theta(z_t,t,c)
$$
也就是说，文本条件 $c$ 会影响 Denoiser 的噪声预测。在 Stable Diffusion 一类模型中，文本条件通常通过 Cross-Attention 等机制注入 Denoiser。

可以理解为：

> Denoiser 根据“当前 latent 是什么状态 + 当前是第几步 + 用户想生成什么”，判断当前应该往哪个方向去噪。

**Scheduler 迭代采样模块：**Scheduler 根据 Denoiser 预测的噪声，计算下一步 latent，这个过程不断重复，直到得到较干净的 ($z_0$​)。它的核心任务是：**根据当前 timestep、噪声预测和采样算法，把 $z_t$ 更新成 $z_{t-1}$。**

**VAE 解码模块**：最后把 latent 转回图像，得到最终生成图片。

> 其中真正反复循环的是：Denoiser+Scheduler。Denoiser 负责“预测噪声”，Scheduler 负责“根据预测的噪声计算下一步 latent”，两者配合完成逐步去噪。这两个模块共同完成从**随机噪声 → 有意义图像 latent**的过程。

## 训练与推理的区别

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
