---
title: "VAE 学习笔记"
cover: "./assets/images/project-vision.svg"
excerpt: "从编码器、重参数化到 KL 正则，理解 Latent Diffusion 的图像压缩底座。"
tags: ["VAE", "Latent Diffusion", "VLM"]
type: "Note"
---

# VAE 学习笔记

> VAE（Variational Autoencoder）一句话概括：**把样本压成一个概率分布，再从分布中采样并重建样本**。它不是只学一个确定向量，而是让隐空间连续、可采样、可生成。

在 Stable Diffusion / DiT 这类模型里，VAE 常作为**图像压缩器**：先把像素图压到 latent 空间，扩散模型在 latent 上去噪，最后再用 VAE Decoder 还原成图像。

---

# 1. 核心结构

```
输入图像 x
  → Encoder
  → μ, logσ²
  → 重参数化采样 z
  → Decoder
  → 重建图像 x̂
```

| 模块 | 作用 |
| ---- | ---- |
| Encoder | 把输入 \(x\) 编码为隐变量分布参数 \(\mu,\sigma\) |
| Reparameterization | 从分布中采样 \(z\)，同时保留可反传路径 |
| Decoder | 根据 \(z\) 重建样本 \(\hat x\) |

普通 AE 学的是：

\[
z=f_\theta(x)
\]

VAE 学的是：

\[
q_\phi(z|x)=\mathcal N(\mu_\phi(x),\sigma_\phi^2(x)I)
\]

区别：**AE 得到一个点，VAE 得到一个分布**。

---

# 2. 为什么需要重参数化

直接采样：

\[
z\sim\mathcal N(\mu,\sigma^2I)
\]

采样操作本身不可导，梯度无法稳定回传到 Encoder。VAE 改写为：

\[
z=\mu+\sigma\odot\epsilon,\quad \epsilon\sim\mathcal N(0,I)
\]

随机性被移到 \(\epsilon\)，\(\mu,\sigma\) 仍在计算图里，因此可以反向传播。

> 重参数化不是改变分布，而是改变采样写法。

---

# 3. Loss 由两部分组成

VAE 优化目标：

\[
L=L_{rec}+\beta L_{KL}
\]

| 项 | 目的 |
| -- | ---- |
| 重建损失 \(L_{rec}\) | 让 \(\hat x\) 尽量接近原图 \(x\) |
| KL 损失 \(L_{KL}\) | 让 \(q(z|x)\) 接近标准正态分布 |

重建损失常用 MSE、L1 或感知损失：

\[
L_{rec}=\|x-\hat x\|
\]

KL 项约束隐空间：

\[
L_{KL}=D_{KL}\big(q_\phi(z|x)\;\|\;\mathcal N(0,I)\big)
\]

对高斯分布有闭式解：

\[
L_{KL}=-\frac12\sum_i(1+\log\sigma_i^2-\mu_i^2-\sigma_i^2)
\]

---

# 4. ELBO 视角

VAE 想最大化数据似然 \(\log p(x)\)，但直接求解困难，于是最大化下界 ELBO：

\[
\log p(x)\ge
\mathbb E_{q(z|x)}[\log p(x|z)]
-D_{KL}(q(z|x)\|p(z))
\]

对应到训练：

- 第一项：重建质量要好。
- 第二项：隐变量分布要贴近先验。

> VAE 的本质是：在「重建清晰」和「隐空间规整」之间做权衡。

---

# 5. 在扩散模型中的作用

以 512×512 图像为例，VAE Encoder 通常压缩 8 倍：

\[
512\times512\times3
\rightarrow
64\times64\times4
\]

这样做的好处：

- token 或像素数量大幅下降，训练和采样更省算力。
- latent 保留语义与结构，去掉部分高频冗余。
- Decoder 负责把 latent 还原为可视图像。

在 Latent Diffusion 中：

```
图像 x → VAE Encoder → latent z
latent z → 扩散加噪 / 去噪
去噪 latent → VAE Decoder → 生成图像
```

扩散模型学的是 latent 上的噪声预测，VAE 不参与每一步去噪，只负责**压缩入口**和**解码出口**。

---

# 6. VAE 的优缺点

| 维度 | 表现 |
| ---- | ---- |
| 优点 | 隐空间连续、可采样、训练稳定 |
| 缺点 | 生成结果容易偏平滑，高频细节弱 |
| 关键矛盾 | KL 太强会模糊，KL 太弱会退化成普通 AE |

常见现象：

- **Posterior Collapse**：Decoder 太强，模型忽略 \(z\)，隐变量失效。
- **Blur**：像素级 MSE 倾向输出平均结果，细节不锐。
- **压缩损失**：latent 维度太小会丢纹理和文字细节。

---

# 7. 要点速记

- VAE = **Encoder 输出分布 + 采样 latent + Decoder 重建**。
- 重参数化：\(z=\mu+\sigma\epsilon\)，让采样过程可训练。
- Loss = **重建损失 + KL 正则**。
- KL 让隐空间接近 \(\mathcal N(0,I)\)，保证连续、可采样。
- 在 Stable Diffusion / DiT 中，VAE 是 latent 空间的压缩与还原模块。
- VAE 负责图像表示空间，扩散模型负责在该空间生成内容。
