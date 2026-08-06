---
title: "DDPM 学习笔记"
cover: "./assets/images/project-diffusion.svg"
excerpt: "从前向加噪到反向去噪，理解扩散模型最基础的训练与采样公式。"
tags: ["DDPM", "Diffusion", "VLM"]
type: "Note"
---

# DDPM 学习笔记

> DDPM（Denoising Diffusion Probabilistic Model）一句话概括：**训练网络学会一步步去掉高斯噪声**。训练时从干净图加噪，推理时从纯噪声反向生成图像。

DDPM 是现代扩散模型的基础。Stable Diffusion、DiT、视频扩散模型都沿用它的核心思想，只是换了网络骨干、条件注入方式和采样器。

---

# 1. 两个过程

| 过程 | 方向 | 作用 |
| ---- | ---- | ---- |
| 前向扩散 | \(x_0\to x_T\) | 给真实图像逐步加噪 |
| 反向去噪 | \(x_T\to x_0\) | 从噪声逐步还原图像 |

前向过程是固定的，不需要训练；反向过程由神经网络学习。

```
真实图像 x0 → 加噪 x1 → ... → 纯噪声 xT
纯噪声 xT → 去噪 xT-1 → ... → 生成图像 x0
```

---

# 2. 前向加噪

每一步向图像加入少量高斯噪声：

\[
q(x_t|x_{t-1})=\mathcal N(\sqrt{1-\beta_t}x_{t-1},\beta_t I)
\]

其中：

- \(\beta_t\)：第 \(t\) 步噪声强度。
- \(\alpha_t=1-\beta_t\)。
- \(\bar\alpha_t=\prod_{s=1}^{t}\alpha_s\)。

DDPM 的关键技巧：可以从 \(x_0\) 一步采样任意时刻 \(x_t\)：

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,
\quad \epsilon\sim\mathcal N(0,I)
\]

> 训练不需要真的循环加噪 \(t\) 次，直接用闭式公式得到 \(x_t\)。

---

# 3. 反向去噪

反向过程希望学习：

\[
p_\theta(x_{t-1}|x_t)
\]

也就是给定带噪图 \(x_t\)，预测上一步更干净的 \(x_{t-1}\)。

实际训练中，网络通常不直接预测 \(x_{t-1}\)，而是预测加入的噪声：

\[
\epsilon_\theta(x_t,t,c)
\]

其中 \(c\) 是条件信息，如类别、文本 embedding 或其他模态输入。

---

# 4. 训练目标

训练流程：

1. 从数据集中采样干净图像 \(x_0\)。
2. 随机采样时间步 \(t\)。
3. 随机采样噪声 \(\epsilon\)。
4. 用闭式公式构造 \(x_t\)。
5. 让网络根据 \(x_t,t,c\) 预测噪声 \(\hat\epsilon\)。

Loss 使用 MSE：

\[
L=\mathbb E_{x_0,\epsilon,t}
\left\|\epsilon-\epsilon_\theta(x_t,t,c)\right\|^2
\]

> DDPM 训练的核心不是重建原图，而是**预测这一步被加进去的噪声**。

---

# 5. 推理采样

推理从纯高斯噪声开始：

\[
x_T\sim\mathcal N(0,I)
\]

然后从 \(T\) 到 1 反复去噪：

```
xT
 → 网络预测噪声 εθ(xT,T)
 → 根据采样公式得到 xT-1
 → ...
 → x0
```

每一步的均值可由预测噪声计算：

\[
\mu_\theta(x_t,t)=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t)
\right)
\]

再采样：

\[
x_{t-1}=\mu_\theta(x_t,t)+\sigma_t z,\quad z\sim\mathcal N(0,I)
\]

当 \(t=1\) 时通常不再加随机噪声。

---

# 6. 噪声调度

\(\beta_t\) 决定每一步加多少噪声。

| 调度 | 特点 |
| ---- | ---- |
| Linear | 简单稳定，早期 DDPM 常用 |
| Cosine | 前期加噪更平滑，常有更好质量 |
| Learned | 让模型或参数学习方差，灵活但更复杂 |

噪声调度影响训练难度、采样质量和步数效率。

---

# 7. 与后续模型的关系

| 模型 | 在 DDPM 上改了什么 |
| ---- | ------------------ |
| DDIM | 改采样方式，减少步数，可确定性采样 |
| LDM | 把扩散过程搬到 VAE latent 空间 |
| Stable Diffusion | LDM + 文本条件 + U-Net |
| DiT | 用 Transformer 替换 U-Net 去噪网络 |

> DDPM 定义了扩散模型的基本范式：加噪数据、学习去噪、从噪声生成。

---

# 8. 要点速记

- DDPM = **前向固定加噪 + 反向学习去噪**。
- 前向过程有闭式公式，可一步得到任意 \(x_t\)。
- 网络输入 \(x_t,t,c\)，输出预测噪声 \(\hat\epsilon\)。
- 训练 Loss 是预测噪声和真实噪声的 MSE。
- 推理从纯噪声 \(x_T\) 开始，逐步采样到 \(x_0\)。
- Stable Diffusion、LDM、DiT 都是在 DDPM 范式上扩展。
