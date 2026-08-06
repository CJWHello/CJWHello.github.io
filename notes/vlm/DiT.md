---
title: "DiT 学习笔记"
cover: "./assets/images/project-diffusion.svg"
excerpt: "用 Transformer 替换 U-Net 的扩散模型骨干，Sora / SD3 的底层架构。"
tags: ["DiT", "Diffusion", "Transformer", "VLM"]
type: "Note"
---

# DiT 学习笔记

> DiT（Diffusion Transformer）一句话概括：**把扩散模型里的去噪网络 U-Net 换成 Transformer**。图像先被压成 latent，再切成 patch 当作 token，剩下的事情就交给标准 Transformer Block。

核心价值在于**可扩展性**：U-Net 靠堆卷积、加注意力层来变强，收益很快见顶；而 Transformer 只要加宽加深就能稳定涨点（Scaling Law）。Sora、Stable Diffusion 3、PixArt 都是 DiT 路线。

---

# 前置：扩散模型在做什么

| 阶段 | 做的事 |
| ---- | ------ |
| 前向加噪 | 对干净图 \(x_0\) 逐步加高斯噪声，第 \(t\) 步得到 \(x_t\) |
| 反向去噪 | 训练一个网络，输入 \(x_t\) 和步数 \(t\)，预测这一步加进去的噪声 |
| 推理阶段 | 从纯噪声出发，反复调用网络减噪，还原出图像 |

前向加噪可以一步到位：

\[
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\quad \epsilon\sim\mathcal N(0,I)
\]

训练目标就是让网络 \(\epsilon_\theta\) 把噪声猜准：

\[
L=\mathbb E_{x_0,\epsilon,t}\left\|\epsilon-\epsilon_\theta(x_t,t,c)\right\|^2
\]

其中 \(c\) 是条件（类别标签、文本 embedding 等）。

> **DiT 只替换了 \(\epsilon_\theta\) 这个网络，扩散的数学框架完全没动。**

---

## 训练流程

输入图文对，取出原图\(x_0\)与文本条件c。随机采样扩散时间步t和高斯噪声\(\epsilon\)，通过扩散闭式公式一步得到带噪图像\(x_t\)。将\(x_t\)、时间步t、文本条件c送入 DiT，DiT 基于 Transformer 输出预测噪声\(\hat\epsilon\)。

## Loss计算

损失使用 MSE 均方误差，计算**预测噪声\(\hat\epsilon\)与真实噪声\(\epsilon\)**之间的差距，并非对比原图。对损失做反向传播，更新 DiT 网络权重，优化目标是让网络尽可能准确还原被加入图像的噪声。

## 推理阶段

### 概述

> DiT 推理从输入文本开始，首先把文本编码为条件 embedding。初始化一张纯高斯噪声图，从最大时间步 T 开始迭代。每一轮将带噪图、当前时间步、文本条件输入 DiT，得到预测噪声，再通过扩散采样公式算出噪声更低的\(x_{t‑1}\)。不断递减时间步循环去噪，直到 t=0，得到最终生成图片。DiT 本身只负责预测噪声，图像的更新依靠扩散采样公式。

### 举例

假设总时间步 \(T=1000\)，输入文本：**一只坐在草地上的橘猫**。

DiT 推理从输入文本开始，首先通过 CLIP 文本编码器，把 “一只坐在草地上的橘猫” 编码为条件 embedding。初始化一张和目标图像尺寸一致的纯高斯噪声图 \(x_{1000}\)，从最大时间步 \(t=1000\) 开始迭代。

每一轮将带噪图 \(x_t\)、当前时间步 t、文本条件 embedding 输入 DiT，得到网络预测噪声 \(\hat\epsilon\)，再代入 DDPM 采样公式，计算出噪声更少的 \(x_{t-1}\)。

时间步依次递减：\(t=1000 \to999 \to998……\)，循环反复做预测噪声、更新图像，直到 \(t=0\)，输出清晰的橘猫生成图片。

DiT 本身只负责预测噪声，图像的更新、降噪计算完全依靠扩散采样公式完成。

# DiT 的完整链路

```
图像 → VAE Encoder → latent (32×32×4)
     → Patchify 切块 → token 序列
     → + 位置编码
     → N × DiT Block（条件通过 adaLN-Zero 注入）
     → Linear 解码 → 预测噪声 & 方差
     → 去噪迭代 → VAE Decoder → 生成图
```

## 1. 在 latent 空间工作

直接对 256×256×3 的像素做 Transformer，token 数爆炸、算力吃不消。所以先用预训练 VAE 把图压缩 8 倍：

\[
256\times256\times3 \;\xrightarrow{\text{VAE}}\; 32\times32\times4
\]

**扩散过程全部发生在这个 latent 上**，生成完再解码回像素。这就是 Latent Diffusion 的思路，DiT 沿用。

## 2. Patchify：把图变成 token

把 \(32\times32\) 的 latent 按 \(p\times p\) 切块，每块拉平后线性投影成一个 \(d\) 维 token：

\[
T=\left(\frac{32}{p}\right)^2
\]

| patch size \(p\) | token 数 \(T\) | 计算量 | 生成质量 |
| ---------------- | -------------- | ------ | -------- |
| 8 | 16 | 最小 | 最差 |
| 4 | 64 | 中等 | 中等 |
| 2 | 256 | 最大 | 最好 |

> 结论：**patch 越小、token 越多、效果越好**，但 FLOPs 按 \(T^2\) 涨。论文里最强的配置叫 DiT-XL/2，就是 XL 规模 + patch=2。

切完加上固定的 sin-cos 位置编码，让模型知道每个 patch 的空间位置。

## 3. 条件注入：adaLN-Zero

DiT 需要吃两个额外信息：**时间步 \(t\)** 和 **条件 \(c\)**（类别/文本）。论文对比了四种注入方式：

| 方式 | 做法 | 效果 |
| ---- | ---- | ---- |
| In-context | 把 t、c 当成额外 token 拼进序列 | 一般 |
| Cross-Attention | 加一层交叉注意力 | 较好，但参数多 15% |
| adaLN | 用 t、c 回归出 LayerNorm 的缩放/平移参数 | 更好，几乎不加算力 |
| **adaLN-Zero** | adaLN 基础上再加一个缩放门控，初始化为 0 | **最好** |

adaLN 的核心：LayerNorm 原本的仿射参数 \(\gamma,\beta\) 不再是可学习常量，而是**由条件动态生成**：

\[
\gamma,\beta,\alpha=\mathrm{MLP}\big(\mathrm{emb}(t)+\mathrm{emb}(c)\big)
\]

\[
\mathrm{adaLN}(h)=\gamma\odot\mathrm{LayerNorm}(h)+\beta
\]

**Zero 的含义**：残差分支输出再乘一个门控 \(\alpha\)，且把生成 \(\alpha\) 的那层权重初始化为 0。

\[
h \leftarrow h+\alpha\odot\mathrm{Attn}\big(\mathrm{adaLN}(h)\big)
\]

训练刚开始 \(\alpha=0\)，每个 Block 都是恒等映射，整个网络等价于一条直通的残差路径，**训练极其稳定**，之后再让模型自己学着把 \(\alpha\) 打开。这是 DiT 收敛快的关键 trick。

## 4. DiT Block 结构

```
x, (t, c)
  │
  ├─ MLP(t+c) → γ1,β1,α1,γ2,β2,α2
  │
  ├─ adaLN(x; γ1,β1) → Multi-Head Self-Attention → ×α1 → 残差相加
  │
  └─ adaLN(x; γ2,β2) → FFN(MLP) → ×α2 → 残差相加
```

> 和标准 Transformer Block 的唯一区别：**LayerNorm 换成 adaLN，残差分支多了个 α 门控**。注意力是全局自注意力，没有因果 mask（图像不是自回归的）。

## 5. 输出层

最后一层做线性投影，把每个 token 还原成 \(p\times p\times 2C\)：一半通道预测**噪声**，一半预测**方差**，再拼回 latent 形状。

---

# DiT vs U-Net

| 维度 | U-Net | DiT |
| ---- | ----- | --- |
| 归纳偏置 | 强（卷积局部性、多尺度） | 弱（全靠数据学） |
| 感受野 | 逐层扩大 | 第一层就全局 |
| 小数据表现 | 更好 | 偏弱 |
| 大数据 / 大算力 | 容易饱和 | 持续涨点 |
| 条件注入 | Cross-Attention 为主 | adaLN-Zero |
| 视频 / 多模态扩展 | 结构改造麻烦 | 拉成 token 就行 |

> 一句话：**U-Net 靠先验，DiT 靠规模。** 数据和算力足够时，弱先验 + 强扩展性赢。



**为什么 DiT 特别适合视频**：图像切 2D patch，视频就切 3D 时空 patch，token 序列变长而已，网络结构一行不用改。U-Net 想做同样的事就得重设计整套 3D 卷积。

---

# 要点速记

- DiT = **Latent Diffusion 的框架 + Transformer 的骨干**，扩散公式没变。
- 流程：**VAE 压缩 → Patchify → 位置编码 → N×DiT Block → 线性解码预测噪声**。
- 条件（t 和 c）通过 **adaLN-Zero** 注入，零初始化门控让训练一开始就是恒等映射，稳定且收敛快。
- patch 越小效果越好但算力越贵，DiT-XL/2 是甜点配置。
- 最大卖点是 **Scaling Law**：算力上去质量线性变好，这是 Sora / SD3 选它的根本原因。
