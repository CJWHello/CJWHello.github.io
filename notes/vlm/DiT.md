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

---

# Wan 系列：把 DiT 扩展到视频 Diffusion Model

前面的原始 DiT 主要以图像、类别条件为例。Wan 系列（以下以 **Wan 2.1** 的公开架构为主）展示了 DiT 在文生视频 / 图生视频中的典型形态：**不再对一张 2D 图像去噪，而是在压缩后的视频 latent 上，用 Transformer 预测一段时空 token 的更新方向。**

它的完整生成链路可以概括为：

```text
文本 prompt ──> UMT5 文本编码器 ───────────────┐
                                                  ├─> Wan DiT（多层）─> velocity 预测
高斯噪声 video latent ──> patchify + 3D RoPE ───┘                         │
                                                                            v
                      Flow Matching / ODE 采样，逐步得到干净 video latent
                                                                            │
视频 ──> Wan-VAE Encoder（训练时）                         Wan-VAE Decoder（推理结束）
         4× 时间压缩、16×16 空间压缩  <───────────────────────────────────> 生成视频
```

> 这里的 **DiT 仍然只是去噪器 / 向量场网络**；VAE 决定视频如何表示，文本编码器提供语义条件，Flow Matching 决定模型训练和采样时如何沿时间轨迹移动。

## 1. 为什么视频不能直接套图像 DiT

一段形状为 \(T\times H\times W\times 3\) 的视频，比一张图像多了时间维。若逐帧生成，模型容易出现主体变形、镜头不连续和前后帧闪烁；若直接在像素上做全局注意力，token 数又会不可接受。

Wan 的做法是先使用 **Wan-VAE** 进行时空压缩。对于输入视频 \(x\)：

\[
x\in\mathbb R^{T\times H\times W\times 3}
\quad\xrightarrow{\text{Wan-VAE}}\quad
z\in\mathbb R^{T'\times H'\times W'\times C}
\]

其压缩比例约为：

\[
T'\approx T/4,\qquad H'=H/16,\qquad W'=W/16
\]

也就是说，视频的时间长度约缩小 4 倍，宽高各缩小 16 倍。这个 latent 保留动作、物体和镜头的主要结构，而大幅降低 DiT 需要处理的时空规模。

| 模块 | 在图像 DiT 中 | 在 Wan 视频模型中 |
| ---- | ---- | ---- |
| 表示空间 | 2D image latent | 3D video latent（时间 + 高 + 宽） |
| VAE | 常见 8× 空间压缩 | 约 4× 时间、16×16 空间压缩 |
| token | 2D patch | 3D 时空 patch |
| 位置编码 | 2D sin-cos / RoPE | 时间、行、列三轴 3D RoPE |
| 去噪目标 | 噪声、\(x_0\) 或 velocity | Wan 采用 flow-matching velocity |

## 2. 从视频 latent 到时空 token

设压缩后的 latent 为 \(z_t\in\mathbb R^{T'\times H'\times W'\times C}\)。Wan 将它划分为三维 patch，每个 patch 线性投影为一个 token：

\[
N=\frac{T'}{p_t}\cdot\frac{H'}{p_h}\cdot\frac{W'}{p_w}
\]

其中 \((p_t,p_h,p_w)\) 是 temporal-height-width patch 大小。token 序列不是自然语言，所以还要告诉模型每个 token 位于第几帧、第几行、第几列。Wan 在注意力中的 Q/K 上应用 **3D RoPE**，把三轴坐标编码进相位旋转。

相比把视频逐帧送入图像模型，时空 token 的自注意力可以直接建立“第 1 帧人物”和“第 40 帧人物”之间的联系，因此更利于保持身份、运动和镜头的一致性。

## 3. Wan DiT Block：Self-Attention 管时空，Cross-Attention 管文本

原始 DiT 常把条件通过 adaLN-Zero 注入。Wan 的公开实现则采用更适合长文本 token 条件的组合：**时空 Self-Attention + Text Cross-Attention + FFN**。时间步 embedding 通过调制 LayerNorm 注入每个残差分支。

```text
video tokens h, timestep t, text tokens y
        │
        ├─> RMSNorm / 调制 ─> Multi-Head Self-Attention + 3D RoPE ─> 残差相加
        │                         （视频 token 彼此通信）
        ├─> RMSNorm ────────> Cross-Attention(Q=h, K/V=y) ───────> 残差相加
        │                         （视频 token 查询文本语义）
        └─> RMSNorm / 调制 ─> FFN ───────────────────────────────> 残差相加
```

### 时空 Self-Attention

所有视频 token 参与全注意力。对一个 token 来说，它既可以关注同一帧的背景和物体，也可以关注前后帧对应位置的状态：

\[
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt d}\right)V
\]

3D RoPE 不改变公式，只改变 Q/K 的位置表示。它将时间、纵向和横向位置分别编码，使注意力能识别“同一物体跨帧移动”和“同一帧内的空间关系”。

### Text Cross-Attention

文本由 **UMT5-XXL** 编码为 token 序列 \(y\)。视频 token 作为 Query，文本 token 作为 Key/Value：

\[
\mathrm{CrossAttn}(h,y)=\mathrm{softmax}\left(\frac{(hW_Q)(yW_K)^T}{\sqrt d}\right)(yW_V)
\]

这与“把整句 prompt 池化成一个向量，再调制所有层”的做法不同：每个视频位置都能在不同层、不同去噪阶段选择性地关注 prompt 中的对象、动作或场景词。因此它尤其适合较长、结构复杂的提示词。

### 图生视频额外条件

在 I2V 模型中，首帧图像先经视觉编码器（CLIP）得到图像语义 token，并与文本条件共同送入 DiT；同时首帧对应的 VAE latent 会作为已知条件拼接 / 注入到带噪视频 latent。这样模型既获得高层的图像语义，也获得保持首帧外观所需的低层 latent 信息。

## 4. Wan 为什么使用 Flow Matching

DDPM 通常让网络预测噪声 \(\epsilon\)。Wan 采用 **Flow Matching**，网络预测从噪声分布走向数据分布的速度（velocity）。令 \(x_0\) 为干净视频 latent，\(x_1\sim\mathcal N(0,I)\) 为噪声 latent，可用线性路径表示中间状态：

\[
x_t=(1-t)x_0+t x_1,\qquad t\in[0,1]
\]

沿该路径的真实速度为：

\[
v^*(x_t,t)=x_1-x_0
\]

DiT 学习预测 \(v_\theta(x_t,t,c)\)，训练损失为：

\[
\mathcal L=\mathbb E\left[\left\|v_\theta(x_t,t,c)-(x_1-x_0)\right\|^2\right]
\]

推理时从 \(x_1\) 出发，按反方向数值积分 ODE：

\[
\frac{dx}{dt}=v_\theta(x,t,c)
\]

经过有限次 Euler、Heun 或其他 ODE solver 更新，得到接近 \(x_0\) 的干净 latent，再由 Wan-VAE Decoder 解码成视频。

> 不要把 “预测 velocity” 理解成预测物体的运动速度。它是 **latent 在生成轨迹中的变化方向**；视频中的人物运动，是模型在时空 latent 分布中学到的结果。

## 5. 条件引导：CFG

Wan 训练时会随机丢弃部分条件，使同一网络同时能够输出有条件和无条件的 velocity。推理时使用 Classifier-Free Guidance（CFG）增强 prompt 遵循度：

\[
v_{\mathrm{cfg}}=v_{\mathrm{uncond}}+s\left(v_{\mathrm{cond}}-v_{\mathrm{uncond}}\right)
\]

其中 \(s\) 是 guidance scale。\(s\) 较大时更贴近文本，但过大可能牺牲自然的运动和画面稳定性；视频模型通常需要在语义遵循与时序连贯之间平衡。

## 6. 一次文生视频的端到端过程

以“雨夜街头，一名穿红色外套的人缓慢走过霓虹灯”为例：

1. UMT5 将 prompt 编码为文本 token；按目标帧数与分辨率创建随机 video latent \(z_1\)。
2. 每一个采样步中，Wan DiT 同时读取当前带噪时空 token、连续时间 \(t\) 和文本 token。
3. Self-Attention 在全部时空 token 间建立一致性，Cross-Attention 让人物、红色外套、雨夜和霓虹等语义落到对应区域与帧上。
4. DiT 输出 velocity；采样器沿反向 ODE 更新 latent，并按 CFG 合并条件与无条件预测。
5. 若干步后得到干净 video latent，Wan-VAE Decoder 将其还原为连续视频帧。

## 7. Wan 系列的结构演进

| 系列 | 核心结构点 | 解决的问题 |
| ---- | ---------- | ---------- |
| Wan 2.1 T2V / I2V | Wan-VAE + 大规模视频 DiT + UMT5 条件 + 3D RoPE + Flow Matching | 用统一时空 token 建模文本驱动的视频生成 |
| Wan 2.1 I2V | 在 T2V 主干上增加首帧视觉 / latent 条件 | 保持输入图像的主体、风格与构图，并生成后续运动 |
| Wan 2.2 | 在 DiT 上引入高噪声与低噪声专家的 MoE 分工 | 不同去噪阶段关注不同难点，提高质量与训练 / 推理效率 |

Wan 2.2 的直觉是：生成早期的 latent 几乎全是噪声，模型主要决定全局布局、镜头和运动趋势；生成后期则更需要纹理、边缘和局部细节。让两个专家分别擅长高噪声与低噪声阶段，比让所有参数在整个时间区间完成同一任务更有针对性。

## 8. 与原始图像 DiT 的对应关系

| 原始 DiT 概念 | Wan 中的对应物 |
| ---- | ---- |
| 图像 latent | 压缩后的视频 latent |
| 2D Patchify | 3D 时空 Patchify |
| 2D 位置编码 | 时间 + 高 + 宽的 3D RoPE |
| 类别 embedding / adaLN 条件 | timestep 调制 + UMT5 Cross-Attention |
| 预测噪声 \(\epsilon\) | 预测 Flow Matching velocity \(v\) |
| DDPM 反向采样 | ODE 反向积分 + CFG |
| VAE Decoder 输出图像 | Wan-VAE Decoder 输出视频 |

## 9. 要点速记

- Wan = **视频 VAE + 时空 DiT + 文本 Cross-Attention + Flow Matching**。
- Wan-VAE 同时压缩时间与空间，避免在像素级视频上做昂贵的 Transformer 注意力。
- 3D RoPE 给 token 加入帧、行、列坐标；全时空 Self-Attention 是时序一致性的结构基础。
- 文本不是只压成一个条件向量，而是作为 token 通过 Cross-Attention 被每个视频位置动态读取。
- Wan 预测的是 latent 的 **velocity**，采样器通过求解 ODE 从高斯噪声走向干净视频 latent。
- Wan 2.2 进一步用按噪声阶段分工的 MoE，分别处理全局结构与末端细节。
