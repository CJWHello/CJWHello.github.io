# DiT（Diffusion Transformer）学习笔记

> DiT 是扩散模型中的 Transformer denoiser：在带噪 Latent 上运行，把二维 latent 切成 patch token，用条件化 Transformer 预测噪声。它替换的是 U-Net denoiser，不是新的 diffusion algorithm。

本文面向已掌握 Transformer、ViT 和 Diffusion 的读者，重点解释设计动机、数学原理与 Tensor Shape。

## 目录

- [1. Diffusion](#1-diffusion)
- [2. DiT 架构](#2-dit-架构)
- [3. Patchify](#3-patchify)
- [4. Conditioning](#4-conditioning)
- [5. DiT Block](#5-dit-block)
- [6. AdaLN-Zero](#6-adaln-zero)
- [7. Final Layer 与采样](#7-final-layer-与采样)
- [8. Tensor Shape Flow](#8-tensor-shape-flow)
- [9. Mini-DiT](#9-mini-dit)
- [10. DiT vs ViT vs U-Net](#10-dit-vs-vit-vs-u-net)
- [11. 原论文与 Scaling](#11-原论文与-scaling)
- [12. 误区与 Cheat Sheet](#12-误区与-cheat-sheet)

---

## 1. Diffusion

### 1.1 Forward Diffusion

每一步向干净样本 x₀ 加高斯噪声：

\[
q(x_t\mid x_{t-1})=
\mathcal{N}(\sqrt{1-\beta_t}x_{t-1},\beta_t I).
\]

其中 t 是时间步，βₜ 是噪声日程，αₜ = 1 - βₜ，ᾱₜ = ∏ₛ₌₁ᵗ αₛ。高斯分布可合并，因此可以一步得到任意 xₜ：

\[
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,\qquad
\epsilon\sim\mathcal{N}(0,I).
\]

左项是保留的信号，右项是加入的噪声。DiT 看到 xₜ、t 和条件 c，学习恢复去噪方向。

~~~mermaid
flowchart LR
  A["clean x₀"] --> B["sample t and ε"]
  B --> C["xₜ = √ᾱₜx₀ + √(1-ᾱₜ)ε"]
  C --> D["DiT denoiser"]
  D --> E["ε̂"]
  E --> F["reverse scheduler"]
  F --> G["generated x̂₀"]
~~~

### 1.2 Training Objective

最常见的 noise prediction loss：

\[
\mathcal{L}_\epsilon=
\mathbb{E}_{x_0,\epsilon,t}
\left[\left\|\epsilon-\epsilon_\theta(x_t,t,c)\right\|_2^2\right].
\]

也可以预测 x₀ 或 velocity v；这是 diffusion 的不同 parameterization，不是 DiT 的区别。原始 DiT 沿用 ADM 的 learned diagonal covariance，因此默认输出噪声和方差相关参数，输出 channel 为 2C；只预测噪声时为 C。[1]

---

## 2. DiT 架构

原始 DiT 在 latent space 做扩散。ImageNet 256 设置使用 VAE，将图像压缩为典型的 4×32×32 latent，再对 latent 加噪。[1][4]

~~~mermaid
flowchart TD
  I["image"] --> V["VAE Encoder"]
  V --> Z["latent z₀: [B,C,H,W]"]
  Z --> N["noisy zₜ"]
  N --> P["Patchify + projection"]
  P --> E["tokens + fixed 2D position"]
  T["t: [B]"] --> TE["sinusoidal + MLP"]
  Y["class y: [B]"] --> YE["class / null embedding"]
  TE --> C["condition c: [B,D]"]
  YE --> C
  E --> DB["DiT Blocks × L"]
  C --> DB
  DB --> FL["Final Layer"]
  FL --> U["Unpatchify"]
  U --> O["noise / variance prediction"]
  O --> S["reverse scheduler"]
  S --> VD["VAE Decoder"]
  VD --> OUT["image"]
~~~

DiT 可以看作“用于 denoising 的 ViT”，但输入是带噪 latent，输出必须与空间位置对齐，且每个 block 都接收 timestep/class condition。

---

## 3. Patchify

### 3.1 形状与动机

输入 latent 为 xₜ: [B,C,H,W]，patch size 为 p：

\[
N=\frac{H}{p}\frac{W}{p},\qquad
[B,C,H,W]\rightarrow[B,N,p^2C]\rightarrow[B,N,D].
\]

N 是 patch 数，p²C 是一个 patch 展平后的维度，D 是 Transformer hidden size。Conv2d(C,D,kernel_size=p,stride=p) 等价于切不重叠 patch 后共享线性投影。

例：x: [2,4,32,32]、p=2，则 N=256、p²C=16，得到 [2,256,16]，投影后得到 [2,256,D]。

~~~mermaid
flowchart LR
  A["xₜ: [B,C,H,W]"] --> B["split p×p patches"]
  B --> C["flatten: [B,N,p²C]"]
  C --> D["linear / Conv2d"]
  D --> E["tokens: [B,N,D]"]
~~~

### 3.2 Patch size 与计算量

全局 Attention 的主要复杂度为：

\[
O(N^2D),\qquad N=\frac{HW}{p^2}.
\]

p 从 4 降到 2 时，N 变成 4 倍，Attention matrix [B,h,N,N] 约变成 16 倍。小 patch 细节更好，但并非无代价。

### 3.3 Position Embedding

Self-Attention 不知道 token 的二维位置。原始 DiT 使用固定 2D sin-cos position：

\[
X^{(0)}=E_{\mathrm{patch}}(x_t)+P,\qquad P:[1,N,D].
\]

P 只描述 patch 网格位置，不能替代 timestep embedding。

~~~mermaid
flowchart TD
  A["latent H×W"] --> B["patch grid H/p × W/p"]
  B --> C["row-major positions"]
  C --> D["fixed 2D sin-cos P"]
  E["patch tokens [B,N,D]"] --> F["add P"]
  D --> F
  F --> G["X⁽⁰⁾ [B,N,D]"]
~~~

---

## 4. Conditioning

### 4.1 Timestep Embedding

t: [B] 先编码为多频率 sin-cos，再用 MLP：

\[
t:[B]\rightarrow s(t):[B,D]\rightarrow
e_t=\operatorname{MLP}(s(t)):[B,D].
\]

\[
s_{2i}(t)=\cos(t\omega_i),\qquad
s_{2i+1}(t)=\sin(t\omega_i).
\]

不同频率让模型区分噪声等级，MLP 学习如何把它变成 block control signal。

### 4.2 Class Conditioning 与 CFG

类别 embedding eᵧ: [B,D] 与 timestep embedding 相加：

\[
c=e_t+e_y,\qquad c:[B,D].
\]

Classifier-Free Guidance 训练时随机将 y 替换为 null label，采样时：

\[
\hat\epsilon_{\mathrm{cfg}}=
\hat\epsilon_{\mathrm{uncond}}+
s(\hat\epsilon_{\mathrm{cond}}-\hat\epsilon_{\mathrm{uncond}}).
\]

s 是 guidance scale，过大可能降低多样性。Position 是“在哪里”，timestep 是“噪声有多大”，class 是“生成什么”。

~~~mermaid
flowchart LR
  T["t [B]"] --> S["sin-cos"] --> TM["timestep MLP [B,D]"]
  Y["y [B]"] --> YE["class / null embedding [B,D]"]
  TM --> A["add"]
  YE --> A
  A --> C["c [B,D]"]
  C --> M["per-block shift / scale / gate"]
~~~

---

## 5. DiT Block

DiT block 是条件化 Pre-Norm Transformer：

\[
x\leftarrow x+g_1(c)\odot
\operatorname{MSA}(\operatorname{AdaLN}_1(x,c)),
\]

\[
x\leftarrow x+g_2(c)\odot
\operatorname{MLP}(\operatorname{AdaLN}_2(x,c)).
\]

### 5.1 Attention

对 X: [B,N,D]，头数 h，每头维度 dₕ = D/h：

\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V,
\]

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}\right)V.
\]

~~~text
Q/K/V:          [B,h,N,d_h]
QKᵀ:            [B,h,N,N]
attention:      [B,h,N,N]
merged output:  [B,N,D]
~~~

除以 √dₕ 防止点积过大导致 Softmax 饱和。DiT 使用双向全局 Attention，没有 causal mask。

~~~mermaid
flowchart LR
  X["X [B,N,D]"] --> QKV["linear QKV"]
  QKV --> R["reshape [B,h,N,dₕ]"]
  R --> S["QKᵀ/√dₕ [B,h,N,N]"]
  S --> SM["softmax"]
  SM --> V["weights × V"]
  V --> O["merge + projection [B,N,D]"]
~~~

### 5.2 MLP

Attention 做 token mixing，MLP 做 channel mixing：

\[
[B,N,D]\rightarrow[B,N,rD]\xrightarrow{\mathrm{GELU}}
[B,N,rD]\rightarrow[B,N,D].
\]

通常 r=4。

---

## 6. AdaLN-Zero

普通 LayerNorm：

\[
\operatorname{LN}(x)=
\frac{x-\mu(x)}{\sqrt{\sigma^2(x)+\varepsilon}}.
\]

AdaLN 由条件生成 shift 和 scale：

\[
\operatorname{AdaLN}(x,c)=
(1+\operatorname{scale}(c))\odot\operatorname{LN}(x)
+\operatorname{shift}(c).
\]

调制向量 [B,D] 广播为 [B,1,D]，所以同一图的所有 patch 在该 block 使用同一个 condition。

condition MLP 输出六组向量：

\[
(\Delta_1,\Gamma_1,g_1,\Delta_2,\Gamma_2,g_2)=f(c),
\qquad [B,6D].
\]

它们是 Attention 与 MLP 的 shift、scale、gate。将该 MLP 最后一层零初始化，则初始所有调制量为 0，两条 residual branch 关闭，block 近似 identity，梯度可沿 residual path 传播。Zero 不是把 LayerNorm 输出设为零。

~~~mermaid
flowchart TD
  C["c [B,D]"] --> M["SiLU + zero-init Linear"]
  M --> S["shift / scale / gate [B,D]"]
  X["x [B,N,D]"] --> LN["LayerNorm"]
  LN --> MOD["(1+scale)×LN(x)+shift"]
  S --> MOD
  MOD --> BR["Attention / MLP"]
  BR --> G["gate × branch"]
  S --> G
  X --> R["residual add"]
  G --> R
~~~

原论文比较 in-context token、cross-attention、AdaLN 和 AdaLN-Zero；固定训练预算下 AdaLN-Zero 的 ImageNet-256 FID 表现最好，因此用于主实验。[1]

---

## 7. Final Layer 与采样

最终 projection 和 unpatchify：

\[
[B,N,D]\rightarrow[B,N,p^2C_{\mathrm{out}}]
\rightarrow[B,C_{\mathrm{out}},H,W].
\]

原始 DiT 的 Cₒᵤₜ=2C；只预测噪声时 Cₒᵤₜ=C。Final projection 也可零初始化，让初始 prediction 接近 0。

~~~mermaid
flowchart TD
  Z["clean z₀"] --> T["sample t"]
  E["ε"] --> X["zₜ=√ᾱₜz₀+√(1-ᾱₜ)ε"]
  T --> X
  X --> D["DiT(zₜ,t,y)"]
  D --> P["ε̂"]
  E --> L["MSE"]
  P --> L
  L --> U["backprop"]
~~~

~~~mermaid
flowchart LR
  A["z_T ~ N(0,I)"] --> B["DiT"]
  B --> C["reverse scheduler"]
  C --> D["repeat until ẑ₀"]
  D --> E["VAE Decoder"]
  E --> F["image"]
~~~

DiT 提供 prediction，DDPM/DDIM scheduler 决定 latent 如何更新，不能把二者混为一谈。

---

## 8. Tensor Shape Flow

例：B=2、C=4、H=W=32、p=2、D=384、h=6，则 N=256、dₕ=64。learned variance 时 Cₒᵤₜ=8。

~~~mermaid
flowchart TD
  A["[B,4,32,32]"] --> B["PatchEmbed p=2"]
  B --> C["[B,256,384]"]
  T["t,y -> c [B,384]"] --> D["DiT Blocks × L"]
  C --> D
  D --> F["[B,256,384]"]
  F --> G["Final Linear"]
  G --> H["[B,256,2²×8]=[B,256,32]"]
  H --> I["Unpatchify"]
  I --> J["[B,8,32,32]"]
~~~

| 阶段 | Shape | 原因 |
| ---- | ---- | ---- |
| latent | [B,C,H,W] | 带噪 latent |
| token | [B,N,D] | N=HW/p² |
| Q/K/V | [B,h,N,dₕ] | D=hdₕ |
| attention | [B,h,N,N] | 每个 query 看全部 key |
| condition | [B,D] | 广播到 [B,1,D] |
| final patch | [B,N,p²Cₒᵤₜ] | token 还原 patch |
| prediction | [B,Cₒᵤₜ,H,W] | unpatchify |

---

## 9. Mini-DiT

以下代码只依赖 PyTorch，包含 PatchEmbed、TimestepEmbedder、Attention、MLP、DiTBlock、FinalLayer、DiT。

~~~python
import math
import torch
import torch.nn as nn


def pos2d(dim, grid):
    assert dim % 4 == 0
    freq = 1.0 / (10000 ** (torch.arange(dim // 4) / (dim // 4)))
    yy, xx = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    def enc(pos):
        a = pos.reshape(-1, 1).float() * freq.reshape(1, -1)
        return torch.cat([a.sin(), a.cos()], dim=1)
    return torch.cat([enc(yy), enc(xx)], dim=1)  # [N,D]


class PatchEmbed(nn.Module):
    # [B,C,H,W] -> [B,N,D]
    def __init__(self, c, d, p):
        super().__init__()
        self.proj = nn.Conv2d(c, d, kernel_size=p, stride=p)
    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    # [B] -> [B,D]
    def __init__(self, d, frequency_dim=256):
        super().__init__()
        self.f = frequency_dim
        self.mlp = nn.Sequential(nn.Linear(self.f, d), nn.SiLU(), nn.Linear(d, d))
    def forward(self, t):
        half = self.f // 2
        freq = torch.exp(-math.log(10000) *
                         torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freq[None, :]
        return self.mlp(torch.cat([a.cos(), a.sin()], dim=1))


class Attention(nn.Module):
    # [B,N,D] -> [B,N,D]
    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.qkv, self.proj = nn.Linear(d, 3*d), nn.Linear(d, d)
    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.h, self.dh)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        w = (q * self.dh ** -0.5) @ k.transpose(-2, -1)
        out = (w.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, d, ratio=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, ratio*d), nn.GELU(),
                                 nn.Linear(ratio*d, d))
    def forward(self, x):
        return self.net(x)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    # x [B,N,D], c [B,D] -> [B,N,D]
    def __init__(self, d, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn, self.mlp = Attention(d, heads), MLP(d)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6*d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=1)
        x = x + g1[:, None] * self.attn(modulate(self.n1(x), s1, sc1))
        return x + g2[:, None] * self.mlp(modulate(self.n2(x), s2, sc2))


class FinalLayer(nn.Module):
    # [B,N,D] -> [B,N,p*p*Cout]
    def __init__(self, d, p, cout):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2*d))
        self.linear = nn.Linear(d, p*p*cout)
        nn.init.zeros_(self.ada[-1].weight); nn.init.zeros_(self.ada[-1].bias)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)
    def forward(self, x, c):
        shift, scale = self.ada(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))


class DiT(nn.Module):
    def __init__(self, size=16, p=2, c=4, d=128, depth=2, heads=4,
                 classes=10, learn_sigma=True):
        super().__init__()
        assert size % p == 0 and d % 4 == 0
        self.size, self.p, self.g = size, p, size // p
        self.cout, self.classes = c * (2 if learn_sigma else 1), classes
        self.patch, self.time = PatchEmbed(c, d, p), TimestepEmbedder(d)
        self.label = nn.Embedding(classes + 1, d)  # final index is null
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(depth)])
        self.final = FinalLayer(d, p, self.cout)
        self.register_buffer("pos", pos2d(d, self.g)[None], persistent=False)
    def unpatchify(self, x):
        b, n, _ = x.shape
        assert n == self.g * self.g
        x = x.view(b, self.g, self.g, self.p, self.p, self.cout)
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, self.cout, self.size, self.size)
    def forward(self, x, t, y=None):
        b = x.shape[0]
        if y is None:
            y = torch.full((b,), self.classes, device=x.device, dtype=torch.long)
        x = self.patch(x) + self.pos                   # [B,N,D]
        c = self.time(t) + self.label(y)              # [B,D]
        for block in self.blocks:
            x = block(x, c)
        return self.unpatchify(self.final(x, c))


if __name__ == "__main__":
    model = DiT()
    x = torch.randn(2, 4, 16, 16)       # [B,C,H,W]
    t = torch.randint(0, 1000, (2,))    # [B]
    y = torch.randint(0, 10, (2,))      # [B]
    print(model(x, t, y).shape)          # torch.Size([2,8,16,16])
~~~

输出为 [2,8,16,16]，8 是 learned variance 的 2C。将 learn_sigma=False 可得到 [2,4,16,16]。AdaLN gate 与 FinalLayer projection 零初始化，刚创建的模型输出接近零是预期行为。

---

## 10. DiT vs ViT vs U-Net

| 维度 | U-Net denoiser | ViT | DiT |
| ---- | ---- | ---- | ---- |
| 目标 | denoising | 分类/表征 | denoising |
| 基础单元 | CNN + multi-scale skip | Transformer | Transformer |
| 空间先验 | 强：局部、多尺度 | 弱 | 弱 |
| 全局上下文 | 需堆层或加 attention | 原生 | 原生 |
| diffusion condition | time/cross-attention | 无必需设计 | AdaLN-Zero |
| 输出 | 同分辨率 | task head | patch prediction |

~~~mermaid
flowchart LR
  U["U-Net"] --> A["locality + multi-scale prior"]
  V["ViT"] --> B["general token backbone"]
  D["DiT"] --> C["Transformer denoiser + condition"]
  C --> E["depth / width / token scaling<br/>at N² attention cost"]
~~~

DiT 的核心优势是 scaling path，不是“Transformer 天然优于 CNN”。U-Net 的归纳偏置在资源受限时很有价值；DiT 适合在大数据、大模型和大 compute 下沿 depth、width、token 数扩展。

---

## 11. 原论文设计与 Scaling

以下配置来自 DiT 原论文 Table 1：[1]

| 配置 | depth | hidden size | heads | 参数量 |
| ---- | ----: | ----: | ----: | ----: |
| DiT-S | 12 | 384 | 6 | 33M |
| DiT-B | 12 | 768 | 12 | 130M |
| DiT-L | 24 | 1024 | 16 | 458M |
| DiT-XL | 28 | 1152 | 16 | 675M |

后缀 /2、/4、/8 是 patch size。例如 DiT-XL/2 是 XL backbone 且 p=2。

原论文在 class-conditional ImageNet 256 latent diffusion 设置中的关键结论：

- 增大 model size 与 token 数通常带来更低 FID；
- AdaLN-Zero 在比较的四种 condition 注入方式中表现最佳；
- DiT-XL/2 有 675M 参数、单次前向约 119 GFLOPs；配合 CFG，论文报告 ImageNet-256 FID 为 2.27。[1]

这些数据绑定原论文的 VAE、训练预算、采样协议和 CFG，不能脱离实验条件横向比较。后续 text-to-image、video、joint attention、flow matching 模型可以沿用 Transformer denoiser 思路，但不应都归为原始 DiT。

---

## 12. 常见误区与 Cheat Sheet

### 常见误区

1. DiT 是 denoiser backbone，不是 diffusion algorithm。
2. timestep embedding 不等于 2D positional embedding。
3. AdaLN-Zero 不等于把 LayerNorm 输出置零。
4. patch 越小不必然越好，Attention 按 N² 增长。
5. 2C 输出是 learned variance 的选择，不是所有 DiT 必须使用。
6. CFG 需要 conditional/unconditional prediction 的组合。
7. Transformer 并非每个 diffusion 任务都优于 U-Net。

### Cheat Sheet

~~~text
image -> VAE -> noisy latent [B,C,H,W]
      -> Patchify [B,N,p²C] -> Embed + position [B,N,D]
      -> DiT Block × L:
           AdaLN-Zero(c) -> MSA -> gated residual
           AdaLN-Zero(c) -> MLP -> gated residual
      -> Final [B,N,p²Cout] -> Unpatchify [B,Cout,H,W]
      -> noise / variance prediction -> scheduler sampling
~~~

10 个关键点：N=HW/p²；Attention 是 [B,h,N,N]；condition 是 [B,D]；调制广播为 [B,1,D]；AdaLN-Zero 输出六组向量；gate 初始为零；Attention 做 token mixing；MLP 做 channel mixing；Final Layer 投影回 patch；DiT 的核心贡献是可扩展 Transformer denoiser。

## 参考资料

1. Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers*. ICCV 2023. [arXiv:2212.09748](https://arxiv.org/abs/2212.09748). DiT 原论文、AdaLN-Zero、Table 1 与 ImageNet-256 实验。
2. Ho, J., Jain, A. & Abbeel, P. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239).
3. Dosovitskiy, A. et al. *An Image is Worth 16x16 Words*. ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929).
4. Rombach, R. et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752).
