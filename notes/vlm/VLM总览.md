# VLM 总览：VAE、ViT、DDPM、DiT、CLIP 的关联

> 五者并非同一类模型：VAE 负责压缩与解码，ViT 是视觉骨干，DDPM 定义扩散过程，DiT 是 Transformer 去噪器，CLIP 负责图文语义对齐。

## 关联总览图

> 当前站点的 Mermaid 渲染器未必支持思维导图语法，这里使用兼容性更好的 flowchart 表达相同的知识结构。

~~~mermaid
flowchart TD
  ROOT[视觉与多模态模型]
  ROOT --> REP[图像表示]
  ROOT --> GEN[图像生成]
  ROOT --> ALIGN[图文对齐]
  ROOT --> COMBO[典型组合]

  REP --> VAE[VAE<br/>image ↔ latent<br/>压缩与解码]
  REP --> VIT[ViT<br/>image → patch tokens<br/>视觉骨干]

  GEN --> DDPM[DDPM<br/>前向加噪 / 反向去噪<br/>定义训练与采样过程]
  GEN --> DIT[DiT<br/>Transformer denoiser<br/>预测噪声]

  ALIGN --> CLIP[CLIP<br/>Image Encoder + Text Encoder<br/>共享语义空间]

  COMBO --> LD[Latent Diffusion<br/>VAE + DDPM + denoiser]
  COMBO --> DG[DiT Generation<br/>VAE latent + DDPM + DiT]
  COMBO --> MU[多模态理解<br/>ViT features + CLIP alignment]

  VAE --> LD
  DDPM --> LD
  VAE --> DG
  DDPM --> DG
  DIT --> DG
  VIT --> MU
  CLIP --> MU
~~~

## 1. 五者分别负责什么

| 模型/概念 | 本质 | 输入到输出 | 主要用途 |
| ---- | ---- | ---- | ---- |
| VAE | 表示学习与压缩 | image ↔ latent | 将高分辨率图像压进更小空间 |
| ViT | 视觉 backbone | image → visual features | 分类、检索、视觉编码 |
| DDPM | 扩散概率过程 | noise ↔ sample | 定义加噪、去噪训练与采样 |
| DiT | Transformer denoiser | noisy latent → noise prediction | 替代 U-Net 做扩散去噪 |
| CLIP | 图文对比学习模型 | image/text → shared embeddings | 检索、zero-shot 分类、图文对齐 |

最短记忆：

~~~text
VAE：把图片压小、再还原
ViT：把图片看成 patch token
DDPM：学会从噪声还原样本
DiT：用 Transformer 执行去噪
CLIP：让图片和文字落在同一语义空间
~~~

## 2. 生成主线：VAE + DDPM + DiT

### VAE：决定在哪个空间生成

高分辨率图片直接做扩散或全局 Attention 成本很高。VAE 将 image 编码为更小的 latent：

\[
z=E_{\mathrm{VAE}}(x),
\qquad
x\approx D_{\mathrm{VAE}}(z).
\]

扩散模型可在 latent space 中工作，生成结束后再由 Decoder 恢复图片。

### DDPM：定义如何加噪和去噪

\[
x_t=
\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I).
\]

DDPM 定义训练和采样的概率过程，但不规定去噪网络必须是 U-Net 或 DiT。

### DiT：负责预测应该去掉什么噪声

DiT 将带噪 latent 变成 patch token，再用 Transformer 预测噪声：

\[
[B,C,H,W]\rightarrow[B,N,D]
\rightarrow[B,C,H,W].
\]

~~~mermaid
flowchart LR
  I["image"] --> E["VAE Encoder"]
  E --> Z0["clean latent"]
  Z0 --> N["DDPM forward noise"]
  N --> ZT["noisy latent"]
  ZT --> D["DiT predicts noise"]
  D --> R["DDPM reverse step"]
  R --> ZH["generated latent"]
  ZH --> DEC["VAE Decoder"]
  DEC --> O["generated image"]
~~~

关系可以记成：

~~~text
VAE：决定生成空间
DDPM：定义加噪与反向去噪过程
DiT：作为网络估计噪声
~~~

## 3. 理解主线：ViT + CLIP

### ViT：图像如何进入 Transformer

ViT 将 image 切为 p×p patch：

\[
[B,C,H,W]\rightarrow[B,N,p^2C]\rightarrow[B,N,D].
\]

ViT 提取全局图像特征或 patch feature。它本身不要求图文对齐，也不负责图像生成，是通用视觉 backbone。

### CLIP：图片如何与文字对齐

\[
i=E_{\mathrm{image}}(image),
\qquad
t=E_{\mathrm{text}}(text).
\]

归一化后计算图文相似度：

\[
S_{ij}=\frac{\hat i_i^\top\hat t_j}{\tau}.
\]

CLIP 的 Image Encoder 可以是 ViT，也可以是 ResNet。因此常见关系是：ViT 提取图像特征，CLIP 让该特征与文本特征落在同一语义空间。

~~~mermaid
flowchart LR
  I["image"] --> VE["ViT or ResNet"]
  VE --> IV["image embedding"]
  T["text"] --> TE["Text Transformer"]
  TE --> TV["text embedding"]
  IV --> S["cosine similarity"]
  TV --> S
  S --> O["retrieval / zero-shot classification"]
~~~

## 4. 两条主线如何相交

~~~mermaid
flowchart TD
  A["视觉表示"] --> VAE["VAE: image ↔ latent"]
  A --> VIT["ViT: image → visual tokens"]
  B["图像生成"] --> DDPM["DDPM: noise ↔ sample"]
  DDPM --> DIT["DiT: Transformer denoiser"]
  VAE --> DIT
  C["图文理解"] --> CLIP["CLIP: image/text alignment"]
  VIT --> CLIP
  DIT --> GEN["generated image"]
  CLIP -. "后续系统可提供条件或评价" .-> GEN
~~~

- VAE、DDPM、DiT 常组合为 latent diffusion generation；
- ViT 常作为 CLIP 的 Image Encoder，也启发 DiT 的 patch-token 设计；
- DiT 与 CLIP 都可用 Transformer，但任务不同：DiT 做去噪生成，CLIP 做图文对齐；
- CLIP 不是 DDPM 或 DiT 的必需组件。具体生成系统使用哪种条件编码器，取决于模型设计。

## 5. 常见组合速查

| 系统 | 典型组合 | 模块分工 |
| ---- | ---- | ---- |
| Latent Diffusion | VAE + DDPM + denoiser | VAE 压缩；DDPM 定义过程；denoiser 去噪 |
| DiT Generation | VAE + DDPM + DiT | 在 latent 上用 Transformer 去噪 |
| CLIP Retrieval | ViT/ResNet + Text Transformer | 图像与文字编码到共享空间 |
| VLM | ViT + LLM 或 Q-Former | ViT 提取视觉 token，LLM 理解或生成 |

## 6. 常见误区

1. DDPM 不等于 DiT：前者是扩散过程，后者是去噪网络。
2. DiT 不等于 ViT：DiT 借鉴 patch token，但目标是条件去噪而不是分类。
3. VAE 不等于 Diffusion：VAE 负责压缩/解码，Diffusion 在其表示空间生成。
4. CLIP 不等于图像生成器：它主要输出 embedding 与相似度。
5. CLIP 不一定使用 ViT：原始 CLIP 也支持 ResNet。
6. 不是所有文生图系统都必须使用 CLIP。

## Cheat Sheet

~~~text
生成链路：
image -> VAE -> latent -> DDPM process -> DiT denoiser -> latent -> VAE -> image

理解链路：
image -> ViT -> image embedding
text -> Text Transformer -> text embedding
image embedding <-> text embedding -> CLIP similarity

一句话：
VAE 管空间，DDPM 管过程，DiT 管去噪，ViT 管视觉 token，CLIP 管图文对齐。
~~~

## 相关笔记

- VAE：[VAE.md](../generative/VAE.md)
- DDPM：[DDPM.md](../generative/DDPM.md)
- DiT：[DiT.md](../generative/DiT.md)
- ViT：ViT.md
- CLIP：CLIP.md
