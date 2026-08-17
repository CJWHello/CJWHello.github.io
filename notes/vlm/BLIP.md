# BLIP-2 学习笔记：用 Q-Former 连接视觉模型与 LLM

> BLIP-2（Bootstrapping Language-Image Pre-training 2）连接冻结的 Vision Encoder 与冻结的 LLM，中间只训练 Q-Former 和投影层。它的重点是让 LLM 能看图后生成描述、回答问题和对话。

本文以最经典、最常用的 BLIP-2 为主。BLIP-1 是前身，核心是 ITC、ITM、LM 与 CapFilt；BLIP-2 的关键是 Q-Former 桥接两个冻结模型。

## 目录

- [1. BLIP-2 解决什么问题](#1-blip-2-解决什么问题)
- [2. 整体结构](#2-整体结构)
- [3. Q-Former](#3-q-former)
- [4. 两阶段训练](#4-两阶段训练)
- [5. 计算与 Tensor Shape](#5-计算与-tensor-shape)
- [6. BLIP-2 与 CLIP](#6-blip-2-与-clip)
- [7. 推理与应用](#7-推理与应用)
- [8. 局限与面试](#8-局限与面试)
- [9. Cheat Sheet](#9-cheat-sheet)

---

## 1. BLIP-2 解决什么问题

Vision Encoder 擅长提取图像特征，LLM 擅长理解和生成语言，但直接端到端训练二者成本很高，且它们的 hidden size、输入形式、训练目标并不相同。

BLIP-2 的做法：

1. 冻结预训练 Vision Encoder，保留视觉知识；
2. 冻结预训练 LLM，保留语言和生成能力；
3. 训练 Q-Former，从视觉 token 选取语言任务需要的信息；
4. 将选出的视觉 token 投影为 LLM 能理解的 soft visual prompt。

这把大部分训练成本集中在桥接层，而非重新训练两个大模型。

~~~mermaid
flowchart LR
  I["image"] --> VE["frozen Vision Encoder"]
  VE --> V["visual tokens"]
  Q["learnable query tokens"] --> QF["trainable Q-Former"]
  V --> QF
  QF --> P["visual prompt projection"]
  P --> L["frozen LLM"]
  T["question / text prompt"] --> L
  L --> O["caption / answer / dialogue"]
~~~

---

## 2. 整体结构

主链路可写为：

\[
V=E_{\mathrm{vision}}(image),
\]

\[
Q_{\mathrm{out}}=Q\text{-Former}(Q,V),
\]

\[
P=Q_{\mathrm{out}}W_{\mathrm{proj}},
\qquad
answer=LLM([P;\,text\ prompt]).
\]

其中 V 是冻结 Vision Encoder 输出，Q 是 learnable queries，Qout 是筛选后的视觉语言 token，P 是投影到 LLM embedding space 的连续视觉 prompt。

~~~mermaid
flowchart TD
  A["image [B,3,H,W]"] --> B["frozen ViT"]
  B --> C["vision tokens [B,Nv,Dv]"]
  D["queries [B,Nq,Dq]"] --> E["Q-Former"]
  C --> E
  E --> F["Q output [B,Nq,Dq]"]
  F --> G["projection"]
  G --> H["visual prompt [B,Nq,Dllm]"]
  I["text prompt"] --> J["text embedding"]
  H --> K["concat visual + text"]
  J --> K
  K --> L["frozen LLM"]
~~~

Q-Former 用固定数量 Nq 的 query token 作为信息瓶颈：不把所有视觉 token 直接塞进 LLM，而是先提取与语言任务最相关的部分。这同时降低 LLM 上下文成本。

---

## 3. Q-Former

### 3.1 它是什么

Q-Former 是 Querying Transformer。它包含一组可学习 query token，原论文使用 32 个。这些 query 类似可学习的问题，从图像 token 中主动读取不同视觉信息。

Q-Former 的关键操作是 query 对视觉 token 的 Cross-Attention：

\[
Q_h=QW_Q,\qquad K_h=VW_K,\qquad V_h=VW_V,
\]

\[
\operatorname{CrossAttn}(Q,V)=
\operatorname{softmax}
\left(\frac{Q_hK_h^\top}{\sqrt{d_h}}\right)V_h.
\]

视觉 token V 是 Key/Value，learnable queries Q 是 Query。不同 query 可学到不同的关注模式，例如物体、属性、动作或背景。

~~~mermaid
flowchart LR
  Q["queries [B,Nq,Dq]"] --> S["Self-Attention"]
  S --> C["Cross-Attention"]
  V["vision tokens [B,Nv,Dv]"] --> C
  C --> M["MLP"]
  M --> O["selected visual tokens [B,Nq,Dq]"]
~~~

### 3.2 为什么不是平均池化或普通 Projector

平均池化让所有图像区域等权压缩；linear projector 只能改维度。Q-Former 能根据任务学习选择哪些区域值得传给 LLM，同时把大量视觉 token 压缩为固定数量 Nq 个 token。

| 问题 | Q-Former 的作用 |
| ---- | ---- |
| Vision Encoder 与 LLM 维度不同 | projection 映射到 LLM embedding space |
| 全量视觉 token 太多 | 用 Nq 个 query 压缩 |
| 两个冻结模型目标不同 | 学习视觉信息到语言任务的接口 |

---

## 4. 两阶段训练

### 4.1 第一阶段：Vision-Language Representation Learning

冻结 Vision Encoder，训练 Q-Former。BLIP-2 使用三种互补目标：

| 目标 | 全称 | 作用 |
| ---- | ---- | ---- |
| ITC | Image-Text Contrastive | 图文全局对齐 |
| ITM | Image-Text Matching | 判断图文是否匹配 |
| ITG | Image-grounded Text Generation | 根据图像生成文字 |

ITC 对比学习。图片 i 与文本 j 的分数：

\[
s_{ij}=\frac{\hat v_i^\top\hat t_j}{\tau}.
\]

图到文、文到图各做一次 Cross-Entropy：

\[
\mathcal L_{\mathrm{ITC}}=
\frac{1}{2}\left(
\operatorname{CE}(S,\mathrm{diag})+
\operatorname{CE}(S^\top,\mathrm{diag})
\right).
\]

ITM 训练 match / not-match 分类器，通常采样 hard negatives，也就是很像但实际不匹配的图文对。ITG 用语言模型损失让 query token 对生成有用：

\[
\mathcal L_{\mathrm{ITG}}=
-\sum_{t=1}^{T}\log P(w_t\mid w_{<t},Q_{\mathrm{out}},image).
\]

### 4.2 第二阶段：Vision-to-Language Generative Learning

冻结 Vision Encoder 和 LLM，仅训练 Q-Former 与 projection。Q-Former 输出被映射为 LLM 视觉前缀：

\[
P=Q_{\mathrm{out}}W_{\mathrm{proj}}
\in\mathbb{R}^{B\times N_q\times D_{\mathrm{llm}}}.
\]

若文本 prompt embedding 是 \(T\in\mathbb{R}^{B\times L\times D_{\mathrm{llm}}}\)，LLM 输入为：

\[
X_{\mathrm{LLM}}=[P;T]
\in\mathbb{R}^{B\times(N_q+L)\times D_{\mathrm{llm}}}.
\]

训练目标是答案的 next-token loss：

\[
\mathcal L_{\mathrm{LM}}=
-\sum_{r=1}^{R}\log P(a_r\mid a_{<r},P,prompt).
\]

视觉 prompt 是连续向量，不是 tokenizer 产生的文字 token。

~~~mermaid
flowchart TD
  I["image"] --> V["frozen Vision Encoder"]
  V --> Q["trainable Q-Former"]
  Q --> P["trainable projection"]
  P --> X["soft visual prompt"]
  T["question text"] --> C["text embedding"]
  X --> L["concat -> frozen LLM"]
  C --> L
  L --> A["next-token loss"]
  A --> U["update Q-Former + projection"]
~~~

---

## 5. 计算与 Tensor Shape

### 5.1 一次前向计算

假设：

- B=2；
- Vision Encoder 输出 Nv=257、Dv=1024；
- query 数 Nq=32，Q-Former hidden size Dq=768；
- LLM embedding size Dllm=4096；
- 用户问题长度 L=16。

~~~text
image:                  [2,3,H,W]
vision tokens:          [2,257,1024]
learnable queries:      [2,32,768]
Q-Former output:        [2,32,768]
projection:             [768,4096]
visual prompt:          [2,32,4096]
text prompt embedding:  [2,16,4096]
LLM input:              [2,48,4096]
~~~

projection 的参数量约为：

\[
768\times4096+4096=3,149,824.
\]

这只是桥接层的一部分，远小于从头训练一个数十亿参数 LLM。

### 5.2 Cross-Attention 计算

若有 12 个 attention heads，attention score 的 shape 是：

\[
[B,h,N_q,N_v]=[2,12,32,257].
\]

元素数量：

\[
2\times12\times32\times257=197,376.
\]

Q-Former 将 257 个视觉 token 压缩为 32 个视觉 prompt，后续 LLM 处理的上下文更短。

### 5.3 生成训练例子

图片是一只狗在草地上奔跑，prompt 是 “Describe the image.”，目标答案为：

~~~text
a dog is running on the grass
~~~

teacher forcing 下，模型计算每个目标 token 的概率并相加负对数。若某个正确 token 概率为 0.8，则该位置损失为：

\[
-\log(0.8)\approx0.223.
\]

梯度只更新 Q-Former 和 projection，使 visual prompt 更容易被冻结 LLM 解释。

---

## 6. BLIP-2 与 CLIP

| 维度 | CLIP | BLIP-2 |
| ---- | ---- | ---- |
| 主要目标 | 图文对齐、检索、zero-shot 分类 | 图像条件语言理解与生成 |
| 核心结构 | Image Encoder + Text Encoder 双塔 | Frozen Vision Encoder + Q-Former + Frozen LLM |
| 图文交互 | 编码后算 embedding 相似度 | Q-Former Cross-Attention，再交给 LLM |
| 输出 | 相似度或全局 embedding | caption、VQA answer、对话 |
| 训练主目标 | 图文对比学习 | ITC、ITM、ITG，再接 LM |
| 检索效率 | 高，向量可离线缓存 | 需要 LLM decode，成本较高 |

一句话：**CLIP 擅长回答“图片和哪段文字最像”，BLIP-2 擅长回答“看着图片，把问题回答出来”。**

CLIP 适合百万级图文检索，因为两侧 embedding 可以预计算；BLIP-2 需要逐 token 生成，适合 caption、VQA 和视觉对话。两者互补，实际系统可用 CLIP 召回候选，再用 BLIP-2 生成解释。

~~~mermaid
flowchart LR
  I1["image"] --> C1["CLIP Image Encoder"]
  T1["text"] --> C2["CLIP Text Encoder"]
  C1 --> CS["cosine similarity"]
  C2 --> CS
  I2["image"] --> V["BLIP-2 Vision Encoder"]
  V --> Q["Q-Former"]
  Q --> L["LLM"]
  T2["question"] --> L
  L --> A["generated answer"]
~~~

---

## 7. 推理与应用

- 图像描述：视觉 prompt 加入 “Describe this image.”，LLM 生成 caption。
- 视觉问答：图片与问题一起输入，LLM 生成开放式答案。
- 多轮图像对话：视觉 prompt 与历史对话共同作为上下文。
- 检索增强生成：先用 CLIP 快速召回，再用 BLIP-2 解释或问答。

---

## 8. 局限与面试

### 局限

- Q-Former 是信息瓶颈，过少 query 可能漏掉小物体和细节；
- LLM 可能产生幻觉，语言流畅不等于图像证据充分；
- OCR、计数、空间关系能力受 Vision Encoder、数据和分辨率限制；
- 逐 token decode 不适合替代 CLIP 的大规模实时检索；
- 冻结大模型省成本，也限制端到端联合适配。

### 面试常问

**1. BLIP-2 为什么冻结 Vision Encoder 和 LLM？**

复用两个大模型已有能力，减少训练参数、显存和数据需求。Q-Former 专门学习两种表征之间的接口。

**2. Q-Former 和普通 projector 有什么区别？**

projector 只改维度；Q-Former 用 learnable query 和 Cross-Attention 主动选择图像信息，再投影给 LLM。

**3. 为什么不把全部视觉 token 直接喂给 LLM？**

视觉 token 多会占用 LLM 上下文并增加每层 Attention 成本。Q-Former 用固定 Nq 个 token 压缩视觉信息。

**4. BLIP-2 和 CLIP 哪个适合图文检索？**

大规模检索优先 CLIP，因为 embedding 可离线缓存并快速做相似度搜索。BLIP-2 更适合需要自然语言输出的 VQA、caption 和视觉对话。

**5. ITC、ITM、ITG 为什么都需要？**

ITC 学全局对齐，ITM 学细粒度匹配与 hard negatives，ITG 让 query token 对语言生成有用，三者互补。

---

## 9. Cheat Sheet

~~~text
image -> frozen Vision Encoder -> visual tokens [B,Nv,Dv]
learnable queries [B,Nq,Dq] + visual tokens
  -> trainable Q-Former -> selected visual tokens [B,Nq,Dq]
  -> projection -> soft visual prompt [B,Nq,Dllm]
  -> prepend to text prompt -> frozen LLM -> generated answer

Stage 1: frozen Vision Encoder + train Q-Former
         ITC + ITM + ITG
Stage 2: frozen Vision Encoder + frozen LLM
         train Q-Former + projection with LM loss
~~~

- BLIP-2 的关键是 Q-Former 桥接冻结模型。
- Query token 是可学习的信息查询器，不是文字 token。
- CLIP 做相似度，BLIP-2 做生成；前者快，后者表达能力更强。
- Nq 是视觉细节与 LLM 上下文成本的关键旋钮。
- 生成结果要警惕视觉幻觉。

## 参考资料

1. Li, J. et al. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597).
2. Li, J. et al. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. ICML 2022. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086).
3. Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020).
