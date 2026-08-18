# BLIP 学习笔记

> BLIP（Bootstrapping Language-Image Pre-training）是一类视觉语言预训练模型，目标是同时支持图文理解和文本生成。

本文分为两个部分：

- **BLIP-1**：统一图文检索、匹配和生成，并用 CapFilt 清洗网页图文数据；
- **BLIP-2**：用 Q-Former 连接冻结的 Vision Encoder 与 LLM，是目前更常被讨论的 BLIP 结构。

## 目录

- [第一部分：BLIP-1](#第一部分blip-1)
- [第二部分：BLIP-2](#第二部分blip-2)
- [三、BLIP 与 CLIP 对比](#三blip-与-clip-对比)
- [四、计算示例](#四计算示例)
- [五、面试速记](#五面试速记)

---

## 第一部分：BLIP-1

### 1. BLIP-1 解决什么问题

网页图文数据量大，但常有图片与标题不匹配、描述过短或含噪的问题。与此同时，CLIP 主要输出图文相似度，不负责生成完整文本。

BLIP-1 的目标是用一套视觉语言模型同时完成：

- 图文检索；
- 图文匹配；
- 图像描述；
- 视觉问答。

### 2. BLIP-1 结构

~~~mermaid
flowchart TD
  I["image"] --> IE["Image Encoder"]
  T["text"] --> TE["Text Encoder"]
  IE --> ITC["ITC: global image feature"]
  TE --> ITC
  IE --> ME["Multimodal Encoder"]
  T --> ME
  ME --> ITM["ITM: match / not match"]
  IE --> MD["Multimodal Decoder"]
  MD --> LM["LM: generate caption"]
~~~

BLIP-1 根据任务使用三种形态：

| 形态 | 图像与文本关系 | 任务 |
| ---- | ---- | ---- |
| Image Encoder + Text Encoder | 两侧独立编码 | ITC、图文检索 |
| Multimodal Encoder | Cross-Attention 交互 | ITM、VQA 理解 |
| Multimodal Decoder | 图像作为条件，自回归生成 | 图像描述、文本生成 |

### 3. 三个训练目标

**ITC（Image-Text Contrastive）**：让匹配的图文 embedding 更接近，不匹配的更远，适合全局检索。

**ITM（Image-Text Matching）**：将图像和文本放进 Multimodal Encoder，通过二分类判断是否匹配。由于有 Cross-Attention，它能学习更细的局部对应关系。

**LM（Language Modeling）**：图像作为条件，按顺序预测下一个 token：

\[
\mathcal{L}_{\mathrm{LM}}
=-\sum_{t=1}^{T}
\log P(w_t\mid w_{<t},image).
\]

三个目标分别对应“全局对齐、细粒度匹配、文本生成”。

### 4. CapFilt

CapFilt（Captioning and Filtering）是 BLIP-1 的重要数据创新：

1. Captioner 根据网页图片生成新的描述；
2. Filter 判断原始文本或生成文本是否与图片匹配；
3. 删除低质量图文对，保留更干净的数据；
4. 用清洗后的数据继续预训练。

~~~mermaid
flowchart LR
  A["noisy web image-text pairs"] --> B["Captioner generates captions"]
  A --> C["Filter scores image-text match"]
  B --> C
  C --> D["clean image-text data"]
  D --> E["train BLIP"]
~~~

> 它的核心思想是：用模型辅助清洗数据，降低人工标注和网页噪声的影响。

### 5. BLIP-1 的局限

- 图像、文本编码器和多模态模块通常需要联合训练，成本较高；
- 架构与大模型耦合较强，不能直接复用一个现成的 LLM；
- 模型的生成能力主要由自身的 Multimodal Decoder 提供，语言知识规模有限。

这些问题引出了 BLIP-2。

---

## 第二部分：BLIP-2

### 1. 核心思想

> BLIP-2 不重新训练完整 Vision Encoder 和 LLM，而是训练一个轻量的 Q-Former：

~~~mermaid
flowchart LR
  I["image"] --> V["frozen Vision Encoder"]
  V --> VT["visual tokens"]
  Q["learnable query tokens"] --> QF["trainable Q-Former"]
  VT --> QF
  QF --> P["projection"]
  P --> VP["soft visual prompt"]
  VP --> L["frozen LLM"]
  T["question / prompt"] --> L
  L --> O["caption / answer"]
~~~

一句话：**BLIP-2 = 冻结视觉模型 + Q-Former + 冻结大语言模型。**

这样做的原因：

- 复用 Vision Encoder 已学到的视觉表示；
- 复用 LLM 已学到的语言能力；
- 用 Q-Former 解决两种模态的接口问题；
- 大幅减少需要更新的参数。

### 2. Q-Former 做什么

Q-Former 使用一组可学习的 query token，从视觉 token 中提取语言任务相关的信息。它不是简单的平均池化，而是通过 Cross-Attention 主动读取视觉特征：

\[
Q_h=QW_Q,\qquad K_h=VW_K,\qquad V_h=VW_V,
\]

\[
\operatorname{CrossAttn}(Q,V)
=\operatorname{softmax}
\left(\frac{Q_hK_h^\top}{\sqrt{d_h}}\right)V_h.
\]

Q 是 query token，V 是 Vision Encoder 输出的视觉 token。每个 query 可以学习关注不同区域或属性。

~~~mermaid
flowchart LR
  Q["query tokens [B,Nq,Dq]"] --> SA["Self-Attention"]
  SA --> CA["Cross-Attention"]
  V["vision tokens [B,Nv,Dv]"] --> CA
  CA --> M["MLP"]
  M --> O["Q-Former output [B,Nq,Dq]"]
~~~

Q-Former 的价值：

| 问题 | 解决方式 |
| ---- | ---- |
| Vision 与 LLM 维度不同 | projection 映射维度 |
| 视觉 token 数太多 | Nq 个 query 压缩 |
| 视觉表示不适合语言生成 | 通过训练学习视觉到语言的接口 |

### 3. BLIP-2 两阶段训练

#### 阶段一：Vision-Language Representation Learning

冻结 Vision Encoder，训练 Q-Former，使用三个目标：

| 目标 | 作用 |
| ---- | ---- |
| ITC | 全局图文对齐 |
| ITM | 细粒度图文匹配 |
| ITG | 图像条件文本生成 |

ITC 的相似度可写为：

\[
s_{ij}=\frac{\hat v_i^\top\hat t_j}{\tau}.
\]

ITM 使用 match / not-match 分类；ITG 使用自回归语言损失，让 query token 学会提供生成所需的视觉信息。

#### 阶段二：Vision-to-Language Generative Learning

冻结 Vision Encoder 和 LLM，只训练 Q-Former 与 projection。Q-Former 输出先映射到 LLM 的 embedding size：

\[
P=Q_{\mathrm{out}}W_{\mathrm{proj}}
\in\mathbb{R}^{B\times N_q\times D_{\mathrm{llm}}}.
\]

P 是连续的 soft visual prompt，与文本 prompt embedding 拼接后输入 LLM：

\[
X_{\mathrm{LLM}}=[P;T]
\in\mathbb{R}^{B\times(N_q+L)\times D_{\mathrm{llm}}}.
\]

训练目标是答案的 next-token prediction：

\[
\mathcal{L}_{\mathrm{LM}}
=-\sum_{r=1}^{R}
\log P(a_r\mid a_{<r},P,prompt).
\]

~~~mermaid
flowchart TD
  A["image"] --> B["frozen Vision Encoder"]
  B --> C["Q-Former"]
  C --> D["projection"]
  D --> E["visual prompt"]
  F["question text"] --> G["text prompt"]
  E --> H["concat"]
  G --> H
  H --> I["frozen LLM"]
  I --> J["next-token loss"]
  J --> K["update Q-Former + projection"]
~~~

---

## 三、BLIP 与 CLIP 对比

| 维度 | CLIP | BLIP-1 | BLIP-2 |
| ---- | ---- | ---- | ---- |
| 核心结构 | Image/Text 双塔 | Encoder + Multimodal Encoder/Decoder | Vision Encoder + Q-Former + LLM |
| 主要输出 | 相似度、embedding | 匹配、caption | caption、VQA、对话 |
| 主要训练 | 对比学习 | ITC + ITM + LM | ITC/ITM/ITG + LM |
| 是否能生成 | 不擅长直接生成 | 可以 | 可以，且借助 LLM |
| 图文交互 | 编码后相似度 | Cross-Attention | Q-Former Cross-Attention |
| 检索效率 | 高，可离线缓存向量 | 中等 | 生成成本较高 |
| 核心优势 | 快速对齐和检索 | 统一理解与生成、CapFilt | 低成本连接大视觉模型与 LLM |

记忆方式：

- **CLIP**：图片和文字是否相似？
- **BLIP-1**：图片和文字是否匹配？能否生成描述？
- **BLIP-2**：如何把图片信息交给 LLM，让它回答问题？

实际系统可以先用 CLIP 做大规模召回，再用 BLIP-2 对候选图片进行问答或解释。

---

## 四、计算示例

假设：

- Vision Encoder 输出 257 个视觉 token，每个 1024 维；
- Q-Former 使用 32 个 query，hidden size 为 768；
- LLM embedding size 为 4096；
- batch size 为 2，问题长度为 16。

Tensor Shape 流程：

~~~text
vision tokens:         [2,257,1024]
query tokens:          [2,32,768]
Q-Former output:       [2,32,768]
projection matrix:     [768,4096]
visual prompt:         [2,32,4096]
text prompt:           [2,16,4096]
LLM input:             [2,48,4096]
~~~

projection 参数量为：

\[
768\times4096+4096=3,149,824.
\]

若有 12 个 attention heads，Q-Former 的 Cross-Attention score shape 为：

\[
[B,h,N_q,N_v]=[2,12,32,257],
\]

共有：

\[
2\times12\times32\times257=197,376
\]

个分数元素。

生成例子：图片是一只狗在草地上奔跑，目标答案为：

~~~text
a dog is running on the grass
~~~

若某个正确 token 的预测概率为 0.8，则该 token 的负对数损失为：

\[
-\log(0.8)\approx0.223.
\]

---

## 五、面试速记

**BLIP-1 的核心是什么？**

统一图文理解与生成，联合使用 ITC、ITM、LM，并通过 CapFilt 清洗网页图文数据。

**BLIP-2 的核心是什么？**

冻结 Vision Encoder 和 LLM，只训练 Q-Former 与 projection，用少量 query token 把视觉信息转成 LLM 能理解的 soft prompt。

**Q-Former 和普通 projector 的区别？**

Projector 只负责改维度；Q-Former 通过 learnable query 和 Cross-Attention 主动选择视觉信息。

**为什么 CLIP 检索更快？**

CLIP 两侧可以独立编码并缓存 embedding，查询时只需计算相似度；BLIP-2 需要 LLM 逐 token 生成。

**BLIP-2 的主要局限？**

Q-Former 可能丢失细节，LLM 可能产生视觉幻觉，OCR、计数和复杂空间关系仍不稳定。

## Cheat Sheet

~~~text
BLIP-1:
image/text -> encoders
          -> ITC: global alignment
          -> ITM: fine-grained matching
          -> LM: caption generation
          -> CapFilt: clean noisy web data

BLIP-2:
image -> frozen Vision Encoder
      -> Q-Former with learnable queries
      -> projection -> soft visual prompt
      -> frozen LLM -> answer / caption
~~~

## 参考资料

1. Li, J. et al. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. ICML 2022. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086).
2. Li, J. et al. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597).
3. Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020).
