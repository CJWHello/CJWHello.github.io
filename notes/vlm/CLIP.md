# CLIP 学习笔记

> CLIP（Contrastive Language-Image Pre-training）一句话概括：**把图片和文字放进同一个向量空间里，让它们靠相似度对齐**。它更擅长图文匹配、检索和零样本分类，不是生成模型。

## 目录

- [1. 它在做什么](#1-它在做什么)
- [2. CLIP 结构](#2-clip-结构)
- [3. 为什么好用](#3-为什么好用)
- [4. 怎么训练](#4-怎么训练)
- [5. 计算举例](#5-计算举例)
- [6. Zero-shot 怎么来的](#6-zero-shot-怎么来的)
- [7. 面试常问](#7-面试常问)
- [8. 常见应用](#8-常见应用)
- [9. 要点速记](#9-要点速记)

---

## 1. 它在做什么

CLIP 的思路很直接：图片和文本各自编码成 embedding，再算两者有多像。像的拉近，不像的拉远。

```
图片 -> Image Encoder -> image embedding
文本 -> Text Encoder  -> text embedding
两者 -> 同一向量空间 -> 相似度匹配
```

| 模块 | 作用 |
| ---- | ---- |
| Image Encoder | 提取图像语义特征 |
| Text Encoder | 提取文本语义特征 |
| Similarity | 判断图文是不是在说同一件事 |

CLIP 学的重点不是像素细节，而是语义对齐。比如“一只橘猫坐在草地上”和对应图片，向量会更接近。

---

## 2. CLIP 结构

CLIP 是一个典型的 **dual-encoder / two-tower** 结构：图像和文本各走一条编码器，最后映射到同一个 embedding space。

~~~mermaid
flowchart LR
    I["image<br/>[B, 3, H, W]"] --> IE["Image Encoder<br/>ResNet or ViT"]
    T["text tokens<br/>[B, L]"] --> TE["Text Encoder<br/>Transformer"]
    IE --> IP["image projection<br/>[B, D]"]
    TE --> TP["text projection<br/>[B, D]"]
    IP --> IN["L2 normalize"]
    TP --> TN["L2 normalize"]
    IN --> S["scaled cosine similarity<br/>S = I · T / τ"]
    TN --> S
    S --> O["contrastive loss / retrieval"]
~~~

### 2.1 Image Encoder

Image Encoder 负责把图片从像素空间变成图像语义特征。原始 CLIP 提供两类视觉 backbone：

| Backbone | 处理方式 | 特点 |
| ---- | ---- | ---- |
| ResNet | CNN 提取空间特征，再做全局池化 | 局部归纳偏置强 |
| ViT | 图片切成 patch token，再用 Transformer | 全局建模直接 |

以 ViT 为例：

~~~text
image:           [B, 3, H, W]
patch tokens:    [B, N, Dv]
vision feature:  [B, Dv]
projection:      [B, D]
~~~

最后的 projection layer 很重要：视觉 backbone 的输出维度可以与文本 backbone 不同，但投影后必须落到同一个 **D** 维空间。CLIP 对图像向量做 L2 normalization：

\[
\hat{i}_k=\frac{i_k}{\|i_k\|_2}.
\]

### 2.2 Text Encoder

Text Encoder 通常是 Transformer。文本先经过 tokenizer 变成 token id，再经过 token embedding、position embedding 和多层 Transformer：

~~~text
token ids:       [B, L]
text hidden:     [B, L, Dt]
selected feature:[B, Dt]
projection:      [B, D]
~~~

CLIP 文本编码器使用文本末尾的 end-of-text（EOT）位置作为整句表示，再经过 projection 得到 text embedding。文本长度 L 通常固定，不足部分 padding，过长则截断；具体上限由模型配置决定。

文本向量同样归一化：

\[
\hat{t}_k=\frac{t_k}{\|t_k\|_2}.
\]

### 2.3 Projection 与相似度

图像、文本 backbone 的原始输出不必同维度。两个 projection layer 将它们映射到共享空间：

\[
i_k\in\mathbb{R}^{D_v}\rightarrow W_i i_k\in\mathbb{R}^{D},
\]

\[
t_k\in\mathbb{R}^{D_t}\rightarrow W_t t_k\in\mathbb{R}^{D}.
\]

归一化后，图文相似度就是点积，也就是 cosine similarity：

\[
\operatorname{sim}(i_k,t_j)=\hat{i}_k^\top\hat{t}_j.
\]

若 batch 中有 B 张图片和 B 条文本，得到的相似度矩阵为：

\[
S=\frac{\hat{I}\hat{T}^{\top}}{\tau}
\in\mathbb{R}^{B\times B}.
\]

第 k 行第 j 列表示图片 k 与文本 j 的匹配分数；配对数据的正确答案通常在对角线上。

### 2.4 Temperature

τ 是 temperature。原始 CLIP 将 logit scale 参数作为可学习参数，实际计算中等价于用一个可学习的缩放因子放大 cosine similarity：

\[
S_{ij}=\frac{\hat{i}_i^\top\hat{t}_j}{\tau}.
\]

τ 越小，softmax 越尖锐；τ 越大，概率分布越平滑。它不改变向量方向，只改变对比学习时正负样本之间的区分强度。

### 2.5 为什么用双塔

双塔结构让图片和文本可以分别编码、分别缓存：

- 图文检索时，可以提前计算整个图库的 image embeddings；
- 查询文本只需编码一次，再做矩阵乘法；
- 新增类别时，只需编码新的 prompt；
- 不必让每个图片和每条文本都经过一次深层 cross-attention。

代价是图像和文本在编码阶段没有 token 级交互，细粒度关系建模通常不如 cross-encoder。

---

## 3. 为什么好用

- 不用为每个任务重新训练分类头。
- 可以直接做开放词表分类。
- 图文检索很方便。
- 扩散模型里常拿它做文本编码器或条件对齐。

一句话：**给一句描述，CLIP 就能帮你判断图里像不像这句话。**

---

## 4. 怎么训练

训练数据是一批批图文配对样本。

1. 把一批图片和文本分别编码成向量。
2. 计算所有图文两两相似度，得到一个矩阵。
3. 让正确配对的相似度更高，错误配对的相似度更低。

常见做法是对比学习损失，核心就是：

\[
L=-\log\frac{\exp(\mathrm{sim}(i,t)/\tau)}{\sum_j \exp(\mathrm{sim}(i,t_j)/\tau)}
\]

其中 `sim` 常用余弦相似度，`τ` 是温度系数。

> 训练时一个 batch 里的“其他样本”天然就是负样本，所以 batch 越大，通常越好学。

---

## 5. 计算举例

假设一个 batch 里有 2 张图片 `I1、I2`，2 条文本 `T1、T2`，经过归一化和温度缩放后，得到相似度矩阵：

|      | T1 | T2 |
| ---- | -- | -- |
| I1   | 4.2 | 1.1 |
| I2   | 0.8 | 3.9 |

这里对角线是正确配对，非对角线是负样本。

对图片 `I1` 来说，softmax 后：

\[
P(T1|I1)=\frac{e^{4.2}}{e^{4.2}+e^{1.1}}\approx 0.96
\]

\[
P(T2|I1)=\frac{e^{1.1}}{e^{4.2}+e^{1.1}}\approx 0.04
\]

这说明模型已经更偏向正确文本 `T1`。训练时就是不断把对角线拉高，把非对角线压低。

再看一个直观例子：

- 图片：一只狗
- 文本 A：`a photo of a dog`
- 文本 B：`a photo of a car`

如果图像和文本编码后，`sim(图片, A) = 0.87`，`sim(图片, B) = 0.12`，那模型就会把图片判给 A。

---

## 6. Zero-shot 怎么来的

CLIP 可以直接拿来做零样本分类。

做法很简单：

1. 把类别写成 prompt，比如 `a photo of a cat`。
2. 把这些 prompt 编码成文本向量。
3. 把待分类图片编码成图像向量。
4. 谁的相似度最高，就选谁。

这也是 CLIP 很灵活的地方：**模型本身没见过任务，也能靠文本提示临时上场。**

---

## 7. 面试常问

**1. 为什么 CLIP 要用双塔结构？**

因为图片和文本可以分别预编码，后面只做向量相似度，推理快，也方便做大规模检索。新增类别时，只要补文本向量，不用重训整个模型。

**2. 为什么用 cosine similarity？**

因为 CLIP 更关心语义方向，不太关心向量长度。先做归一化，再点积，本质上就是 cosine similarity。

**3. temperature 是干什么的？**

它控制 softmax 的“尖锐程度”。温度越低，模型越容易把概率压到少数几个候选上，对比学习也更“硬”。

**4. 为什么 CLIP 能 zero-shot？**

因为它学的不是固定标签，而是“图像和自然语言的对应关系”。类别可以临时写成 prompt，模型直接比相似度就行。

**5. CLIP 的局限是什么？**

- 对细粒度空间关系不一定强。
- 对计数、OCR、局部细节不总是稳。
- 数据里如果有噪声或错误配对，会影响对齐质量。

**6. false negative 是什么？**

batch 里的某些“负样本”其实语义也成立，比如 `cat on sofa` 和 `cat on couch`。对比学习可能会误把它们推远，这是 CLIP 这类方法的典型问题。

---

## 8. 常见应用

| 场景 | 用法 |
| ---- | ---- |
| 图文检索 | 输入图找文，或输入文找图 |
| 零样本分类 | 用 prompt 直接比相似度 |
| 文生图 | 给扩散模型提供文本条件 |
| 多模态对齐 | 让图像和语言共享语义空间 |

---

## 9. 要点速记

- CLIP = **图像编码器 + 文本编码器 + 对比学习**。
- 核心目标：让匹配的图文向量更近，不匹配的更远。
- 常用能力：**检索、零样本分类、图文对齐**。
- 它更像“图文理解器”，不是“图像生成器”。
- 在很多生成模型里，CLIP 负责把文字变成可用的条件表示。
