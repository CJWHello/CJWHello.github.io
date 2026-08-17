# ViT（Vision Transformer）学习笔记

> ViT 的核心思想：把图片切成 patch，把每个 patch 当作一个 Token，再交给 Transformer Encoder 做视觉建模。

## 1. ViT 的核心思想

ViT核心思想是：把图片当成一段“序列”来处理。传统 Transformer 原本常用于自然语言处理，输入是一串 token，例如一句话可以被拆成多个词或子词。ViT 借鉴了这个思路，把一张图片切成很多小块，每个小块称为一个 patch，然后把每个 patch 看成一个视觉 token，再送入 Transformer。

例如一张 `224×224×3` 的彩色图片，如果按照 `16×16` 的大小切块，那么横向有 `224/16=14` 个 patch，纵向也有 14 个 patch，总共得到 `14×14=196` 个 patch。于是，图片就从二维网格变成了一个长度为 196 的 token 序列。

可以简单记为：

```text
图片 → 切成 patches → patch embeddings → Transformer Encoder → 输出结果
```

因此，ViT 与 CNN 最大的不同在于：CNN 主要通过卷积从局部区域逐步提取特征，而 ViT 先把图片变成 token 序列，再通过 Self-Attention 让所有 patch 之间直接建立关系。

## 2. Patch Embedding：图片如何变成 token

计算机中的图片本质上是一组数字。彩色图片通常表示为：

```text
[C, H, W] = [3, 224, 224]
```

其中 3 表示 RGB 三个颜色通道。ViT 不会把每个像素都当成 token，因为这样 token 数量太多，计算量会非常大。它会先把图片切成固定大小的 patch。

以 patch size为 16 为例，每个 patch 的大小是：

```text
16 × 16 × 3 = 768
```

每个 patch 展平后可以得到一个长度为 768 的向量。然后模型会通过线性映射，把这个原始像素向量转换成 embedding 向量。这个过程叫 Patch Embedding。

在实际代码中，Patch Embedding 经常用一个**卷积层**实现：

```text
nn.Conv2d(
    in_channels=3,
    out_channels=768,
    kernel_size=16,
    stride=16
)
```

这里 `kernel_size=16` 表示每次看一个 `16×16` 的区域，`stride=16` 表示每次移动 16 个像素，所以不同 patch 之间不会重叠。输入图片形状为：

```text
[B, 3, 224, 224]
```

经过卷积后得到：

```text
[B, 768, 14, 14]
```

再把 `14×14` 展平成 196 个位置，并调整维度顺序：

```text
[B, 768, 14, 14] → [B, 768, 196] → [B, 196, 768]
```

最终，Transformer 接收到的就是：

```text
B 张图片，每张图片 196 个 token，每个 token 是 768 维向量
```

## 3. 位置编码

Transformer 本身并不知道 token 的顺序或位置。对于文字来说，“我喜欢你”和“你喜欢我”词相同但顺序不同，含义不同。对于图片也是一样，同样的眼睛、嘴巴、耳朵 patch，如果位置错乱，整体语义就会变化。因此，ViT 必须给每个 patch 加上位置信息，这就是 Position Embedding。它通常是一个可学习参数：

```text
position embedding: [1, 196, 768]
```

然后与 patch embedding 相加：

```text
token = patch embedding + position embedding
```

相加之后，每个 token 同时包含两类信息：

```text
这个 patch 长什么样
这个 patch 在图片的哪个位置
```

如果用于分类任务，ViT 还会在 patch token 前面加一个特殊的 `[CLS] token`，此时 token 数量变成：

```text
196 + 1 = 197
```

因此 position embedding 的形状也会变成：

```text
[1, 197, 768]
```

其中第 0 个位置对应 CLS token，后面 196 个位置对应图片 patch。

## 4. Self-Attention：ViT 的核心机制

Self-Attention 是 ViT 最核心的部分。它的作用是让每个 token 都能根据需要关注其他 token，并融合其他 token 的信息。在图像中，一个 patch 可能代表猫的眼睛，另一个 patch 可能代表耳朵，还有一些 patch 可能是背景。模型要判断整张图的内容，就不能只看单独 patch，而要理解 patch 之间的关系。例如眼睛、耳朵、胡须之间的组合关系，可以帮助模型判断这是一只猫。

Self-Attention 中，每个 token 会生成三个向量：

```text
Q：Query，表示“我想找什么信息”
K：Key，表示“我能提供什么信息索引”
V：Value，表示“我真正携带的内容”
```

注意力公式是：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d)) V
```

可以分三步理解：

```text
QK^T：计算 token 之间的相关性
softmax：把相关性变成注意力权重
乘以 V：根据权重汇总其他 token 的信息
```

如果输入是：

```text
X: [B, N, D]
```

其中 `N` 是 token 数量，`D` 是 embedding 维度，那么注意力矩阵的形状是：

```text
[B, N, N]
```

这个矩阵表示每个 token 对所有 token 的关注程度。经过 Self-Attention 后，输出形状仍然是：

```text
[B, N, D]
```

虽然形状不变，但每个 token 已经融合了全局上下文信息。

## 5. Multi-Head Attention：多角度看图

单个注意力头只能从一种角度建模 token 关系，而图像中的关系很复杂，有局部纹理、边缘、对称结构、前景背景关系和长距离语义关系。因此 Transformer 使用 Multi-Head Attention。

以 ViT-Base 为例：

```text
embedding dim = 768
num_heads = 12
head_dim = 768 / 12 = 64
```

模型会把 768 维特征拆成 12 个 head，每个 head 在 64 维空间中独立计算 Self-Attention。不同 head 可以学习不同的关注模式。例如：

```text
head 1 关注局部纹理
head 2 关注物体边界
head 3 关注远距离结构
head 4 关注前景和背景
```

所有 head 的输出会重新拼接成 768 维，再经过一个线性层融合。整体输入输出形状仍然是：

```text
[B, N, 768] → [B, N, 768]
```

Multi-Head Attention 的意义在于：让模型从多个视角同时理解图片，而不是只用一种关系模式处理所有 patch。

## 6. Transformer Encoder Block

ViT 的主体由多层 Transformer Encoder Block 堆叠而成。一个标准 Encoder Block 通常包含：

```text
LayerNorm
Multi-Head Self-Attention
Residual Connection
LayerNorm
MLP
Residual Connection
```

常见公式为：

```text
x = x + MSA(LN(x))
x = x + MLP(LN(x))
```

其中 `LN` 是 LayerNorm，`MSA` 是多头自注意力，`MLP` 是[前馈网络](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=前馈网络&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLliY3ppojnvZHnu5wiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.2frkhXzMKGDkJi1E1pkEo996wdNGLMC3RNFPvpD18aA&zhida_source=entity)。

LayerNorm 用来稳定数值，使训练更平稳。Residual Connection，也就是[残差连接](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=残差连接&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLmrovlt67ov57mjqUiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.gZ-1uMA8UJMk7fi0KwhTeX2oGLc0toYParV7i5-XWsE&zhida_source=entity)，用来保留原始信息，并帮助深层网络训练。MLP 通常由两个[线性层](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=2&q=线性层&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLnur_mgKflsYIiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MiwiemRfdG9rZW4iOm51bGx9.WiUZXCMUQXkcKXLaTak8NWo3O2aPPY8B1pxWXKG_CEc&zhida_source=entity)组成，中间加 GELU [激活函数](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=激活函数&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLmv4DmtLvlh73mlbAiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.Nq5vDN2hiAy7zPTHqZRZU7HQov1qJsRLZVfTG69RKWs&zhida_source=entity)：

```text
Linear(D, 4D)
GELU
Linear(4D, D)
```

Attention 负责 token 之间的信息交流，MLP 负责对每个 token 自身的特征进行进一步加工。ViT-Base 通常堆叠 12 层 Encoder Block。随着层数加深，token 表示会从低级视觉特征逐渐变成高级语义特征。

## 7. CLS Token 与分类头

在[图像分类](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=图像分类&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlm77lg4_liIbnsbsiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.KQZrG1ZGmG4PI44D2VT2lmkf_WVyUi2R6fMLO9Xu1S4&zhida_source=entity)任务中，ViT 通常会加入一个 `[CLS] token`。它不是从图片中切出来的 patch，而是一个可学习向量。它被放在所有 patch token 的最前面：

```text
CLS, patch_1, patch_2, ..., patch_196
```

经过多层 Self-Attention 后，CLS token 会从所有 patch 中汇总信息，最终代表整张图片。分类时，模型取输出序列中的第 0 个 token：

```text
cls_output = x[:, 0]
```

它的形状是：

```text
[B, 768]
```

然后送入分类头：

```text
Linear(768, num_classes)
```

如果是 ImageNet 1000 类分类，输出就是：

```text
[B, 1000]
```

这些输出称为 logits，表示模型对每个类别的原始打分。经过 softmax 后，可以转换成类别概率。

需要注意的是，CLS token 主要用于分类任务。如果是分割、检测或 SAM 这类任务，模型往往更关心所有 patch token，因为这些任务需要保留空间位置信息。

## 8. ViT 与 CNN 的区别

CNN 的核心操作是卷积。它从局部区域开始提取特征，例如边缘、纹理、角点，再通过多层卷积逐步扩大[感受野](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=感受野&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLmhJ_lj5fph44iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.Ud486WRVwC-pds1aJc9SB8IavvHAM7DyQaKxX_255E8&zhida_source=entity)，最终理解整体物体。可以说，CNN 是“先局部，后全局”。

ViT 则不同。它先把图片切成 patch token，然后通过 Self-Attention 让任意两个 patch 都能直接交互。也就是说，ViT 从一开始就具备全局建模能力。

二者主要区别如下：

| 对比点   | CNN                                                          | ViT                                                          |
| -------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 输入形式 | [二维特征图](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=二维特征图&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLkuoznu7TnibnlvoHlm74iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.qvLTirzXKrJEFNfhSr-zVFuD6cYdDVQWqOb-djMe8k0&zhida_source=entity) | patch token 序列                                             |
| 核心操作 | 卷积                                                         | Self-Attention                                               |
| 建模方式 | 局部到全局                                                   | 全局交互                                                     |
| 图像先验 | 强                                                           | 较弱                                                         |
| 数据需求 | 较低也能有效                                                 | 更依赖[大数据](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=大数据&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlpKfmlbDmja4iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.mfYYa_duJuSzgUYpdtNUEvpzKIf8jiSBMOBsIOjxEv0&zhida_source=entity)或预训练 |
| 位置信息 | 结构天然保留                                                 | 需要 Position Embedding                                      |

CNN 的优势是局部建模强、训练稳定、数据效率高。ViT 的优势是[全局关系建模](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=全局关系建模&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlhajlsYDlhbPns7vlu7rmqKEiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.MgrtfUINHQXfofalpG-Pu33seMO3nw7udAW2rvNvfsM&zhida_source=entity)强、扩展性好，适合大规模预训练，也更容易与文本 Transformer、[多模态](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=多模态&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlpJrmqKHmgIEiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.pNTK0XASaxyn6eH5QGl0jKoMtk-5RU1bZUoQDnmUo2c&zhida_source=entity)模型结合。

## 9. ViT 的优缺点

ViT 的主要优点包括：

```text
全局建模能力强
适合大规模预训练
模型扩展性好
容易与文本和多模态模型统一
```

它的主要缺点包括：

```text
更依赖大量数据
高分辨率图片计算成本高
小数据集从零训练时不一定稳定
```

Self-Attention 的计算量与 token 数量的平方有关。若 token 数量为 `N`，注意力矩阵大小是 `N×N`。因此，当输入分辨率很高、patch 数量很多时，ViT 的计算和显存开销会明显上升。

为了解决这些问题，后续研究提出了很多改进，例如[窗口注意力](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=窗口注意力&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLnqpflj6Pms6jmhI_lipsiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.W-sMIwy4C-CIJx-tP2ffe-lHre_rDntTTLOkka7fTXI&zhida_source=entity)、分层 Transformer、[自监督预训练](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=自监督预训练&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLoh6rnm5HnnaPpooTorq3nu4MiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.Y3fxpN1U7xYCqZnNTpZ4NNTs0-HXa3pOU-y1G71u0go&zhida_source=entity)、Masked Autoencoder 等方法。

## 10. ViT 与 SAM 的关系

SAM，即 [Segment Anything Model](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=Segment+Anything+Model&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiJTZWdtZW50IEFueXRoaW5nIE1vZGVsIiwiemhpZGFfc291cmNlIjoiZW50aXR5IiwiY29udGVudF9pZCI6Mjc1ODI4ODg0LCJjb250ZW50X3R5cGUiOiJBcnRpY2xlIiwibWF0Y2hfb3JkZXIiOjEsInpkX3Rva2VuIjpudWxsfQ.uL_7j3xsX2Xxkxg9cBhxKgo4AZ1o8YnduZU6Yd-EhhE&zhida_source=entity)，是一个强大的[图像分割](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=图像分割&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlm77lg4_liIblibIiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.KvWsQjruI4SiDCGvf8l8GkDTUdJXT-vPPw9Vbi3W0fs&zhida_source=entity)基础模型。它的目标不是简单判断整张图是什么，而是根据用户提示分割出目标区域。提示可以是点、框或 mask 等。

在 SAM 这类模型中，ViT 通常作为 Image Encoder，也就是[图像编码器](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=图像编码器&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlm77lg4_nvJbnoIHlmagiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.Usgf9RjWP1_vV0lSvkXxi3lx2BD2uHaAgwvyXjfVWcQ&zhida_source=entity)。整体流程可以理解为：

```text
图片 → ViT Image Encoder → 图像特征
提示 → Prompt Encoder → 提示特征
图像特征 + 提示特征 → Mask Decoder → 分割 mask
```

ViT 负责提取整张图片的强视觉特征，Prompt Encoder 负责理解用户提示，Mask Decoder 根据图像和提示生成最终 mask。

分割任务非常依赖全局理解。例如用户点了猫身体上的一个点，模型需要知道整只猫的头、身体、尾巴和边界在哪里，而不是只分割点附近的一小块区域。ViT 的[全局注意力机制](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=全局注意力机制&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlhajlsYDms6jmhI_lipvmnLrliLYiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.f3DHBcWAs1gjvfD3Lpeymeh-qfYI5dw5op9tI4yoShc&zhida_source=entity)可以帮助模型建立远距离区域之间的联系，因此非常适合用作 SAM 的视觉编码器。

## 11. 总结

ViT 的本质是把[图像处理](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=图像处理&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLlm77lg4_lpITnkIYiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.msg4RkNVMJnRDPwP7opIBkyrSp9gEzFYO7wi8ULvAjU&zhida_source=entity)问题转化为[序列建模](https://zhida.zhihu.com/search?content_id=275828884&content_type=Article&match_order=1&q=序列建模&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMjA1NzEsInEiOiLluo_liJflu7rmqKEiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNzU4Mjg4ODQsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.dMKfIi5A-WlRfhAWGMZw_c8qk9eIMN55FlMtSEnsoZk&zhida_source=entity)问题。它先把图片切成 patch，把 patch 转换成 token，再加入位置信息，最后送入 Transformer Encoder。

完整流程可以概括为：

```text
输入图片
→ Patch Embedding
→ 加 Position Embedding
→ 多层 Transformer Encoder
→ CLS token 或 patch tokens
→ 分类、检测、分割等任务输出
```

对于分类任务，ViT 通常使用 CLS token 汇总整张图片信息；对于分割和检测任务，则更关注所有 patch token 的空间特征。

```text
ViT = 把图片切成 patch token，然后用 Transformer 理解这些 token 之间的关系。
```

ViT 三个关键词：

```text
Patch Embedding
Position Embedding
Self-Attention
```



发布于 2026-05-29 13:50・北京
