# 大语言模型预训练数据处理：从原始文本到 Token ID

> **核心问题：一个用于预训练的 `.txt` 语料文件，经过 Tokenizer 后究竟变成什么？**

在大语言模型（LLM）的预训练过程中，模型并不会直接读取文本，而是读取经过 Tokenizer 转换后的**整数序列（Token IDs）**。

完整流程：

```text
Raw Text Corpus
        │
        ▼
   Tokenizer
        │
        ▼
 Token IDs Sequence
        │
        ▼
 Binary Dataset
        │
        ▼
 Transformer Training
```

------

# 1. 原始语料（Raw Corpus）

假设我们有一个训练文件：

```
train.txt
```

内容：

```text
The cat sat on the mat.
The cat likes milk.
The dog runs fast.
```

此时文件中保存的是：

```
字符串（String）
```

计算机看到的是：

```python
"The cat sat on the mat."
```

但是神经网络无法直接处理字符串。

Transformer 的输入必须是：

```
整数矩阵
```

因此需要 Tokenization。

------

# 2. Tokenization 的作用

Tokenizer 的任务：

> 将自然语言转换为模型可以计算的数字序列。

即：

$$
Text \rightarrow Token \rightarrow Token ID
$$

例如：

输入：

```
The cat sat
```

经过 Tokenizer：

```
["The", " cat", " sat"]
```

进一步映射：

```
[464, 3797, 3332]
```

最终模型看到：

```
464 3797 3332
```

------

# 3. Tokenizer 的组成

现代 LLM 通常使用：

- BPE（Byte Pair Encoding）
- Byte-level BPE

例如：

GPT-2：

```
Byte-level BPE
```

LLaMA：

```
SentencePiece BPE
```

CS336 实现的是：

```
GPT-2 风格 Byte-level BPE
```

------

# 4. Tokenization 第一阶段：Pre-tokenization（预分词）

## 4.1 为什么需要预分词？

如果直接对整个文本统计字节：

例如：

```
dog.
dog!
```

BPE 会认为：

```
dog.
```

和：

```
dog!
```

完全不同。

但是人类认为：

```
dog
```

才是核心词。

所以需要先进行粗粒度切分。

------

## 4.2 GPT-2 预分词

原文本：

```
The cat sat.
```

经过预分词：

```
"The"

" cat"

" sat"

"."
```

注意：

空格被保留下来。

原因：

GPT 模型希望学习：

```
 cat
```

作为一个整体 Token。

而不是：

```
空格 + cat
```

------

# 5. Tokenization 第二阶段：Byte Encoding

Byte-level BPE 的初始单位不是字符，而是：

```
Byte
```

ASCII 示例：

字符：

```
cat
```

转换：

| 字符 | Byte |
| ---- | ---- |
| c    | 99   |
| a    | 97   |
| t    | 116  |

得到：

```
[99,97,116]
```

------

对于中文：

例如：

```
猫
```

UTF-8：

```
\xe7 \x8c \xab
```

三个 byte。

因此：

Byte-level BPE 可以处理：

- 英文
- 中文
- 日文
- Emoji
- 任意 Unicode

------

# 6. Tokenization 第三阶段：BPE Merge

此时文本已经变成：

```
Byte 序列
```

例如：

```
t h e
```

Tokenizer 会统计：

所有相邻 Byte Pair：

```
(t,h)

(h,e)
```

统计频率：

```
th 出现 10000次

he 出现 20000次
```

选择最高频：

```
h + e
```

合并：

```
he
```

继续：

```
t + he

↓

the
```

最终：

```
the
```

成为一个 Token。

------

# 7. Vocabulary（词表）

训练 BPE 的过程中，会生成一个词表。

例如：

```
Vocabulary Size = 50000
```

可能包含：

| Token ID | Token |
| -------- | ----- |
| 0        | a     |
| 1        | b     |
| 100      | the   |
| 5000     | ing   |
| 12000    | hello |
| 30000    | 中国  |

每一个 Token 都有唯一编号。

------

# 8. 文本如何变成 Token ID？

假设词表：

| Token | ID   |
| ----- | ---- |
| The   | 464  |
| cat   | 3797 |
| sat   | 3332 |
| on    | 319  |
| the   | 262  |
| mat   | 2603 |
| .     | 13   |

输入：

```
The cat sat on the mat.
```

Tokenizer：

第一步：

```
["The",
 " cat",
 " sat",
 " on",
 " the",
 " mat",
 "."]
```

第二步：

查 Vocabulary：

```
[
464,
3797,
3332,
319,
262,
2603,
13
]
```

最终结果：

```python
[
464,
3797,
3332,
319,
262,
2603,
13
]
```

------

# 9. 训练数据最终保存形式

实际预训练不会保存：

```
train.txt
```

而会保存：

```
train.bin
```

例如：

```
train.bin
```

内容：

```
464
3797
3332
319
262
2603
13
464
3797
...
```

本质：

```
一个超大的整数数组
```

例如：

```python
tokens = [
464,
3797,
3332,
319,
262,
2603,
13,
...
]
```

数据类型：

通常：

```
uint16
uint32
```

------

# 10. Transformer 看到的数据

Transformer 不知道：

```
"The cat sat"
```

它只看到：

```
[464,3797,3332]
```

输入：

```
x:
[
464,
3797,
3332
]
```

目标：

预测下一个 Token：

```
y:
[
3797,
3332,
319
]
```

即：

模型学习：

```
P(next token | previous tokens)
```

------

# 11. 一个完整数据流水线

```
                原始语料

                  ↓

          train.txt

                  ↓

        Pre-tokenization

                  ↓

        ["The"," cat"," sat"]

                  ↓

            Byte Encoding

                  ↓

        [84,104,101...]

                  ↓

             BPE Merge

                  ↓

       ["The"," cat"," sat"]

                  ↓

          Vocabulary Lookup

                  ↓

        [464,3797,3332]

                  ↓

            train.bin

                  ↓

          Transformer
```

------

# 12. CS336 Assignment 对应实现

在 CS336 Assignment 1 中：

输入：

```
TinyStories.txt
```

训练：

```python
train_bpe()
```

输出：

------

## 12.1 vocab.json

保存：

```
Token → ID
```

例如：

```json
{
 "a":0,
 "b":1,
 "hello":5000
}
```

------

## 12.2 merges.txt

保存：

BPE 合并规则：

例如：

```
h e
he l
hel l
```

表示：

```
h + e → he

he + l → hel

hel + l → hell
```

------

## 12.3 encode()

输入：

```python
"The cat"
```

输出：

```python
[
464,
3797
]
```

------

## 12.4 decode()

输入：

```python
[
464,
3797
]
```

输出：

```text
The cat
```

------

# 13. 关键概念总结

| 概念       | 作用                   |
| ---------- | ---------------------- |
| Corpus     | 原始训练文本           |
| Tokenizer  | 文本数字化工具         |
| BPE        | 学习子词切分规则       |
| Byte-level | 以字节作为基础单位     |
| Vocabulary | Token 与 ID 的映射     |
| Merge Rule | BPE合并规则            |
| Token      | 模型处理的最小文本单位 |
| Token ID   | Token对应整数          |
| train.bin  | 最终训练数据           |

------

# 14. 一句话总结

> 一个用于大模型预训练的 `.txt` 文件，经过 Byte-level BPE Tokenizer 后，会被转换成一个巨大的整数序列（Token IDs），这个整数序列被保存为二进制训练数据，最终作为 Transformer 的输入，让模型学习“根据前面的 Token 预测下一个 Token”。

即：

```
文本
 ↓
Tokenizer
 ↓
Token
 ↓
Token ID
 ↓
整数数组
 ↓
Transformer训练

```