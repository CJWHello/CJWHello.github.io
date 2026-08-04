# LoRA笔记

## 为什么需要LoRA

全参微调存在问题：参数量大显存高每个任务保存一份模型容易灾难性遗忘

## LoRA原理

> 冻结 Base Model，只训练少量参数。

| 说明           | 公式          |
| -------------- | ------------- |
| 原权重         | y=Wx          |
| LoRA 权重      | W′=W+ΔW,ΔW=BA |
| LoRA 参数量    | r(d+d)、r≪d   |
| 原始权重参数量 | d*d           |

> 为什么有效？：预训练模型已经具备通用能力，微调只是学习任务方向变化权重更新通常低秩

## LoRA初始化

> 矩阵*A*随机正态初始化，矩阵*B*全零初始化。
>
> 

**初始化意义？**

> A随机正态分布：保证梯度传播提供随机性
>
> B全零初始化：训练开始使得BA=0，W'=W，避免破坏原模型。

## LoRA插入位置

q_proj
v_proj也可：q/k/v/o_proj

```
---

## LoraConfig

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj","v_proj"],
    lora_dropout=0.05
)
```

参数：

| 参数           | 作用     |
| -------------- | -------- |
| r              | 低秩大小 |
| alpha          | 缩放比例 |
| dropout        | 防过拟合 |
| target_modules | 插入位置 |

经验：

```
r=8
alpha=16
dropout=0.05
```

------

# 2. LoRA vs 全参微调

|        | 全参     | LoRA   |
| ------ | -------- | ------ |
| 更新   | 全部参数 | AB矩阵 |
| 显存   | 高       | 低     |
| 速度   | 慢       | 快     |
| 存储   | 大       | 小     |
| 多任务 | 困难     | 方便   |

------

# 3. QLoRA

## 定义

```
QLoRA = Quantization + LoRA
```

目标：

> 降低 Base Model 显存占用。

结构：

```
4bit Base Model
        +
FP16 LoRA
```

------

## Forward

$$
y=W_qx+BAx
$$

其中：

```
Wq:
量化权重
冻结

BA:
LoRA参数
训练
```

------

## 为什么还能训练？

因为：

- Base Model 不更新
- 只训练 LoRA
- 量化误差只影响 forward

一句话：

> QLoRA 将量化误差限制在前向传播，不影响 LoRA 梯度更新。

------

# 4. QLoRA 关键技术

## NF4

相比 INT4：

- 更符合模型权重正态分布
- 精度更高

QLoRA 推荐：

```
NF4
```

------

## Double Quantization

普通：

```
4bit weight
+
FP16 scale
```

双量化：

```
4bit weight
+
8bit scale
```

减少显存。

------

## Paged Optimizer

解决：

```
Adam optimizer states 占显存
```

方式：

```
GPU <-> CPU 分页交换
```

减少 OOM。

------

# 5. QLoRA训练流程

```
Load Base Model

↓

4bit quantization

↓

prepare_model_for_kbit_training()

↓

LoraConfig

↓

get_peft_model()

↓

Trainer训练

↓

保存Adapter
```

------

# 6. 常用优化

显存：

```
4bit
gradient checkpointing
fp16/bf16
gradient accumulation
```

训练稳定：

```
warmup
cosine scheduler
learning rate调整
```

------

# 7. LoRA Adapter

保存：

```python
model.save_pretrained()
```

加载：

```python
PeftModel.from_pretrained()
```

合并：

```python
merge_and_unload()
```

------

# 8. 高频面试

## LoRA为什么省显存？

冻结大模型，只更新小矩阵AB，减少：

- gradient
- optimizer states
- trainable parameters

------

## 为什么Q/V加LoRA？

因为：

- 控制attention信息
- 对任务变化敏感
- 参数收益比高

------

## r越大越好吗？

不是：

```
r小：
表达不足

r大：
参数增加，接近全参微调
```

常用：

```
4/8/16
```

------

## LoRA会影响推理速度吗？

训练：

```
增加BAx计算
```

推理：

```
merge后 ≈ 原模型
```

------

## LoRA能用于哪些模型？

所有线性层结构：

- LLaMA
- Qwen
- ChatGLM
- GPT
- Transformer模型

------

## 多个LoRA可以叠加吗？

可以：

$$
W'=W+\sum_i B_iA_i
$$

------

# 一句话总结

LoRA：

> 冻结大模型，只训练低秩矩阵，实现低成本微调。

QLoRA：

> 4bit量化Base Model + FP16 LoRA，在低显存下完成大模型微调。

```
这个版本更适合：
- 面试前复习
- 手写八股
- 放 Notion / Obsidian
- 快速查参数

你的原文更像「课程讲义」，这个版本更像「LLM 微调 Cheat Sheet」。
```
