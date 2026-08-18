# DeepSpeed 学习笔记

> DeepSpeed 是大模型训练与推理优化框架。其核心价值是通过 ZeRO、并行策略和内存优化，让单机或多机 GPU 能训练更大的模型。

## 1. 为什么需要它

训练显存不只有模型权重，还包括：

~~~text
parameters + gradients + optimizer states + activations + communication buffers
~~~

以 Adam 为例，优化器状态通常比参数本身更占内存。DeepSpeed 的 ZeRO 将这些状态分片到多个 data-parallel rank。

## 2. ZeRO 三阶段

| 阶段 | 分片对象 | 收益 |
| ---- | ---- | ---- |
| ZeRO-1 | Optimizer states | 降低优化器状态显存 |
| ZeRO-2 | Optimizer states + Gradients | 进一步降低训练显存 |
| ZeRO-3 | Optimizer states + Gradients + Parameters | 最大化节省显存 |

~~~mermaid
flowchart TD
  A["model state"] --> B["ZeRO-1: shard optimizer"]
  B --> C["ZeRO-2: shard gradients"]
  C --> D["ZeRO-3: shard parameters"]
~~~

ZeRO-3 节省最多，但需要在计算时 gather 参数，通信开销和工程复杂度更高。

## 3. 其他常见能力

- Data Parallel：复制模型，分割 batch；
- Tensor Parallel：分割矩阵计算；
- Pipeline Parallel：分割模型层；
- Activation Checkpointing：反向时重算部分激活，换时间省显存；
- CPU/NVMe Offload：将部分状态迁移到 GPU 外。

## 4. 选择建议

- 显存略不足：先尝试 mixed precision、checkpointing、ZeRO-2；
- 模型权重本身放不下：考虑 ZeRO-3、FSDP、Tensor Parallel；
- 多机训练：重点关注网络带宽和通信拓扑；
- 推理服务：vLLM 通常更聚焦 KV Cache 和调度，DeepSpeed 更偏训练体系。

## Cheat Sheet

DeepSpeed 的关键词是 ZeRO。它通过分片模型训练状态来减少每张 GPU 的冗余内存占用。

