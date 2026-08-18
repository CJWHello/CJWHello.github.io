# vLLM 笔记

## 1. vLLM 是什么

vLLM 是一个用于**大语言模型推理和服务部署**的高性能引擎。它不负责训练模型，主要解决的是：模型已经训练好之后，如何让更多请求更快、更省显存地生成文本。

可以把它理解成：

> **模型是发动机，vLLM 是更高效的“调度器 + 推理运行时”。**

它兼容很多 Hugging Face 模型，并提供 OpenAI 兼容接口，方便接入已有应用。

## 2. 为什么需要 vLLM

普通推理服务常见的问题是：

- 每个请求单独处理，GPU 容易空转；
- KV Cache 按请求预留连续显存，容易产生碎片；
- 并发请求多时，显存利用率低，吞吐量上不去。

vLLM 的核心目标就是：**提高 GPU 利用率、提升并发吞吐，并尽量降低显存浪费。**

## 3. 最核心的技术：PagedAttention

LLM 生成文本时会保存历史 token 的 Key 和 Value，也就是 KV Cache。序列越长、并发越高，KV Cache 占用的显存越多。

传统做法通常要求每个请求使用一段连续显存，容易造成浪费。vLLM 借鉴操作系统的分页思想，把 KV Cache 切成固定大小的 block：

```text
请求 A：逻辑上连续的 KV Cache
        ↓
显存中可以分散存放的多个 block
```

模型看到的仍然是连续序列，底层显存则可以灵活分配和回收。这样能减少显存碎片，也能让多个请求共享部分前缀缓存。

## 4. 另一个关键能力：连续批处理

传统静态 batching 要等一批请求都结束后，才能处理下一批。LLM 请求的输出长度不同，短请求结束后，GPU 可能出现空闲。

vLLM 使用**连续批处理（Continuous Batching）**：

1. 新请求到达后可以加入正在运行的批次；
2. 某个请求结束后，立即释放资源；
3. 调度器持续选择合适的请求执行下一步生成。

因此，GPU 能更持续地工作，尤其适合在线多用户服务。

## 5. 推理过程怎么运行

一次请求大致经历两个阶段：

### Prefill

一次处理用户输入的全部 token，建立初始 KV Cache。这个阶段通常更偏向计算密集型。

### Decode

每次生成一个新 token，并读取历史 KV Cache。这个阶段通常更偏向显存访问和带宽。

```text
输入 prompt → Prefill → Decode → Decode → … → 输出结束
```

vLLM 会在不同请求的 Prefill 和 Decode 之间进行调度，让 GPU 尽量保持繁忙。

## 6. 最常用的启动方式

安装：

```bash
pip install vllm
```

启动 OpenAI 兼容服务：

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \\
  --host 0.0.0.0 \\
  --port 8000 \\
  --dtype auto
```

调用示例：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "用一句话解释 vLLM。"}],
)

print(response.choices[0].message.content)
```

## 7. 常用参数

| 参数 | 作用 |
| --- | --- |
| `--dtype auto` | 自动选择数据类型，常见为 FP16 或 BF16 |
| `--max-model-len` | 限制最大上下文长度，过大可能占用更多显存 |
| `--gpu-memory-utilization` | 设置 vLLM 使用的显存比例 |
| `--max-num-seqs` | 限制同时处理的序列数量 |
| `--tensor-parallel-size` | 使用多张 GPU 做张量并行 |
| `--enable-prefix-caching` | 缓存相同前缀，适合系统提示词重复的场景 |
| `--served-model-name` | 设置接口中展示的模型名称 |

## 8. 如何排查显存不足

显存不够时，可以按下面的顺序尝试：

1. 减小 `--max-model-len`；
2. 减小 `--max-num-seqs`；
3. 使用 FP16/BF16 或量化模型；
4. 降低 `--gpu-memory-utilization`，给其他程序留空间；
5. 使用多卡张量并行。

注意：模型权重只是显存的一部分，KV Cache、激活值和 CUDA 工作空间也会占用显存。长上下文和高并发尤其容易消耗 KV Cache。

## 9. vLLM 适合什么场景

- 部署聊天模型、补全模型和大模型 API；
- 多用户并发请求；
- 需要 OpenAI 兼容接口的应用；
- 希望提高吞吐量、降低单次推理成本的服务。

如果只是本地偶尔运行一次推理，Transformers 也很方便；如果要做稳定的并发服务，vLLM 通常更合适。

## 10. 一句话总结

> **vLLM 通过 PagedAttention 更灵活地管理 KV Cache，通过连续批处理提高 GPU 利用率，从而让大语言模型服务更快、更省显存。**

