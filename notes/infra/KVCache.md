# KV Cache 学习笔记

> KV Cache 是自回归 Transformer 推理时缓存历史 Key 和 Value 的机制。它用显存换计算，避免每生成一个 token 都重新计算整个历史序列。

## 1. 为什么需要缓存

第 t 步生成时，新 token 的 Query 需要关注历史 token 的 Key 和 Value：

\[
\operatorname{Attention}(q_t,K_{1:t},V_{1:t}).
\]

历史 token 的 K/V 不会因为新增 token 而变化，因此可以复用。

~~~mermaid
flowchart LR
  A["new token"] --> Q["new Q, K, V"]
  K["cached historical K"] --> AT["attention"]
  V["cached historical V"] --> AT
  Q --> AT
  AT --> O["next token"]
  Q --> C["append new K/V to cache"]
~~~

## 2. Shape 与显存

单层缓存大致为：

\[
K,V:[B,H_{kv},L,d_h].
\]

其中 B 是 batch，Hkv 是 KV head 数，L 是当前序列长度，dh 是 head dim。FP16 下每个元素约 2 bytes，因此 KV Cache 随层数、并发数和上下文长度线性增长。

近似显存：

\[
2\times layers\times B\times H_{kv}\times L\times d_h\times bytes.
\]

第一个 2 代表 K 与 V 两份缓存。

## 3. 工程影响

- Prefill：一次处理 prompt，建立初始 Cache，通常偏计算密集；
- Decode：每次只生成一个 token，但持续读取大 Cache，通常偏显存带宽密集；
- GQA、MQA：减少 KV head 数；
- PagedAttention：用 block 管理 Cache，减少碎片并支持并发。

## Cheat Sheet

KV Cache 加速 Decode，却成为长上下文和高并发服务的主要显存瓶颈。

