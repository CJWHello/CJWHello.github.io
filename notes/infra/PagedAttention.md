# PagedAttention 学习笔记

> PagedAttention 是 vLLM 提出的 KV Cache 管理方法。它借鉴操作系统分页，将逻辑连续的 token Cache 映射到物理上分散的固定大小 block。

## 1. 传统 KV Cache 的问题

不同请求的 prompt 和生成长度不同。若每个请求预留连续显存：

- 需要按最大长度预留，造成内部碎片；
- 请求结束留下空洞，造成外部碎片；
- 并发变化时难以灵活复用显存。

## 2. 分页思想

~~~mermaid
flowchart TD
  A["request logical token blocks"] --> T["block table"]
  T --> P1["physical KV block 7"]
  T --> P2["physical KV block 21"]
  T --> P3["physical KV block 4"]
  P1 --> G["GPU KV memory pool"]
  P2 --> G
  P3 --> G
~~~

请求在逻辑上仍拥有连续序列，但 block table 将每段 token 指向任意可用的物理 block。

## 3. 关键收益

| 能力 | 作用 |
| ---- | ---- |
| 按 block 分配 | 只为实际 token 分配 Cache |
| 灵活回收 | 请求完成后释放其 block |
| Prefix Sharing | 相同前缀可共享部分 block |
| 高并发调度 | 更适合 continuous batching |

PagedAttention 解决的是 KV Cache 的内存布局和访问，不等于 Attention 公式本身改变。

## 4. 与连续批处理的关系

Continuous Batching 负责决定下一轮哪些请求进入 batch；PagedAttention 负责让这些请求的 Cache 高效共存。两者结合，才是 vLLM 高吞吐服务的重要基础。

## Cheat Sheet

逻辑连续、物理分页；按需分配、按块回收；减少 KV Cache 碎片并支持高并发和前缀缓存。

