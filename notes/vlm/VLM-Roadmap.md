# VLM Learning Roadmap

> 主流视觉语言模型学习路线：从视觉基础、语言基础，到图文对齐、视觉指令微调与多模态 Agent。

~~~mermaid
flowchart LR
  A["1. Foundations"] --> B["2. Vision"]
  B --> C["3. Language Models"]
  C --> D["4. Vision-Language Alignment"]
  D --> E["5. Multimodal LLM"]
  E --> F["6. Generation and Agents"]
~~~

## 1. Foundations

- Linear Algebra
- Probability
- Backpropagation
- Optimization
- PyTorch
- Transformer
- Attention

## 2. Vision

- CNN
- ResNet
- ImageNet
- ViT
- Patch Embedding
- Position Embedding
- Self-Attention

## 3. Language Models

- Tokenizer
- Decoder-only Transformer
- Pre-training
- SFT
- LoRA
- RLHF
- DPO
- PPO / GRPO

## 4. Vision-Language Alignment

- Contrastive Learning
- CLIP
- Image-Text Retrieval
- Zero-shot Classification
- Cross-Attention
- ITC / ITM / ITG
- BLIP / BLIP-2
- Q-Former

## 5. Multimodal LLM

- Vision Encoder
- Projector
- Visual Tokens
- LLM Backbone
- LLaVA
- Qwen2-VL / Qwen2.5-VL
- InternVL
- Visual Instruction Tuning
- Multimodal SFT
- OCR
- Grounding

## 6. Generation and Agents

- VAE
- DDPM
- Latent Diffusion
- DiT
- Text-to-Image
- Text-to-Video
- Diffusion Transformer
- Tool Use
- Multimodal RAG
- Multimodal Agent

## Suggested Order

~~~text
Transformer
  -> ViT
  -> CLIP
  -> BLIP-2
  -> LLaVA / Qwen-VL / InternVL
  -> VAE + DDPM + DiT
  -> T2I / Video Generation
  -> Multimodal Agent
~~~

