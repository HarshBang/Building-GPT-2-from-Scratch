# Building GPT-2 from Scratch using PyTorch
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch)
![LLM](https://img.shields.io/badge/LLM-GPT--2-success)
![Transformer](https://img.shields.io/badge/Architecture-Transformer-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)

> A complete implementation of a GPT-2 style decoder-only Transformer built from scratch using PyTorch. The project covers tokenizer construction, transformer architecture, pre-training, autoregressive text generation, loading pretrained GPT-2 (124M) weights, instruction fine-tuning on Alpaca-style datasets, and evaluation using Llama 3 through Ollama.

## Overview

Most repositories demonstrate how to use pretrained LLMs through libraries such as Hugging Face. This project takes a different approach by rebuilding the core components of GPT-2 from scratch to understand how modern language models work internally.

The implementation focuses on learning every stage of the pipeline-from tokenization to text generation-without relying on high-level abstractions.

## Architecture
<img width="1162" height="482" alt="Image" src="https://github.com/user-attachments/assets/57e5614a-a0d3-4f4f-bbce-9d53060a6642" />

<img width="633" height="618" alt="Image" src="https://github.com/user-attachments/assets/a8fda69f-583c-443d-b957-dccc683fe00c" />

## Tech Stack

Python, PyTorch, NumPy, tiktoken, Matplotlib, Kaggle Notebook (with T4 * 2 GPU accelerator), Ollama



## Repository Structure

### Part A - Implementing GPT Architecture
- Byte Pair Encoding (Tokenizer)
- Token Embeddings
- Positional Embeddings
- Multi-Head Self Attention 
- Layer Normalization
- Feed Forward Network (GELU)
- Transformer Block
- GPT Model

### Part B - Training the LLM
- Verdict.txt Dataset Preparation
- Custom Dataset & DataLoader
- Cross Entropy Loss
- Training Loop
- Perplexity & Loss Tracking
- Model Checkpointing

### Part C - Text Generation
- Greedy Decoding
- Temperature Sampling
- Top-K Sampling

### Part D - Loading GPT-2 (124M) Weights
- Downloading Official GPT-2 Weights
- Parameter Mapping
- Inference using Pretrained GPT-2

### Part E - Instruction Fine-Tuning
- Alpaca Dataset Preparation
- Alpaca Prompt Formatting
- Instruction Fine-Tuning
- Response Generation

### Part F - LLM Evaluation
- Llama 3 (Ollama)
- Response Quality Evaluation


## Future Improvements

- LoRA / PEFT Fine-tuning
- KV Cache for Faster Inference
- Quantization
- Larger GPT Variants



## References

- *Build a Large Language Model (From Scratch)* - Sebastian Raschka
- GPT-2: Language Models are Unsupervised Multitask Learners (OpenAI)
- Attention Is All You Need
- PyTorch Documentation


## Acknowledgements

This project was developed as a learning-focused implementation to understand the internal workings of decoder-only Large Language Models. The implementation follows concepts from research papers and educational resources while rebuilding the architecture from scratch using PyTorch.
