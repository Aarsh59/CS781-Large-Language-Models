# CS781: Large Language Models (IIT Kanpur)

My assignments for CS781, covering the path from tokenizers and n-gram models to
Transformer pretraining, efficient decoding and parameter-efficient adaptation. Everything
marked "from scratch" is implemented in plain PyTorch, without high-level library modules.

## Assignment 0: PyTorch Basics

A practice notebook covering tensors, autograd, `nn.Module` and training loops.

## Assignment 1: Tokenization and Classical Language Models

Builds a byte-level BPE tokenizer (`a1_tokenizer.py`, reused in later assignments) and
three language models from scratch: an interpolated n-gram model, a Bengio-style neural
language model (NNLM) and Word2Vec CBOW with negative sampling and hierarchical softmax.
Learned embeddings are evaluated on word-analogy tasks.

## Assignment 2: Recurrent Sequence Models

Implements RNN, LSTM and GRU cells from scratch, then trains a GRU encoder–decoder for
English→Hindi translation with attention implemented from scratch.

## Assignment 3: Decoder-Only Transformers from Scratch

Implements a decoder-only Transformer language model without using `nn.Transformer` or
`nn.MultiheadAttention`. The notebook builds causal multi-head attention and compares four
attention variants (MHA, GQA, MQA, MLA) on model quality and KV-cache memory (GQA/MQA/MLA
use 4–8× less per token than MHA). It also implements sinusoidal and rotary (RoPE)
position encodings and a from-scratch Muon optimizer, and ends with a rebuild using
PyTorch's built-in Transformer modules for comparison. Models are trained on the Harry
Potter corpus with the Assignment 1 tokenizer.

## Assignment 4: Decoding, Prompting, PEFT, Quantization and Distillation

Covers the path from a trained LM to an efficient, adapted one:
- **Decoding:** greedy, temperature, top-k, nucleus sampling and beam search from scratch; a KV cache verified equivalent to the uncached model; exact speculative sampling.
- **Transfer learning:** GPT-2 for sentiment classification, comparing a linear probe (0.68 macro-F1) with full fine-tuning (0.83), plus calibration analysis.
- **Prompting:** LangChain pipelines with zero/few-shot, chain-of-thought, self-consistency, prompt chaining and Tree-of-Thought.
- **PEFT:** soft prompts, bottleneck adapters, LoRA and LoRMA implemented from scratch in a controlled comparison.
- **Quantization:** weight quantization from scratch and 4-bit QLoRA instruction tuning of Qwen2.5-0.5B.
- **Distillation:** knowledge distillation from the QLoRA teacher into smaller student LMs.

## Running the notebooks

Assignments 3 and 4 write their modules with `%%writefile` cells. Re-running them needs
the CS781 course kit (`common.py`, `common_grading.py`, `download_data.py`), which is
course material and not included here.
