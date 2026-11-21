# CS781: Large Language Models (IIT Kanpur)

My assignments for CS781. They start with tokenizers and n-gram models and go on to
Transformer pretraining, efficient decoding, parameter-efficient adaptation, post-training
and alignment, mechanistic interpretability, and finally retrieval-augmented generation
and tool-using agents. Everything marked "from scratch" is implemented in plain PyTorch,
without high-level library modules.

| # | Topic | Notebook |
|---|---|---|
| 0 | PyTorch basics | `CS781-A0-Aarsh-Kaushik-220014.ipynb` |
| 1 | Tokenization and classical language models | `CS781-A1-Aarsh-Kaushik-220014.ipynb` |
| 2 | Recurrent sequence models | `CS781-A2-Aarsh-Kaushik-220014.ipynb` |
| 3 | Decoder-only Transformers from scratch | `CS781-A3-Aarsh-Kaushik-220014.ipynb` |
| 4 | Decoding, prompting, PEFT, quantization, distillation | `CS781-A4-Aarsh-Kaushik-220014.ipynb` |
| 5 | Grokking, double descent, alignment, mechanistic interpretability | `CS781-A5-Aarsh-Kaushik-220014.ipynb` |
| 6 | RAG, LangGraph agents, MCP, LLM-as-a-judge | `CS781-A6-Aarsh-Kaushik-220014.ipynb` |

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

## Assignment 5: Grokking, Double Descent, Alignment and Mechanistic Interpretability

Uses the Assignment 3 `DecoderLM` and the Harry Potter corpus to study what happens after
and inside training. Questions 4 to 6 analyse the model grokked in Question 1, so the
second half of the notebook explains, from the inside, the rule that model learned.

- **Grokking:** the model is trained on repeated Harry Potter passages until it memorises
  them, then trained further until it learns to copy. With weight decay 1.0, held-out copy
  accuracy crossed 0.80 at step 3,200 and reached 0.956, while the weight norm fell from
  252 to 45. Runs with weight decay 0 and 0.1 memorised by step 700 but never generalised.
  More training data made the model generalise sooner: from step 3,200 at N = 256 to step
  1,300 at N = 1,024. At N ≤ 128 it never generalised.
- **Double descent:** a random-features model shows the test-error peak at the
  interpolation threshold. The threshold is set by the number of *distinct* training
  contexts (179), not by the 200 examples. Test MSE peaks at 37.0 and falls to 1.3 at
  4,000 features as the coefficient norm shrinks. A width sweep of `DecoderLM` under
  0–30% label noise shows a smaller version of the same bump.
- **Preference alignment:** reward-model (Bradley–Terry), REINFORCE, DPO, ORPO and GRPO
  losses implemented from scratch and applied to a 40-pair Harry Potter safety
  preference set. DPO moved the mean chosen–rejected margin from −16.6 to +33.0, and
  70% of prompts ended up preferring the safe response. ORPO reached 100% on the
  training pairs. Swapping the chosen and rejected responses on 10 records made all 10
  prefer the harmful response, while the other 30 still improved. The model has no
  separate notion of safety, so alignment is only as good as the preference labels.
- **TransformerLens port:** the from-scratch model is converted to a `HookedTransformer`.
  Its logits match the original to within 4e-5.
- **Attention-head analysis:** induction scores, entropy, zero and mean ablation, and
  activation patching all point to head L0H1. Ablating it drops copy accuracy from 0.96
  to 0.15. A shift test then shows the head attends to a **fixed offset of 24 tokens**
  (the passage length) rather than to matching content. So the grokked "copying rule" is
  a positional shortcut, not true induction, and it breaks when the layout changes.
- **Residual stream:** a logit lens and an exact direct-logit attribution with a frozen
  final-LayerNorm scale (reconstruction error 6e-5). They show that L0H1's direct effect
  is small (+0.06 logits) and that it works mostly through the layer-1 MLP.

## Assignment 6: Retrieval-Augmented Generation and Agentic AI

Builds a question-answering assistant for the IIT Kanpur Dean of Academic Affairs (DOAA)
website. It starts as a plain RAG pipeline and becomes a tool-using agent. Everything
runs locally on `Qwen/Qwen2.5-0.5B-Instruct`.

- **RAG from scratch:** a crawler collects the DOAA homepage, internal pages and linked
  PDFs and strips the site navigation. The text is split into 2,048-character chunks
  (about 730), embedded with `BAAI/bge-small-en-v1.5` and stored in a FAISS
  inner-product index over L2-normalised vectors (equivalent to cosine similarity). The
  top 2 chunks for each question go into a grounded prompt for generation.
- **LangGraph agent:** four tools (DOAA knowledge search, SPI/CPI calculator, thesis
  procedure lookup, course schedule lookup) and a hand-built graph with four nodes:
  reasoner, tool executor, answer generator and a quality checker. The quality checker
  implements reflection and can send a weak answer back for up to 3 attempts, using
  conditional edges for routing. `MemorySaver` adds memory across turns. Keyword
  guard-rails handle the cases where the 0.5B model reliably picked the wrong tool.
- **MCP:** a FastMCP server (`doaa_mcp_server.py`) exposes the tools over stdio. They are
  loaded with `MultiServerMCPClient` and run by LangGraph's prebuilt ReAct agent. This
  needed a small wrapper (`QwenToolChat`) because a local Hugging Face model doesn't do
  native tool calling.
- **LLM-as-a-judge:** the same model scores RAG answers for relevance, faithfulness and
  completeness, and its scores are compared with my own. Agreement was 13.3% exact and
  53.3% within ±1. The judge gave a 3 to most answers, including clearly wrong ones, so a
  0.5B model isn't a usable judge. The notebook discusses verbosity and self-preference
  bias and how to mitigate them.

The notebook ends with written answers on chunking trade-offs, lexical versus semantic
search, retrieval depth, MCP's host/client/server design, and a custom graph compared
with `create_react_agent`.

## Running the notebooks

The notebooks were run on Kaggle/Colab GPUs (a T4 is enough), and their saved outputs
are the results reported above.

- **Assignments 3–5** write their modules with `%%writefile` cells. Re-running them
  needs the CS781 course kit (`common.py`, `common_grading.py`, `download_data.py`, and
  for Assignment 5 `common_a5.py`, `tl_analysis_support.py`, the autograders and
  `data/preferences.jsonl`). The kit is course material and isn't included here.
- **Assignment 6** is self-contained. It needs `transformers`, `torch`, `accelerate`,
  `sentence-transformers`, `faiss-cpu`, `pypdf`, `beautifulsoup4`, `requests`,
  `langchain`, `langchain-community`, `langchain-huggingface`, `langgraph`, `fastmcp`,
  `langchain-mcp-adapters` and `mcp<2`. It scrapes the live DOAA website, so a re-run
  may retrieve different content from the recorded run.
