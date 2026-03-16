# tinyllm

A decoder-only GPT-style Large Language Model built from scratch in PyTorch.

## Architecture

| Component | Choice |
|---|---|
| Model type | Decoder-only (autoregressive) |
| Positional encoding | RoPE (Rotary Position Embedding) |
| Normalisation | Pre-RMSNorm |
| Feed-forward | SwiGLU |
| Attention | Causal SDPA (`is_causal=True`, Flash Attention compatible) |
| Tokeniser | tiktoken GPT-2 BPE (50,257 vocab) |
| Default size | d_model=512, n_heads=8, n_layers=6 (~25M params) |

## Directory Structure

```
tinyllm/
├── config/
│   └── train_local.yaml      # All hyperparameters
├── data/
│   └── dataset.py            # TokenizedDataset (concatenate-then-chunk)
├── models/
│   ├── attention.py          # RotaryEmbedding + MultiHeadAttention
│   ├── feedforward.py        # SwiGLU, GELUFeedForward
│   └── transformer.py        # RMSNorm, TransformerBlock, GPTConfig, GPT
├── training/
│   ├── scheduler.py          # Cosine LR schedule with warmup
│   └── trainer.py            # Trainer: AMP, grad accumulation, checkpointing
├── evaluation/
│   └── generate.py           # greedy_generate, generate (top-k/p sampling)
├── utils/
│   ├── device.py             # get_device(), get_amp_context()
│   ├── seed.py               # set_seed()
│   └── logging.py            # logging + Weights & Biases integration
├── scripts/
│   └── train.py              # Training entry point
├── tests/                    # 70 pytest tests
└── pyproject.toml
```

## Setup

Requires Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

## Training

```bash
# Full training run on TinyStories
uv run scripts/train.py --config config/train_local.yaml

# 5-step smoke test (no dataset download required)
uv run scripts/train.py --config config/train_local.yaml --dry-run
```

The default config trains on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (~2 GB). The dataset is downloaded automatically on first run via HuggingFace `datasets`.

## Generation

```python
import torch
import tiktoken
from models.transformer import GPT, GPTConfig
from evaluation.generate import generate

# Load a checkpoint
checkpoint = torch.load("checkpoints/step_050000.pt", map_location="cpu")
config = GPTConfig.from_dict(checkpoint["config"])
model = GPT(config)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Tokenise a prompt
enc = tiktoken.get_encoding("gpt2")
prompt_ids = torch.tensor([enc.encode("Once upon a time")]).long()

# Sample
out = generate(model, prompt_ids, max_new_tokens=100, device=torch.device("cpu"))
print(enc.decode(out[0].tolist()))
```

## Configuration

All hyperparameters live in `config/train_local.yaml`:

```yaml
model:
  vocab_size: 50257
  d_model: 512
  n_heads: 8
  n_layers: 6
  max_seq_len: 512
  dropout: 0.1
  ffn_type: "swiglu"    # or "gelu"

training:
  batch_size: 32
  gradient_accumulation_steps: 4   # effective batch = 128
  learning_rate: 3.0e-4
  warmup_steps: 2000
  max_steps: 50000
  use_amp: true
  amp_dtype: "bfloat16"
  compile_model: true
```

## Development

```bash
# Run all tests (70 tests)
uv run pytest tests/

# Lint
uv run ruff check .

# Format
uv run ruff format .

# Type check
uv run mypy .
```

## Key Design Decisions

**RoPE over learned position embeddings** — parameterless, extrapolates beyond training length, used in Llama/Mistral.

**RMSNorm over LayerNorm** — removes mean-centering (unnecessary for transformers), faster, equivalent quality.

**SwiGLU over GELU** — gated activation consistently outperforms GELU at the same parameter budget. Hidden dim follows Llama: `round(⅔ × 4 × d_model / 64) × 64`.

**Concatenate-then-chunk tokenisation** — documents are joined with `<|endoftext|>` into a single flat array and sliced into fixed-length windows. No padding, full context at every step.

**bfloat16 AMP without GradScaler** — bfloat16 has the same exponent range as float32, so gradient scaling is unnecessary. float16 uses GradScaler automatically.

**Weight tying** — `lm_head.weight` shares parameters with `token_emb.weight` (GPT-2 convention), saving ~25M parameters for the default config.
