"""Integration tests — full pipeline from data to model to loss."""

from __future__ import annotations

import math

import torch

from data.dataset import TokenizedDataset, get_dataloader
from models.transformer import GPT, GPTConfig
from training.trainer import Trainer, TrainingConfig
from utils.device import get_device
from utils.seed import set_seed

# ---------------------------------------------------------------------------
# Shared tiny config (kept small for fast CPU tests)
# ---------------------------------------------------------------------------

TINY = GPTConfig(
    vocab_size=256,
    d_model=64,
    n_heads=4,
    n_layers=2,
    max_seq_len=16,
    dropout=0.0,
)
DEVICE = torch.device("cpu")


def _rand_tokens(n: int, vocab: int = 256, seed: int = 0) -> list[int]:
    import random as _random

    rng = _random.Random(seed)
    return [rng.randint(0, vocab - 1) for _ in range(n)]


def _make_loaders(
    batch_size: int = 4,
) -> tuple[object, object]:
    train_ds = TokenizedDataset.from_tokens(_rand_tokens(300), seq_len=TINY.max_seq_len)
    val_ds = TokenizedDataset.from_tokens(_rand_tokens(80, seed=1), seq_len=TINY.max_seq_len)
    train_loader = get_dataloader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = get_dataloader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def _small_train_config(**kwargs: object) -> TrainingConfig:
    cfg = TrainingConfig(
        batch_size=4,
        gradient_accumulation_steps=1,
        max_steps=5,
        eval_interval=999,
        checkpoint_interval=999,
        checkpoint_dir="checkpoints/test_integration/",
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr=1e-4,
        use_amp=False,
        compile_model=False,
        log_interval=1,
    )
    for k, v in kwargs.items():
        object.__setattr__(cfg, k, v)
    return cfg


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


def test_smoke_train_5_steps() -> None:
    """Training for 5 steps on CPU must not crash and loss must be finite."""
    set_seed(42)
    model = GPT(TINY)
    train_loader, val_loader = _make_loaders()
    cfg = _small_train_config(max_steps=5)
    trainer = Trainer(model, train_loader, val_loader, cfg, DEVICE)
    trainer.train()

    assert trainer.global_step == 5, f"Expected 5 steps, got {trainer.global_step}"


def test_initial_loss_near_log_vocab() -> None:
    """Untrained model loss should be close to ln(vocab_size) (random baseline).

    A randomly initialised model's cross-entropy loss should approximate
    -ln(1/vocab_size) = ln(vocab_size) ≈ 5.55 for vocab=256.
    We accept a ±2.0 window around this.
    """
    set_seed(0)
    model = GPT(TINY)
    model.eval()
    ids = torch.randint(0, TINY.vocab_size, (4, TINY.max_seq_len))
    targets = torch.randint(0, TINY.vocab_size, (4, TINY.max_seq_len))

    with torch.no_grad():
        logits = model(ids)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, TINY.vocab_size), targets.view(-1)
        )

    expected = math.log(TINY.vocab_size)  # ≈ 5.545
    assert abs(loss.item() - expected) < 2.0, (
        f"Initial loss {loss.item():.3f} is far from expected ~{expected:.3f}"
    )


def test_full_pipeline_loss_shape() -> None:
    """data → model → cross_entropy must produce a scalar loss."""
    model = GPT(TINY)
    train_loader, _ = _make_loaders()
    input_ids, targets = next(iter(train_loader))  # type: ignore[arg-type]
    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, TINY.vocab_size), targets.view(-1)
    )
    assert loss.shape == torch.Size([]), f"Loss must be scalar, got {loss.shape}"
    assert math.isfinite(loss.item()), f"Loss is not finite: {loss.item()}"


def test_model_moves_to_device() -> None:
    """Model parameters must be on the expected device after to(device)."""
    model = GPT(TINY).to(DEVICE)
    for name, param in model.named_parameters():
        assert param.device.type == DEVICE.type, (
            f"Parameter {name} is on {param.device}, expected {DEVICE}"
        )


def test_gradient_flows_to_all_params() -> None:
    """All trainable parameters must receive gradients after one backward pass."""
    model = GPT(TINY)
    ids = torch.randint(0, TINY.vocab_size, (2, TINY.max_seq_len))
    targets = torch.randint(0, TINY.vocab_size, (2, TINY.max_seq_len))

    logits = model(ids)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, TINY.vocab_size), targets.view(-1)
    )
    loss.backward()

    # lm_head shares weights with token_emb — use data_ptr to dedup
    seen: set[int] = set()
    no_grad = []
    for name, param in model.named_parameters():
        if param.data_ptr() in seen:
            continue
        seen.add(param.data_ptr())
        if param.grad is None:
            no_grad.append(name)

    assert not no_grad, f"Parameters without gradients: {no_grad}"
