"""Tests for training/scheduler.py and training/trainer.py."""

from __future__ import annotations

import math
import os
import tempfile

import torch
import torch.optim as optim

from data.dataset import TokenizedDataset, get_dataloader
from models.transformer import GPT, GPTConfig
from training.scheduler import get_cosine_schedule_with_warmup
from training.trainer import Trainer, TrainingConfig

# ---------------------------------------------------------------------------
# Shared tiny config
# ---------------------------------------------------------------------------

TINY = GPTConfig(
    vocab_size=256,
    d_model=64,
    n_heads=4,
    n_layers=2,
    max_seq_len=16,
    dropout=0.0,
    ffn_type="swiglu",
)

DEVICE = torch.device("cpu")


def _tiny_train_config(**overrides: object) -> TrainingConfig:
    cfg = TrainingConfig(
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=5,
        eval_interval=999,
        checkpoint_interval=999,
        checkpoint_dir="checkpoints/test_tmp/",
        learning_rate=1e-3,
        warmup_steps=2,
        min_lr=1e-4,
        use_amp=False,
        compile_model=False,
        log_interval=1,
    )
    for k, v in overrides.items():
        object.__setattr__(cfg, k, v)
    return cfg


def _make_loader() -> tuple[object, object]:
    """Build tiny train/val loaders from synthetic token IDs within TINY.vocab_size."""
    import random as _random
    rng = _random.Random(0)
    # 200 tokens in [0, vocab_size) for train, 50 for val
    train_tokens = [rng.randint(0, TINY.vocab_size - 1) for _ in range(200)]
    val_tokens = [rng.randint(0, TINY.vocab_size - 1) for _ in range(50)]
    train_ds = TokenizedDataset.from_tokens(train_tokens, seq_len=TINY.max_seq_len)
    val_ds = TokenizedDataset.from_tokens(val_tokens, seq_len=TINY.max_seq_len)
    train_loader = get_dataloader(train_ds, batch_size=2, shuffle=False, num_workers=0)
    val_loader = get_dataloader(val_ds, batch_size=2, shuffle=False, num_workers=0)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Scheduler tests
# ---------------------------------------------------------------------------


def test_scheduler_warmup_increases() -> None:
    """LR must increase monotonically during warmup."""
    model = torch.nn.Linear(4, 4)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps=5, max_steps=20, peak_lr=1e-3, min_lr=1e-4)

    lrs = []
    for _ in range(5):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    for i in range(1, len(lrs)):
        assert lrs[i] >= lrs[i - 1], f"LR did not increase at step {i}: {lrs}"


def test_scheduler_cosine_decay_decreases() -> None:
    """LR must decrease (on average) during cosine phase."""
    model = torch.nn.Linear(4, 4)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps=2, max_steps=20, peak_lr=1e-3, min_lr=1e-4)

    # Fast-forward through warmup
    for _ in range(2):
        opt.step()
        sched.step()

    peak = opt.param_groups[0]["lr"]

    for _ in range(18):
        opt.step()
        sched.step()

    final = opt.param_groups[0]["lr"]
    assert final < peak, f"LR did not decrease: peak={peak}, final={final}"


def test_scheduler_min_lr_floor() -> None:
    """LR must never drop below min_lr."""
    peak_lr, min_lr = 1e-3, 1e-4
    model = torch.nn.Linear(4, 4)
    opt = optim.Adam(model.parameters(), lr=peak_lr)
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps=2, max_steps=10, peak_lr=peak_lr, min_lr=min_lr)

    for _ in range(30):  # beyond max_steps
        opt.step()
        sched.step()
        lr = opt.param_groups[0]["lr"]
        assert lr >= min_lr - 1e-9, f"LR {lr} dropped below min_lr {min_lr}"


def test_scheduler_constant_after_max_steps() -> None:
    """LR must be constant at min_lr after max_steps."""
    peak_lr, min_lr = 1e-3, 1e-4
    model = torch.nn.Linear(4, 4)
    opt = optim.Adam(model.parameters(), lr=peak_lr)
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps=2, max_steps=10, peak_lr=peak_lr, min_lr=min_lr)

    for _ in range(15):  # advance well past max_steps
        opt.step()
        sched.step()

    lrs_post = []
    for _ in range(5):
        opt.step()
        sched.step()
        lrs_post.append(opt.param_groups[0]["lr"])

    assert all(
        math.isclose(lr, lrs_post[0], rel_tol=1e-6) for lr in lrs_post
    ), "LR not constant after max_steps"


# ---------------------------------------------------------------------------
# Trainer tests
# ---------------------------------------------------------------------------


def test_trainer_loss_decreases_overfit() -> None:
    """Loss must decrease when overfitting a single batch for 20 steps."""
    model = GPT(TINY)
    train_loader, val_loader = _make_loader()
    cfg = _tiny_train_config(max_steps=20, learning_rate=5e-3)
    trainer = Trainer(model, train_loader, val_loader, cfg, DEVICE)

    # Grab one fixed batch
    input_ids, targets = next(iter(train_loader))

    first_loss = None
    last_loss = None
    for _ in range(20):
        loss = trainer._train_micro_step(input_ids, targets)
        trainer._optimiser_step()
        trainer.global_step += 1
        if first_loss is None:
            first_loss = loss
        last_loss = loss

    assert last_loss < first_loss, (  # type: ignore[operator]
        f"Loss did not decrease: first={first_loss:.4f}, last={last_loss:.4f}"
    )


def test_trainer_evaluate_returns_finite() -> None:
    """evaluate() must return finite loss and perplexity."""
    model = GPT(TINY)
    train_loader, val_loader = _make_loader()
    trainer = Trainer(model, train_loader, val_loader, _tiny_train_config(), DEVICE)
    metrics = trainer.evaluate()
    assert math.isfinite(metrics["val_loss"]), "val_loss is not finite"
    assert math.isfinite(metrics["val_ppl"]), "val_ppl is not finite"
    assert metrics["val_ppl"] > 1.0, "Perplexity must be > 1"


def test_checkpoint_roundtrip() -> None:
    """save_checkpoint + load_checkpoint must preserve model outputs."""
    model = GPT(TINY)
    train_loader, val_loader = _make_loader()
    trainer = Trainer(model, train_loader, val_loader, _tiny_train_config(), DEVICE)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test.pt")
        trainer.save_checkpoint(ckpt_path)

        # Modify model weights and reload
        new_model = GPT(TINY)
        new_trainer = Trainer(new_model, train_loader, val_loader, _tiny_train_config(), DEVICE)
        new_trainer.load_checkpoint(ckpt_path)

        # Both models must produce identical outputs
        ids = torch.randint(0, TINY.vocab_size, (1, TINY.max_seq_len))
        model.eval()
        new_model.eval()
        with torch.no_grad():
            logits_orig = model(ids)
            logits_loaded = new_model(ids)

        assert torch.allclose(logits_orig, logits_loaded, atol=1e-6), (
            "Checkpoint round-trip changed model outputs"
        )


def test_trainer_full_loop_no_crash() -> None:
    """Full trainer.train() for 5 steps must not raise any exception."""
    model = GPT(TINY)
    train_loader, val_loader = _make_loader()
    cfg = _tiny_train_config(max_steps=5)
    trainer = Trainer(model, train_loader, val_loader, cfg, DEVICE)
    trainer.train()
    assert trainer.global_step == 5
