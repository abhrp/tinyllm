"""Training loop with AMP, gradient accumulation, and checkpointing."""

from __future__ import annotations

import inspect
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch import Tensor
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from models.transformer import GPT, GPTConfig
from training.scheduler import get_cosine_schedule_with_warmup
from utils.device import get_amp_context
from utils.logging import get_logger, log_metrics


@dataclass
class TrainingConfig:
    """Hyperparameters for the training loop.

    Attributes:
        batch_size (int): Per-device batch size.
        gradient_accumulation_steps (int): Micro-batches before a weight update.
        max_steps (int): Total optimiser steps (not micro-steps).
        eval_interval (int): Run validation every N steps.
        checkpoint_interval (int): Save a checkpoint every N steps.
        checkpoint_dir (str): Directory for saved checkpoints.
        learning_rate (float): Peak learning rate.
        weight_decay (float): AdamW weight decay.
        beta1 (float): AdamW β₁. Default: 0.9.
        beta2 (float): AdamW β₂. Default: 0.95.
        grad_clip (float): Max gradient norm. 0 disables clipping.
        warmup_steps (int): Linear LR warmup steps.
        min_lr (float): Floor LR after cosine decay.
        use_amp (bool): Enable automatic mixed precision.
        amp_dtype (str): "bfloat16" or "float16".
        compile_model (bool): Apply ``torch.compile`` to the model.
        log_interval (int): Log training metrics every N steps.
        seed (int): Random seed (informational; caller sets it).
    """

    batch_size: int = 32
    gradient_accumulation_steps: int = 4
    max_steps: int = 50000
    eval_interval: int = 500
    checkpoint_interval: int = 2000
    checkpoint_dir: str = "checkpoints/"
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 2000
    min_lr: float = 3e-5
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    compile_model: bool = False  # Disabled by default; enable via config
    log_interval: int = 50
    seed: int = 42
    # Internal state – not from YAML
    _step: int = field(default=0, init=False, repr=False)


class Trainer:
    """Manages the full training loop for a GPT model.

    Handles:
    - AdamW optimiser (fused on CUDA)
    - Cosine LR schedule with warmup
    - Automatic mixed precision (AMP)
    - Gradient accumulation
    - Gradient clipping
    - Periodic evaluation and checkpointing
    - Weights & Biases metric logging

    Args:
        model (GPT): The model to train.
        train_loader (DataLoader): Training data iterator.
        val_loader (DataLoader): Validation data iterator.
        config (TrainingConfig): Training hyperparameters.
        device (torch.device): Target device.
    """

    def __init__(
        self,
        model: GPT,
        train_loader: DataLoader[tuple[Tensor, Tensor]],
        val_loader: DataLoader[tuple[Tensor, Tensor]],
        config: TrainingConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger: logging.Logger = get_logger()
        self.global_step: int = 0

        # Compile model if requested (must happen after weight-tying)
        if config.compile_model:
            self.logger.info("Compiling model with torch.compile …")
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        # Optimiser — use fused AdamW on CUDA for speed
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device.type == "cuda"
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(config.beta1, config.beta2),
            fused=use_fused,
        )
        self.logger.info("Optimiser: AdamW (fused=%s)", use_fused)

        # LR scheduler
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps,
            peak_lr=config.learning_rate,
            min_lr=config.min_lr,
        )

        # GradScaler only for float16 (bfloat16 has sufficient dynamic range)
        self.scaler: GradScaler | None = None
        if config.use_amp and config.amp_dtype == "float16" and device.type == "cuda":
            self.scaler = GradScaler()

        # AMP context factory
        self._amp_ctx = lambda: get_amp_context(  # noqa: E731
            device,
            dtype_str=config.amp_dtype,
            enabled=config.use_amp,
        )

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _train_micro_step(
        self,
        input_ids: Tensor,
        targets: Tensor,
    ) -> float:
        """Run one micro-batch forward+backward and return the raw loss.

        The loss is divided by ``gradient_accumulation_steps`` before
        backpropagation so gradients accumulate correctly.

        Args:
            input_ids (Tensor): Shape ``(B, T)``.
            targets (Tensor): Shape ``(B, T)``.

        Returns:
            float: Unscaled loss value for logging.
        """
        input_ids = input_ids.to(self.device)
        targets = targets.to(self.device)

        with self._amp_ctx():
            logits = self.model(input_ids)  # (B, T, vocab_size)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
            loss_scaled = loss / self.config.gradient_accumulation_steps

        if self.scaler is not None:
            self.scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        return loss.item()

    def _optimiser_step(self) -> None:
        """Unscale, clip, and apply accumulated gradients."""
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Run the validation set and return loss + perplexity.

        Returns:
            dict[str, float]: Keys ``"val_loss"`` and ``"val_ppl"``.
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for input_ids, targets in self.val_loader:
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)
            with self._amp_ctx():
                logits = self.model(input_ids)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                )
            total_loss += loss.item()
            n_batches += 1

        self.model.train()

        avg_loss = total_loss / max(1, n_batches)
        return {"val_loss": avg_loss, "val_ppl": math.exp(avg_loss)}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        """Save model, optimiser, scheduler, and training state.

        Args:
            path (str): Destination file path (e.g., ``checkpoints/step_1000.pt``).
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Access underlying model if torch.compile wrapped it
        raw_model = getattr(self.model, "_orig_mod", self.model)
        torch.save(
            {
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "global_step": self.global_step,
                "config": raw_model.config.to_dict(),
            },
            path,
        )
        self.logger.info("Checkpoint saved → %s", path)

    def load_checkpoint(self, path: str) -> None:
        """Restore model, optimiser, scheduler, and training state.

        Args:
            path (str): Path to a checkpoint saved by ``save_checkpoint``.
        """
        checkpoint: dict[str, Any] = torch.load(path, map_location=self.device)
        raw_model = getattr(self.model, "_orig_mod", self.model)
        raw_model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.logger.info("Checkpoint loaded ← %s (step %d)", path, self.global_step)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop up to ``config.max_steps``."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        train_iter: Iterator[tuple[Tensor, Tensor]] = iter(self.train_loader)
        accum_loss = 0.0

        self.logger.info(
            "Starting training: %d steps, grad_accum=%d, amp=%s (%s)",
            self.config.max_steps,
            self.config.gradient_accumulation_steps,
            self.config.use_amp,
            self.config.amp_dtype,
        )

        while self.global_step < self.config.max_steps:
            # Accumulate gradients over micro-batches
            for micro_step in range(self.config.gradient_accumulation_steps):
                try:
                    input_ids, targets = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    input_ids, targets = next(train_iter)

                loss = self._train_micro_step(input_ids, targets)
                accum_loss += loss

            self._optimiser_step()
            self.global_step += 1
            avg_loss = accum_loss / self.config.gradient_accumulation_steps
            accum_loss = 0.0

            # Logging
            if self.global_step % self.config.log_interval == 0:
                lr = self.scheduler.get_last_lr()[0]
                log_metrics(
                    {"train_loss": avg_loss, "lr": lr},
                    step=self.global_step,
                )

            # Evaluation
            if self.global_step % self.config.eval_interval == 0:
                val_metrics = self.evaluate()
                log_metrics(val_metrics, step=self.global_step)

            # Checkpointing
            if self.global_step % self.config.checkpoint_interval == 0:
                ckpt_path = os.path.join(
                    self.config.checkpoint_dir,
                    f"step_{self.global_step:06d}.pt",
                )
                self.save_checkpoint(ckpt_path)

        self.logger.info("Training complete at step %d.", self.global_step)
