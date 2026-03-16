"""Training entry point for tinyllm.

Usage:
    uv run scripts/train.py --config config/train_local.yaml
    uv run scripts/train.py --config config/train_local.yaml --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

import yaml

# Ensure project root is on the path when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import build_dataset_from_hf, get_dataloader
from models.transformer import GPT, GPTConfig
from training.trainer import Trainer, TrainingConfig
from utils.device import get_device
from utils.logging import get_logger, init_wandb, setup_logging
from utils.seed import set_seed


def _load_config(path: str) -> dict[str, Any]:
    """Load a YAML config file and return as a nested dict.

    Args:
        path (str): Path to the YAML config file.

    Returns:
        dict[str, Any]: Parsed configuration.
    """
    with open(path) as f:
        return yaml.safe_load(f)  # type: ignore[no-any-return]


def _build_model_config(cfg: dict[str, Any]) -> GPTConfig:
    """Construct a GPTConfig from the ``model:`` section of the YAML.

    Args:
        cfg (dict[str, Any]): Full parsed config dict.

    Returns:
        GPTConfig: Model hyperparameter configuration.
    """
    m = cfg["model"]
    return GPTConfig(
        vocab_size=m["vocab_size"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        max_seq_len=m["max_seq_len"],
        dropout=m.get("dropout", 0.1),
        ffn_type=m.get("ffn_type", "swiglu"),
    )


def _build_training_config(cfg: dict[str, Any]) -> TrainingConfig:
    """Construct a TrainingConfig from the ``training:`` section of the YAML.

    Args:
        cfg (dict[str, Any]): Full parsed config dict.

    Returns:
        TrainingConfig: Training hyperparameter configuration.
    """
    t = cfg["training"]
    return TrainingConfig(
        batch_size=t["batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        max_steps=t["max_steps"],
        eval_interval=t["eval_interval"],
        checkpoint_interval=t["checkpoint_interval"],
        checkpoint_dir=t["checkpoint_dir"],
        learning_rate=t["learning_rate"],
        weight_decay=t["weight_decay"],
        beta1=t.get("beta1", 0.9),
        beta2=t.get("beta2", 0.95),
        grad_clip=t.get("grad_clip", 1.0),
        warmup_steps=t["warmup_steps"],
        min_lr=t["min_lr"],
        use_amp=t.get("use_amp", True),
        amp_dtype=t.get("amp_dtype", "bfloat16"),
        compile_model=t.get("compile_model", False),
        log_interval=t.get("log_interval", 50),
        seed=t.get("seed", 42),
    )


def main() -> None:
    """Parse arguments, build all components, and run training."""
    parser = argparse.ArgumentParser(description="Train a GPT language model")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 5 training steps only (sanity check)",
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)

    # --- Logging ---
    log_cfg = cfg.get("logging", {})
    logger = setup_logging(log_cfg.get("level", "INFO"))

    # --- Seed ---
    train_cfg_raw = cfg.get("training", {})
    seed = train_cfg_raw.get("seed", 42)
    set_seed(seed)
    logger.info("Random seed: %d", seed)

    # --- Device ---
    device = get_device()
    logger.info("Device: %s", device)

    # --- Configs ---
    model_config = _build_model_config(cfg)
    training_config = _build_training_config(cfg)

    if args.dry_run:
        # dataclasses.replace() is safe: ignores init=False fields, no dict spread
        training_config = dataclasses.replace(
            training_config,
            batch_size=4,
            gradient_accumulation_steps=1,
            max_steps=5,
            eval_interval=999,
            checkpoint_interval=999,
            compile_model=False,
            log_interval=1,
        )
        logger.info("Dry-run mode: training for 5 steps only")

    # --- W&B ---
    if log_cfg.get("use_wandb", False) and not args.dry_run:
        init_wandb(
            project=log_cfg.get("wandb_project", "tinyllm"),
            run_name=log_cfg.get("wandb_run_name"),
            config=cfg,
        )

    # --- Data ---
    data_cfg = cfg["data"]
    logger.info("Loading dataset: %s …", data_cfg["dataset_name"])
    train_ds = build_dataset_from_hf(
        dataset_name=data_cfg["dataset_name"],
        split=data_cfg["split_train"],
        seq_len=data_cfg["max_seq_len"],
        encoding_name=data_cfg.get("tokenizer", "gpt2"),
        streaming=data_cfg.get("streaming", False),
        # 500 docs × ~300 tokens ≈ 150K tokens → ~293 windows at seq_len=512
        max_samples=500 if args.dry_run else None,
    )
    val_ds = build_dataset_from_hf(
        dataset_name=data_cfg["dataset_name"],
        split=data_cfg["split_val"],
        seq_len=data_cfg["max_seq_len"],
        encoding_name=data_cfg.get("tokenizer", "gpt2"),
        streaming=data_cfg.get("streaming", False),
        max_samples=50 if args.dry_run else None,
    )

    train_loader = get_dataloader(
        train_ds,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
    )
    val_loader = get_dataloader(
        val_ds,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # --- Model ---
    model = GPT(model_config)
    n_params = model.get_num_params()
    logger.info(
        "GPT model: %d layers, d_model=%d, n_heads=%d — %.2fM parameters",
        model_config.n_layers,
        model_config.d_model,
        model_config.n_heads,
        n_params / 1e6,
    )

    # --- Train ---
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
    )
    trainer.train()


if __name__ == "__main__":
    main()
