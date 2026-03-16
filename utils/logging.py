"""Logging setup and Weights & Biases integration."""

import logging
from typing import Any

_logger: logging.Logger | None = None


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure stdlib logging with a clean formatter.

    Args:
        level (str): Logging level string (e.g., "INFO", "DEBUG"). Default: "INFO".

    Returns:
        logging.Logger: Configured root logger for tinyllm.
    """
    global _logger

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _logger = logging.getLogger("tinyllm")
    _logger.setLevel(numeric_level)
    return _logger


def get_logger() -> logging.Logger:
    """Return the tinyllm logger, initialising with INFO if not yet set up.

    Returns:
        logging.Logger: The tinyllm logger.
    """
    global _logger
    if _logger is None:
        return setup_logging()
    return _logger


def init_wandb(
    project: str,
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Initialise a Weights & Biases run.

    Args:
        project (str): W&B project name.
        run_name (str | None): Optional run name. Auto-generated if None.
        config (dict | None): Hyperparameter dict to log to W&B.
    """
    try:
        import wandb  # type: ignore[import-untyped]

        wandb.init(project=project, name=run_name, config=config or {})
    except ImportError:
        get_logger().warning("wandb not installed; skipping W&B initialisation.")


def log_metrics(metrics: dict[str, float], step: int) -> None:
    """Log metrics to both the Python logger and W&B (if initialised).

    Args:
        metrics (dict[str, float]): Metric name → value pairs.
        step (int): Global training step.
    """
    logger = get_logger()
    metric_str = "  ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
    logger.info("step %d | %s", step, metric_str)

    try:
        import wandb  # type: ignore[import-untyped]

        if wandb.run is not None:
            wandb.log(metrics, step=step)
    except ImportError:
        pass
