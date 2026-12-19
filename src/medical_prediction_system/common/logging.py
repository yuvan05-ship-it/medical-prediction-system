"""
Structured logging setup with Rich console output and optional WandB integration.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from rich.logging import RichHandler
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
import warnings


# Global logger registry
_loggers: Dict[str, logging.Logger] = {}
_console = Console()


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = None,
    log_file: str = "app.log",
    format_string: Optional[str] = None,
    rich_console: bool = True,
    wandb_enabled: bool = False,
    wandb_config: Optional[Dict[str, Any]] = None,
) -> logging.Logger:
    """
    Setup application logging.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_dir: Directory for log files (None = no file logging)
        log_file: Log file name
        format_string: Custom format string
        rich_console: Use Rich for console output
        wandb_enabled: Enable WandB logging
        wandb_config: WandB configuration dict

    Returns:
        Root logger
    """
    # Convert level string to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear existing handlers
    root_logger.handlers.clear()

    # Format
    if format_string is None:
        format_string = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"

    # Console handler with Rich
    if rich_console:
        console_handler = RichHandler(
            console=_console,
            show_time=True,
            show_level=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
        )
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S"))
        root_logger.addHandler(console_handler)
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S"))
        root_logger.addHandler(console_handler)

    # File handler
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S"))
        root_logger.addHandler(file_handler)

    # Suppress noisy loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("wandb").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    logging.getLogger("torchvision").setLevel(logging.WARNING)

    # WandB setup
    if wandb_enabled:
        try:
            import wandb
            wandb.init(**(wandb_config or {}))
            _loggers["wandb"] = wandb
        except ImportError:
            warnings.warn("wandb not installed, skipping WandB setup")

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance with caching.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Logger instance
    """
    if name not in _loggers:
        _loggers[name] = logging.getLogger(name)
    return _loggers[name]


class LoggerMixin:
    """Mixin to add logger to any class."""

    @property
    def logger(self) -> logging.Logger:
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__module__ + "." + self.__class__.__name__)
        return self._logger


def log_config(config: Dict[str, Any], logger: Optional[logging.Logger] = None, prefix: str = "Config") -> None:
    """Log configuration dictionary."""
    if logger is None:
        logger = get_logger("config")

    logger.info(f"{prefix}:")
    for key, value in config.items():
        if isinstance(value, dict):
            logger.info(f"  {key}:")
            for k, v in value.items():
                logger.info(f"    {k}: {v}")
        else:
            logger.info(f"  {key}: {value}")


def log_metrics(
    metrics: Dict[str, float],
    logger: Optional[logging.Logger] = None,
    prefix: str = "Metrics",
    step: Optional[int] = None,
) -> None:
    """Log metrics dictionary."""
    if logger is None:
        logger = get_logger("metrics")

    msg = f"{prefix}"
    if step is not None:
        msg += f" (step {step})"
    msg += ": "

    metric_strs = []
    for k, v in metrics.items():
        if isinstance(v, float):
            metric_strs.append(f"{k}={v:.4f}")
        else:
            metric_strs.append(f"{k}={v}")

    logger.info(msg + ", ".join(metric_strs))

    # Log to WandB if available
    if "wandb" in _loggers:
        try:
            import wandb
            wandb.log(metrics, step=step)
        except Exception:
            pass


class ProgressTracker:
    """Rich progress tracker for training loops."""

    def __init__(
        self,
        total_epochs: int,
        steps_per_epoch: int,
        description: str = "Training",
    ):
        self.total_epochs = total_epochs
        self.steps_per_epoch = steps_per_epoch
        self.description = description
        self.progress: Optional[Progress] = None
        self.epoch_task = None
        self.step_task = None

    def __enter__(self):
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=_console,
        )
        self.progress.start()

        self.epoch_task = self.progress.add_task(
            f"[cyan]{self.description} Epochs",
            total=self.total_epochs,
        )
        self.step_task = self.progress.add_task(
            "[green]Steps",
            total=self.steps_per_epoch,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.progress:
            self.progress.stop()

    def update_epoch(self, epoch: int, description: Optional[str] = None):
        """Update epoch progress."""
        if self.progress and self.epoch_task is not None:
            self.progress.update(self.epoch_task, advance=1, description=description or f"Epoch {epoch+1}/{self.total_epochs}")
            self.progress.reset(self.step_task, total=self.steps_per_epoch)

    def update_step(self, step: int, metrics: Optional[Dict[str, float]] = None):
        """Update step progress with optional metrics."""
        if self.progress and self.step_task is not None:
            desc = f"Step {step+1}/{self.steps_per_epoch}"
            if metrics:
                metric_str = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                desc += f" | {metric_str}"
            self.progress.update(self.step_task, advance=1, description=desc)

    def log(self, message: str):
        """Log message without breaking progress bar."""
        if self.progress:
            self.progress.console.print(message)


def create_progress_bar(
    total: int,
    description: str = "Processing",
) -> Progress:
    """Create a simple progress bar."""
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=_console,
    )
    task = progress.add_task(description, total=total)
    return progress, task


# Training-specific logging
class TrainingLogger:
    """Structured training logger with epoch/step tracking."""

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        log_every_n_steps: int = 50,
    ):
        self.logger = logger or get_logger("training")
        self.log_every_n_steps = log_every_n_steps
        self.epoch = 0
        self.step = 0
        self.epoch_metrics = {}
        self.best_metric = -float("inf")
        self.best_metric_name = "val_f1_macro"

    def start_epoch(self, epoch: int):
        self.epoch = epoch
        self.step = 0
        self.logger.info(f"=== Epoch {epoch} Started ===")

    def log_step(
        self,
        metrics: Dict[str, float],
        phase: str = "train",
    ):
        self.step += 1
        if self.step % self.log_every_n_steps == 0:
            msg = f"Epoch {self.epoch} | {phase} | Step {self.step}"
            metric_str = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            self.logger.info(f"{msg} | {metric_str}")

    def end_epoch(
        self,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ):
        self.logger.info(f"=== Epoch {self.epoch} Summary ===")
        self._log_metrics_dict("Train", train_metrics)
        self._log_metrics_dict("Val", val_metrics)

        # Check for best model
        metric_val = val_metrics.get(self.best_metric_name, -float("inf"))
        if metric_val > self.best_metric:
            self.best_metric = metric_val
            self.logger.info(f"[green]New best {self.best_metric_name}: {self.best_metric:.4f}[/green]")

    def _log_metrics_dict(self, prefix: str, metrics: Dict[str, float]):
        for k, v in metrics.items():
            if isinstance(v, float):
                self.logger.info(f"  {prefix}/{k}: {v:.4f}")
            elif isinstance(v, dict):
                self.logger.info(f"  {prefix}/{k}:")
                for k2, v2 in v.items():
                    self.logger.info(f"    {k2}: {v2:.4f}")
            else:
                self.logger.info(f"  {prefix}/{k}: {v}")


def log_model_summary(model: "torch.nn.Module", logger: Optional[logging.Logger] = None) -> None:
    """Log model architecture summary."""
    if logger is None:
        logger = get_logger("model")

    from medical_prediction_system.common.utils import count_parameters, format_parameter_count

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)

    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"  Total parameters: {format_parameter_count(total_params)} ({total_params:,})")
    logger.info(f"  Trainable parameters: {format_parameter_count(trainable_params)} ({trainable_params:,})")

    # Log layer info
    for name, module in model.named_children():
        n_params = count_parameters(module)
        if n_params > 0:
            logger.info(f"  {name}: {format_parameter_count(n_params)} ({type(module).__name__})")


# Import torch at bottom
try:
    import torch
except ImportError:
    torch = None