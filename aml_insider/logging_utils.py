from __future__ import annotations

from loguru import logger
import sys
from pathlib import Path


def setup_logging(log_dir: str | Path = "logs", level: str = "INFO") -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level=level)
    logger.add(
        Path(log_dir) / "app.log",
        level=level,
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        enqueue=True,
        backtrace=False,
        diagnose=False,
    )


__all__ = ["setup_logging", "logger"]
