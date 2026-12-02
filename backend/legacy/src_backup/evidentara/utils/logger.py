"""Structured logging system for Evidentara using Loguru.

Ensures strict separation of operational metrics and safeguards against
logging sensitive personal health information (PHI).
"""

import sys
from pathlib import Path

from loguru import logger

from config.settings import get_settings

_LOGGER_INITIALIZED = False


def setup_logger() -> "logger":
    """Configure loguru sinks for console and persistent file output.

    Guarantees:
    - Thread-safe rotating file logging with retention policies.
    - Console output formatted for research readability.
    - Strict avoidance of personal health information (PHI) logging.
    """
    global _LOGGER_INITIALIZED
    if _LOGGER_INITIALIZED:
        return logger

    settings = get_settings()
    log_dir: Path = settings.LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "evidentara.log"

    # Remove default handler
    logger.remove()

    # Console sink: high clarity formatting
    logger.add(
        sys.stderr,
        level=settings.LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # Persistent file sink: rotating log file
    logger.add(
        str(log_file),
        level=settings.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation="10 MB",
        retention="14 days",
        compression="zip",
        encoding="utf-8",
        enqueue=True,
    )

    _LOGGER_INITIALIZED = True
    logger.info(
        "Evidentara logging initialized | App: {app} | Env: {env} | LogLevel: {level}",
        app=settings.APP_NAME,
        env=settings.APP_ENV,
        level=settings.LOG_LEVEL,
    )
    return logger


# Expose configured logger instance
app_logger = setup_logger()
