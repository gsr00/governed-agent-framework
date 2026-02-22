"""Logging configuration for the FastAPI service."""

import logging


LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: str) -> logging.Logger:
    """Configure root logging and return an application logger."""
    log_level: int = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=log_level, format=LOG_FORMAT)
    return logging.getLogger("app")
