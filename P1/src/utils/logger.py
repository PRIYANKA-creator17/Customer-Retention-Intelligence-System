"""Structured logging with optional JSON output and prediction audit trail."""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


class JSONFormatter(logging.Formatter):
    """Structured JSON log formatter for machine-parseable output."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        # Attach extra fields if present
        for key in ("customer_id", "churn_probability", "risk_tier", "action", "duration_ms"):
            if hasattr(record, key):
                log_entry[key] = getattr(record, key)
        return json.dumps(log_entry, default=str)


def get_logger(name: str, level: str = "INFO", structured: bool = False) -> logging.Logger:
    """Create a configured logger.

    Args:
        name: Logger name (usually __name__).
        level: Log level string.
        structured: If True, use JSON formatter for console output.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    if structured:
        console.setFormatter(JSONFormatter())
    else:
        fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
        console.setFormatter(fmt)
    logger.addHandler(console)

    # File handler
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(log_dir / "app.log")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    )
    logger.addHandler(file_handler)

    return logger


def get_prediction_logger() -> logging.Logger:
    """Separate logger that writes prediction audit records as JSONL."""
    logger = logging.getLogger("prediction_audit")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    handler = logging.FileHandler(log_dir / "predictions.jsonl")
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

    return logger


def log_prediction(customer_id: str, churn_probability: float, risk_tier: str, **extra):
    """Write a single prediction event to the audit log."""
    pred_logger = get_prediction_logger()
    pred_logger.info(
        "prediction",
        extra={
            "customer_id": customer_id,
            "churn_probability": churn_probability,
            "risk_tier": risk_tier,
            **extra,
        },
    )
