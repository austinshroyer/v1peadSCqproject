"""Structured logging: JSON-lines file + console + optional DuckDB sink.

Every module calls ``get_logger(__name__)``. Records carry an optional
``context`` dict (``logger.info("msg", extra={"context": {...}})``) which is
serialised into the JSON log and into the ``system_logs`` table when a
database sink is attached (``attach_db_sink``).
"""
from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CONFIGURED = False
_LOCK = threading.Lock()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        ctx = getattr(record, "context", None)
        if ctx:
            payload["context"] = ctx
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class DuckDBLogHandler(logging.Handler):
    """Writes WARNING+ (and selected INFO) records into system_logs.

    Uses short-lived connections via core.database so it never holds a lock.
    Failures to log are swallowed (logging must never break the pipeline).
    """

    def __init__(self, db_path: Path, level: int = logging.INFO) -> None:
        super().__init__(level)
        self.db_path = db_path
        self._local = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(self._local, "busy", False):
            return
        self._local.busy = True
        try:
            from core.database import connect

            ctx = getattr(record, "context", None)
            with connect(self.db_path, retries=2) as con:
                con.execute(
                    "INSERT INTO system_logs (ts, level, logger, message, context_json) VALUES (?, ?, ?, ?, ?)",
                    [
                        datetime.now(timezone.utc).replace(tzinfo=None),
                        record.levelname,
                        record.name,
                        record.getMessage()[:4000],
                        json.dumps(ctx, default=str) if ctx else None,
                    ],
                )
        except Exception:
            pass
        finally:
            self._local.busy = False


def configure_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    global _CONFIGURED
    with _LOCK:
        if _CONFIGURED:
            return
        root = logging.getLogger("pead")
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        root.propagate = False
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(console)
        if log_dir is not None:
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                fh = logging.FileHandler(log_dir / "pead.jsonl")
                fh.setFormatter(JsonFormatter())
                root.addHandler(fh)
            except Exception:
                pass
        _CONFIGURED = True


def attach_db_sink(db_path: Path, level: int = logging.INFO) -> None:
    root = logging.getLogger("pead")
    for h in root.handlers:
        if isinstance(h, DuckDBLogHandler):
            if h.db_path == db_path:
                return
            root.removeHandler(h)
    root.addHandler(DuckDBLogHandler(db_path, level))


def get_logger(name: str) -> logging.Logger:
    if not name.startswith("pead"):
        name = f"pead.{name}"
    return logging.getLogger(name)
