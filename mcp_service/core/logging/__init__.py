"""统一日志配置。

开发环境：彩色文本输出到控制台；
生产环境：JSON 输出到控制台 + RotatingFileHandler 文件。
所有日志都会通过 TraceFilter 自动带上当前请求的 trace id。
"""

from __future__ import annotations

import logging.config
import sys

from mcp_service.core.config import settings


def setup_logging() -> None:
    log_dir = settings.log_dir_path
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / settings.LOG_FILE_NAME

    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "()": (
                    "mcp_service.core.logging.formatters.colored_formatter."
                    "ColoredFormatter"
                ),
                "fmt": (
                    "[%(asctime)s] [%(levelname)s] <%(name)s> "
                    "%(pathname)s:%(lineno)d (%(funcName)s): "
                    "trace-id-%(trace_id)s | %(message)s"
                ),
            },
            "json": {
                "()": (
                    "mcp_service.core.logging.formatters.json_formatter."
                    "JSONFormatter"
                ),
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "json" if settings.is_production else "default",
                "stream": sys.stdout,
                "filters": ["trace"],
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "formatter": "json",
                "filename": str(log_file),
                "maxBytes": settings.LOG_MAX_BYTES,
                "backupCount": settings.LOG_BACKUP_COUNT,
                "encoding": "utf-8",
                "filters": ["trace"],
            },
        },
        "filters": {
            "trace": {
                "()": "mcp_service.core.logging.filters.trace_filter.TraceFilter",
            },
        },
        "root": {
            # "level": "INFO" if settings.is_production else "DEBUG",
            "level": "INFO",
            "handlers": ["console"] if not settings.is_production else ["console", "file"],
        },
        "loggers": {
            "uvicorn": {"level": "INFO", "propagate": True},
            "uvicorn.access": {"level": "WARNING", "propagate": True},
            "httpx": {"level": "WARNING", "propagate": True},
            "httpx2": {"level": "WARNING", "propagate": True},
            "httpcore": {"level": "INFO", "propagate": True},
            "httpcore2": {"level": "WARNING", "propagate": True},
            "grpc": {"level": "WARNING", "propagate": True},
            "huggingface_hub": {"level": "WARNING", "propagate": True},
            "sentence_transformers": {"level": "WARNING", "propagate": True},
            "transformers": {"level": "ERROR", "propagate": True},
        },
    }
    logging.config.dictConfig(logging_config)
