"""Layout-aware PDF parsing and chunking pipeline for RAG.

This package implements the human-review stage described in the project brief:
parse -> clean -> chunk -> export, without embedding, database writes or VLM calls.
"""

from .config import PARSER_VERSION, AppConfig, default_config

__all__ = ["AppConfig", "PARSER_VERSION", "default_config"]
