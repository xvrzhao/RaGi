"""MCP 服务配置。

使用 pydantic-settings 从环境变量 / 项目根目录的 ``.env`` 读取配置。
所有服务运行参数都集中在这里，tool 函数只接收 queries，不暴露调参入口。
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"


class Settings(BaseSettings):
    # ---- 服务 ----
    ENV: Environment = Environment.DEVELOPMENT
    APP_NAME: str = "Embedding RAG MCP"
    MCP_HOST: str = "127.0.0.1"
    MCP_PORT: int = 8000
    MCP_PATH: str = "/mcp"

    # ---- Milvus ----
    MILVUS_URI: str = "http://localhost:19530"
    MAIN_COLLECTION_NAME: str = "chunks"
    IMAGE_COLLECTION_NAME: str = "image_chunks"
    MULTIMODAL_DIM: int = 512

    # ---- 检索 ----
    RETRIEVAL_TOP_K: int = 3
    RETRIEVAL_CANDIDATE_K: int | None = None
    RETRIEVAL_RRF_K: int = 60

    # ---- 图片 ----
    # 本地图片回退目录（按 {image_id}.png/.jpg/.jpeg/.webp 查找）
    IMAGE_ASSET_DIR: str = "./examples/pdf-rag-chunker/rag_output/assets/images"
    # 本地图片 builder 的根目录（用于解析 image_uri 相对路径）
    IMAGE_BASE_DIR: str = "./examples/pdf-rag-chunker/rag_output"
    IMAGE_SCORE_THRESHOLD: float | None = None

    # ---- 日志 ----
    LOG_DIR: str = "logs"
    LOG_FILE_NAME: str = "mcp.log"
    LOG_MAX_BYTES: int = 500 * 1024 * 1024
    LOG_BACKUP_COUNT: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @property
    def is_production(self) -> bool:
        return self.ENV == Environment.PRODUCTION

    @property
    def image_asset_path(self) -> Path:
        return Path(self.IMAGE_ASSET_DIR).resolve()

    @property
    def image_base_path(self) -> Path:
        return Path(self.IMAGE_BASE_DIR).resolve()

    @property
    def log_dir_path(self) -> Path:
        return Path(self.LOG_DIR).resolve()


settings = Settings()
