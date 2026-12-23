"""统一的模型请求接口与默认实现。

`MilvusOperator` 只依赖 `ModelClient` 接口，不关心模型是本地实例还是外部 HTTP 服务。
接口方法的入参和返回结构保持稳定；`DefaultModelClient` 内部的 URL、模型名、请求格式、
超时和健康检查参数都属于实现细节，后续模型服务更换时可以修改这些实现而不影响调用方。
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx2

if TYPE_CHECKING:  # 避免仅导入接口时触发 torch/FlagEmbedding 的加载
    from FlagEmbedding import BGEM3FlagModel


class ModelClientError(RuntimeError):
    """模型请求失败。"""


class ModelClientInitializationError(ModelClientError):
    """模型客户端初始化或启动健康检查失败。"""


@dataclass(frozen=True)
class TextEmbeddingResult:
    """文本向量结果：dense 与 sparse 与输入文本顺序一一对应。"""

    dense: list[list[float]]
    sparse: list[dict[int, float]]


class ModelClient(Protocol):
    """模型请求统一接口（结构与 Go interface 类似，按方法签名匹配实现）。

    以下方法签名是稳定契约：
    - embed_texts(texts) -> TextEmbeddingResult
    - describe_image(image_bytes, prompt) -> str
    - embed_clip_texts(texts) -> list[list[float]]
    - embed_clip_images(images) -> list[list[float]]
    内部是本地模型还是 HTTP 请求、具体模型服务和请求参数如何变化，均由实现类自行处理。
    """

    async def initialize(self) -> None:
        """加载实现所需资源，并验证所依赖的模型服务可用。"""
        ...

    async def close(self) -> None:
        """释放模型和网络资源。"""
        ...

    async def embed_texts(self, texts: list[str]) -> TextEmbeddingResult:
        """生成文本的稠密/稀疏向量，返回顺序与 texts 一致。"""
        ...

    async def describe_image(self, image_bytes: bytes, prompt: str) -> str:
        """按调用方 prompt 描述图片，只返回模型生成的文本。"""
        ...

    async def embed_clip_texts(self, texts: list[str]) -> list[list[float]]:
        """生成与图片向量同一空间的 CLIP 文本向量。"""
        ...

    async def embed_clip_images(self, images: list[bytes]) -> list[list[float]]:
        """生成图片的 CLIP 向量，返回顺序与 images 一致。"""
        ...


class DefaultModelClient:
    """当前默认模型实现。

    实现细节（后续更换模型服务时可能调整）：
    - text embedding：进程内加载本地 BGE-M3，一次返回 dense + sparse；
    - VLM：调用 Ollama 的 gemma3:4b `/api/chat` 接口；
    - CLIP：调用 localhost:8001 的 `/embed/text` 和 `/embed/image` 接口。
    """

    # 以下配置仅属于默认实现，不作为 MCP 服务配置或环境变量暴露。
    BGE_MODEL_NAME = "BAAI/bge-m3"
    TEXT_EMBEDDING_DIM = 1024

    OLLAMA_BASE_URL = "http://localhost:11434"
    VLM_MODEL = "gemma3:4b"
    OLLAMA_TIMEOUT_SECONDS = 120.0

    CLIP_BASE_URL = "http://localhost:8001"
    CLIP_EMBEDDING_DIM = 512
    CLIP_TIMEOUT_SECONDS = 30.0

    HEALTHCHECK_TEXT = "health check"
    HEALTHCHECK_PROMPT = "请用一句话描述这张图片。"
    # 64x64 纯白 PNG，初始化健康检查使用，不依赖本地文件。
    HEALTHCHECK_IMAGE_PNG = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PMQ0AAAwDoPo33UrYvQQckD4XAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAYHLAMpT0sIcNbcEAAAAAElFTkSuQmCC"
    )

    def __init__(self) -> None:
        self._model: BGEM3FlagModel | None = None
        self._http: httpx2.AsyncClient | None = None
        self._initialized = False
        # 同一个 BGE-M3 模型实例不并发推理，避免线程切换或 GPU 资源竞争。
        self._embed_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """加载模型并实际调用所有模型接口做启动健康检查。

        任一模型或服务不可用时立即抛出 `ModelClientInitializationError`，并清理
        已创建的 HTTP 客户端，避免服务启动后到请求时才暴露问题。
        """
        if self._initialized:
            return

        self._http = httpx2.AsyncClient()
        try:
            try:
                self._model = await asyncio.to_thread(self._load_bge_model)
            except Exception as exc:
                raise ModelClientInitializationError(
                    f"text embedding 模型加载失败（{self.BGE_MODEL_NAME}）: {exc}"
                ) from exc

            await self._check_text_embedding()
            await self._check_vlm()
            await self._check_clip_text()
            await self._check_clip_image()
            self._initialized = True
        except Exception:
            await self._close_http()
            self._model = None
            self._initialized = False
            raise

    async def close(self) -> None:
        """关闭 HTTP 客户端并释放模型引用。"""
        await self._close_http()
        self._model = None
        self._initialized = False

    async def _close_http(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    # ------------------------------------------------------------------
    # text embedding（实现：本地 BGE-M3）
    # ------------------------------------------------------------------

    def _load_bge_model(self) -> BGEM3FlagModel:
        import torch
        from FlagEmbedding import BGEM3FlagModel

        print(">>> 初始化模型: 开始")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = BGEM3FlagModel(
            self.BGE_MODEL_NAME,
            normalize_embeddings=True,
            devices=device,
            use_fp16=False,
        )
        print(">>> 初始化模型: 结束")
        return model

    async def embed_texts(self, texts: list[str]) -> TextEmbeddingResult:
        """把文本列表编码为 dense + sparse 向量（实现细节可能随模型服务变化）。"""
        if not texts:
            return TextEmbeddingResult(dense=[], sparse=[])

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"第 {index} 个 text 必须是字符串，实际为 {type(text).__name__}")

        model = self._model
        if model is None:
            raise ModelClientError("DefaultModelClient 尚未初始化，请先 await initialize()")

        async with self._embed_lock:
            output = await asyncio.to_thread(
                model.encode,
                texts,
                batch_size=max(1, len(texts)),
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )

        dense_vectors = output["dense_vecs"].tolist()
        sparse_vectors = [
            {int(token_id): float(weight) for token_id, weight in weights.items()}
            for weights in output["lexical_weights"]
        ]
        return TextEmbeddingResult(dense=dense_vectors, sparse=sparse_vectors)

    # ------------------------------------------------------------------
    # VLM（实现：Ollama gemma3:4b）
    # ------------------------------------------------------------------

    async def describe_image(self, image_bytes: bytes, prompt: str) -> str:
        """通过 Ollama 调用 gemma3:4b 描述图片，返回模型原始文本输出。"""
        if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
            raise ValueError("image_bytes 必须是非空 bytes")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt 必须是非空字符串")

        http = self._require_http()
        image_b64 = base64.b64encode(bytes(image_bytes)).decode("ascii")
        payload = {
            "model": self.VLM_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                }
            ],
            "stream": False,
            "options": {"temperature": 0},
        }

        try:
            response = await http.post(
                f"{self.OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=self.OLLAMA_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data: Any = response.json()
        except Exception as exc:
            raise ModelClientError(
                f"VLM 请求失败（{self.VLM_MODEL} @ {self.OLLAMA_BASE_URL}）: {exc}"
            ) from exc

        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ModelClientError(
                f"VLM 返回空内容（{self.VLM_MODEL} @ {self.OLLAMA_BASE_URL}）"
            )
        return content.strip()

    # ------------------------------------------------------------------
    # CLIP（实现：localhost:8001 的 chinese-clip 服务）
    # ------------------------------------------------------------------

    async def embed_clip_texts(self, texts: list[str]) -> list[list[float]]:
        """调用 CLIP 文本接口，返回与 texts 顺序一致的向量列表。"""
        if not texts:
            return []

        http = self._require_http()
        try:
            response = await http.post(
                f"{self.CLIP_BASE_URL}/embed/text",
                json={"input": texts},
                timeout=self.CLIP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data: Any = response.json()
        except Exception as exc:
            raise ModelClientError(
                f"CLIP 文本向量请求失败（{self.CLIP_BASE_URL}/embed/text）: {exc}"
            ) from exc

        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise ModelClientError(
                f"CLIP 文本向量返回数量异常（{self.CLIP_BASE_URL}/embed/text）: "
                f"期望 {len(texts)}，实际 {len(embeddings) if isinstance(embeddings, list) else type(embeddings).__name__}"
            )
        return self._validate_embeddings(embeddings, "CLIP 文本向量")

    async def embed_clip_images(self, images: list[bytes]) -> list[list[float]]:
        """逐张调用 CLIP 图片接口，返回与 images 顺序一致的向量列表。"""
        if not images:
            return []

        http = self._require_http()
        vectors: list[list[float]] = []
        for index, image_bytes in enumerate(images):
            if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
                raise ValueError(f"第 {index} 张图片必须是非空 bytes")

            try:
                response = await http.post(
                    f"{self.CLIP_BASE_URL}/embed/image",
                    files={"file": ("image.png", bytes(image_bytes), "image/png")},
                    timeout=self.CLIP_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                data: Any = response.json()
            except Exception as exc:
                raise ModelClientError(
                    f"CLIP 图片向量请求失败（第 {index} 张，{self.CLIP_BASE_URL}/embed/image）: {exc}"
                ) from exc

            embeddings = data.get("embeddings") if isinstance(data, dict) else None
            vector = self._extract_single_image_embedding(embeddings)
            vectors.append(vector)
        return vectors

    def _extract_single_image_embedding(self, embeddings: Any) -> list[float]:
        # 参考服务对单张图片返回 {"embeddings": [[...]]}，兼容直接返回单条向量的情况。
        if isinstance(embeddings, list):
            if len(embeddings) == 1 and isinstance(embeddings[0], list):
                embeddings = embeddings[0]
            elif embeddings and all(isinstance(value, (int, float)) for value in embeddings):
                pass
            else:
                raise ModelClientError(
                    f"CLIP 图片向量返回格式异常（{self.CLIP_BASE_URL}/embed/image）"
                )
        else:
            raise ModelClientError(
                f"CLIP 图片向量返回格式异常（{self.CLIP_BASE_URL}/embed/image）"
            )
        if not embeddings or not all(isinstance(value, (int, float)) for value in embeddings):
            raise ModelClientError(
                f"CLIP 图片向量内容为空或类型错误（{self.CLIP_BASE_URL}/embed/image）"
            )
        return [float(value) for value in embeddings]

    @staticmethod
    def _validate_embeddings(embeddings: Any, label: str) -> list[list[float]]:
        if not isinstance(embeddings, list):
            raise ModelClientError(f"{label} 返回格式异常")
        result: list[list[float]] = []
        for index, vector in enumerate(embeddings):
            if (
                not isinstance(vector, list)
                or not vector
                or not all(isinstance(value, (int, float)) for value in vector)
            ):
                raise ModelClientError(f"{label} 第 {index} 条格式异常")
            result.append([float(value) for value in vector])
        return result

    # ------------------------------------------------------------------
    # 启动健康检查
    # ------------------------------------------------------------------

    async def _check_text_embedding(self) -> None:
        label = f"text embedding（{self.BGE_MODEL_NAME}）"
        try:
            result = await self.embed_texts([self.HEALTHCHECK_TEXT])
            if len(result.dense) != 1 or len(result.dense[0]) != self.TEXT_EMBEDDING_DIM:
                actual = len(result.dense[0]) if result.dense else 0
                raise ModelClientError(
                    f"dense 维度异常: 期望 {self.TEXT_EMBEDDING_DIM}，实际 {actual}"
                )
            if len(result.sparse) != 1 or not result.sparse[0]:
                raise ModelClientError("sparse 向量为空")
        except Exception as exc:
            raise ModelClientInitializationError(f"{label} 健康检查失败: {exc}") from exc

    async def _check_vlm(self) -> None:
        label = f"VLM（{self.VLM_MODEL} @ {self.OLLAMA_BASE_URL}）"
        try:
            description = await self.describe_image(
                self.HEALTHCHECK_IMAGE_PNG,
                self.HEALTHCHECK_PROMPT,
            )
            if not description.strip():
                raise ModelClientError("返回内容为空")
        except Exception as exc:
            raise ModelClientInitializationError(f"{label} 健康检查失败: {exc}") from exc

    async def _check_clip_text(self) -> None:
        label = f"CLIP 文本接口（{self.CLIP_BASE_URL}/embed/text）"
        try:
            vectors = await self.embed_clip_texts([self.HEALTHCHECK_TEXT])
            if len(vectors) != 1 or len(vectors[0]) != self.CLIP_EMBEDDING_DIM:
                actual = len(vectors[0]) if vectors else 0
                raise ModelClientError(
                    f"向量维度异常: 期望 {self.CLIP_EMBEDDING_DIM}，实际 {actual}"
                )
        except Exception as exc:
            raise ModelClientInitializationError(f"{label} 健康检查失败: {exc}") from exc

    async def _check_clip_image(self) -> None:
        label = f"CLIP 图片接口（{self.CLIP_BASE_URL}/embed/image）"
        try:
            vectors = await self.embed_clip_images([self.HEALTHCHECK_IMAGE_PNG])
            if len(vectors) != 1 or len(vectors[0]) != self.CLIP_EMBEDDING_DIM:
                actual = len(vectors[0]) if vectors else 0
                raise ModelClientError(
                    f"向量维度异常: 期望 {self.CLIP_EMBEDDING_DIM}，实际 {actual}"
                )
        except Exception as exc:
            raise ModelClientInitializationError(f"{label} 健康检查失败: {exc}") from exc

    def _require_http(self) -> httpx2.AsyncClient:
        if self._http is None:
            raise ModelClientError("DefaultModelClient 尚未初始化，请先 await initialize()")
        return self._http
