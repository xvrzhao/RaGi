"""
Milvus 向量数据库操作：主 collection（text + table）与 image collection。

本文件包含两类 collection 的 schema 定义、索引创建、插入与检索逻辑：

1. 主 collection（默认名 ``chunks``）
   - 只存 ``text`` 和 ``table`` 类型的 chunk，不存图片；
   - 向量由 BGE-M3 对调用方传入的 embedding 文本生成：
     * ``dense_embedding``：稠密向量（FLOAT_VECTOR，1024 维，COSINE）；
     * ``sparse_embedding``：稀疏词权重（SPARSE_FLOAT_VECTOR，IP）；
   - 主 collection 的插入与查询方法内部负责调用 BGE-M3 编码。

2. image collection（默认名 ``image_chunks``）
   - 存图片的路径/元数据与 caption 文本；
   - 三个向量：
     * ``dense_embedding``：caption 的 BGE-M3 稠密向量；
     * ``sparse_embedding``：caption 的 BGE-M3 稀疏向量；
     * ``image_embedding``：图片自身的 CLIP 类多模态向量；
   - 检索时三路都用**用户文本 query** 的向量：
     * ``dense_embedding`` / ``sparse_embedding``：用 BGE-M3 编码 query，
       与主 collection 一样在类内调用 BGE-M3 完成编码；
     * ``image_embedding``：用与入库图片同一 CLIP 类模型的**文本编码器**编码 query，
       使查询文本和图片向量处于同一向量空间（即文本搜图，而不是以图搜图）。
   - 由于 VLM/CLIP 方案尚未接入，image collection 的**插入**以及**多模态查询向量**
     只接收现成参数：调用方需要自己准备好 caption 文本、标量字段、三个入库向量，
     以及 CLIP 文本编码器生成的查询向量。

设计约定（很重要）：
- 本文件**不导入/解析任何 JSON 数据**，也不知道上游 JSON 的字段结构；
  不读取文件、不拼接字段（例如不 join heading_path、不派生 caption），
  所有标量字段和向量都作为现成参数由调用方传入。
- 主 collection 与 image collection 共享同一个 AsyncMilvusClient 连接和同一个 BGE-M3 模型实例，
  因此放在同一个 ``MilvusOperator`` 类中；方法按“主 collection / image collection”分区。
- 对外方法均为异步：Milvus 网络 I/O 使用 ``await``，BGE-M3 模型加载与编码属于
  CPU/GPU 阻塞操作，通过 ``asyncio.to_thread`` 放入线程执行，避免阻塞事件循环。
- text 中的 ``[表: table_id]``、``[图: image_id]`` 占位符在检索结果中保持原样，
  占位符替换、表格补查与 prompt/message 拼接在 ``prompt_builder.py`` 中完成。
- 8 个检索方法都支持多 query，返回按 query 隔离的分组列表
  ``[{"query": 问题, "results": [...]}, ...]``；query 之间结果不融合，
  混合检索的 RRF 只在单个 query 内部的多路之间进行。
"""

from __future__ import annotations

import asyncio
from typing import Any, Iterable, TypedDict

import torch
from FlagEmbedding import BGEM3FlagModel
from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, RRFRanker


class QuerySearchResult(TypedDict):
    """多 query 检索时，单个 query 对应的检索结果分组。

    结构：
        {"query": 用户查询文本, "results": [hit_dict, ...]}
    每个 query 的结果彼此隔离，query 之间不做融合或去重。
    """

    query: str
    results: list[dict[str, Any]]


def _normalize_queries(queries: str | list[str]) -> list[str]:
    """把单个 query 或 query 列表统一规范成非空的 list[str]。"""
    if isinstance(queries, str):
        query_list = [queries]
    else:
        query_list = list(queries)

    if not query_list:
        raise ValueError("queries 不能为空")

    for index, query in enumerate(query_list):
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"第 {index} 个 query 必须是非空字符串: {query!r}")
    return query_list


def _normalize_multimodal_embeddings(
    embeddings: list[float] | list[list[float]] | None,
    query_count: int,
) -> list[list[float]] | None:
    """规范化多模态查询向量，使其与 queries 一一对应。

    - None：不使用多模态一路（仅 image_hybrid_search 允许）。
    - 单个 list[float]：只允许对应 1 个 query，会包装成 [vector]。
    - list[list[float]]：长度必须等于 query_count。
    """
    if embeddings is None:
        return None

    embedding_list = list(embeddings)
    if not embedding_list:
        raise ValueError("query_multimodal_embeddings 不能为空列表")

    # 单个向量：元素是数字而不是向量（list）
    if all(isinstance(value, (int, float)) for value in embedding_list):
        if query_count != 1:
            raise ValueError(
                f"传入单个多模态向量时只能对应 1 个 query，实际有 {query_count} 个 query；"
                "多 query 时请传入与 queries 等长的 list[list[float]]"
            )
        return [embedding_list]  # type: ignore[list-item]

    vectors = [list(vector) for vector in embedding_list]
    if len(vectors) != query_count:
        raise ValueError(
            f"query_multimodal_embeddings 数量 ({len(vectors)}) 必须与 queries 数量 "
            f"({query_count}) 一致"
        )
    return vectors


class MilvusOperator:
    """主 collection 与 image collection 的统一操作类。

    一个 ``MilvusOperator`` 实例共享：
    - 一个 ``AsyncMilvusClient``（同一 Milvus 异步连接）；
    - 一个 BGE-M3 模型实例（仅主 collection 的插入/查询使用）。

    请记住两个向量字段名约定：
    - ``dense_embedding``：稠密向量字段（FLOAT_VECTOR）；
    - ``sparse_embedding``：稀疏向量字段（SPARSE_FLOAT_VECTOR）；
    - image collection 额外有 ``image_embedding``：图片多模态向量字段。

    多 query 检索约定：所有检索方法返回 ``list[QuerySearchResult]``，每个 query
    对应一个 ``{"query": ..., "results": [...]}`` 分组；query 之间结果隔离。
    """

    # ------------------------------------------------------------------
    # 常量定义
    # ------------------------------------------------------------------

    # 两个 collection 统一使用相同的稠密/稀疏向量字段名，方便记忆和复用
    DENSE_FIELD = "dense_embedding"
    SPARSE_FIELD = "sparse_embedding"
    IMAGE_VECTOR_FIELD = "image_embedding"

    # BGE-M3 稠密向量维度（固定 1024 维，建表时必须与模型输出一致）
    TEXT_DENSE_DIM = 1024

    # 主 collection 检索时默认从 Milvus 取回的标量字段
    # （不包含向量字段，避免把大向量带回应用层）
    MAIN_OUTPUT_FIELDS = [
        "chunk_id",
        "doc_id",
        "source_file",
        "chunk_type",
        "chunk_index",
        "page_start",
        "page_end",
        "book_page_start",
        "book_page_end",
        "heading_path",
        "content",
        "prev_chunk_id",
        "next_chunk_id",
        "related_chunk_ids",
        "contains_code",
        "code_languages",
        "table_id",
        "table_title",
        "part_index",
        "part_total",
        "table_image_uri",
        "token_count",
        "parser_version",
        "is_ocr",
        "ocr_confidence",
    ]

    # 按 table_id 补查表格时默认取回的字段
    TABLE_OUTPUT_FIELDS = [
        "chunk_id",
        "doc_id",
        "source_file",
        "chunk_type",
        "chunk_index",
        "page_start",
        "page_end",
        "book_page_start",
        "book_page_end",
        "heading_path",
        "content",
        "table_id",
        "table_title",
        "part_index",
        "part_total",
        "table_image_uri",
    ]

    # image collection 检索时取回的标量字段
    IMAGE_OUTPUT_FIELDS = [
        "image_id",
        "chunk_id",
        "doc_id",
        "source_file",
        "image_uri",
        "caption",
        "heading_path",
        "page_start",
        "page_end",
        "book_page_start",
        "book_page_end",
        "token_count",
        "parser_version",
        "is_ocr",
        "ocr_confidence",
    ]

    def __init__(
        self,
        main_collection_name: str = "chunks",
        image_collection_name: str = "image_chunks",
        multimodal_dim: int = 512,
        uri: str = "http://localhost:19530",
    ):
        """初始化 Milvus 连接与 BGE-M3 模型。

        参数：
        - main_collection_name: 主 collection 名称（text + table），默认 ``chunks``。
        - image_collection_name: image collection 名称，默认 ``image_chunks``。
        - multimodal_dim: 图片多模态向量的维度。不同 CLIP 模型维度可能不同
          （例如 CLIP ViT-B/32 为 512 维），建表时写入 schema，后续传入的
          ``image_embedding`` 必须与该维度一致。修改维度需要重建 image collection。
        - uri: Milvus 服务地址，默认本机 ``http://localhost:19530``。

        注意：本构造函数会连接 Milvus 并加载 BGE-M3 模型（主 collection 需要）。
        image collection 的所有方法只使用已经算好的向量，不会额外加载其他模型。
        """
        self.main_collection_name = main_collection_name
        self.image_collection_name = image_collection_name
        self.multimodal_dim = multimodal_dim
        self.uri = uri

        # 真正的连接与模型加载推迟到 initialize()，避免在同步构造函数中阻塞事件循环
        self.client: AsyncMilvusClient | None = None
        self.model: BGEM3FlagModel | None = None

        # 同一个 BGE-M3 模型实例不并发推理，避免线程切换或 GPU 资源竞争
        self._encode_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """异步初始化 Milvus 连接并加载 BGE-M3 模型。

        需要在调用任何检索/入库方法前执行一次；重复调用不会重新创建连接或模型。
        """
        if self.client is None:
            self.client = AsyncMilvusClient(uri=self.uri)

        if self.model is None:
            # 模型加载是阻塞操作，放到线程中执行，避免阻塞事件循环
            self.model = await asyncio.to_thread(self.init_model)

    async def close(self) -> None:
        """关闭底层 Milvus 异步客户端，释放连接资源。"""
        if self.client is not None:
            await self.client.close()
            self.client = None

    def _ensure_client(self) -> AsyncMilvusClient:
        if self.client is None:
            raise RuntimeError("MilvusOperator 尚未初始化，请先 await operator.initialize()")
        return self.client

    def _ensure_model(self) -> BGEM3FlagModel:
        if self.model is None:
            raise RuntimeError("MilvusOperator 尚未初始化，请先 await operator.initialize()")
        return self.model

    # ------------------------------------------------------------------
    # 文本编码（主 collection 使用）
    # ------------------------------------------------------------------

    def init_model(self) -> BGEM3FlagModel:
        """初始化 BGE-M3 模型：一次编码同时得到稠密向量和稀疏词权重。"""

        print(">>> 初始化模型: 开始")
        # Apple Silicon 优先使用 MPS 加速，否则回退 CPU
        device = "mps" if torch.backends.mps.is_available() else "cpu"

        # FlagEmbedding 的 BGEM3FlagModel 可以同时输出：
        # - dense_vecs：稠密向量（1024 维）
        # - lexical_weights：稀疏词权重（{token_id: weight}）
        # 稀疏向量在 Milvus 中存为 SPARSE_FLOAT_VECTOR，查询时用内积 IP 计算相似度。
        # use_fp16=False：优先保证在 MPS/CPU 上的稳定性，避免兼容问题。
        model = BGEM3FlagModel(
            "BAAI/bge-m3",
            normalize_embeddings=True,  # 稠密向量做 L2 归一化，配合 COSINE 使用
            devices=device,
            use_fp16=False,
        )
        print(">>> 初始化模型: 结束")
        return model

    async def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        """把文本列表编码成 BGE-M3 的（稠密向量列表，稀疏向量列表）。

        参数：
        - texts: 待编码的文本列表（主 collection 中调用方传入 embedding_text）。
        - batch_size: 模型内部批次大小。

        返回：
        - dense_vectors: 每个元素是 1024 维 float 列表；
        - sparse_vectors: 每个元素是 {token_id: weight} 字典，可直接写入 Milvus
          的 SPARSE_FLOAT_VECTOR 字段。

        说明：
        - FlagEmbedding 返回的稀疏 token_id 是字符串、权重是 numpy.float32，
          这里统一转换成 Milvus 需要的 Python ``int`` 和 ``float``。
        """
        model = self._ensure_model()
        async with self._encode_lock:
            output = await asyncio.to_thread(
                model.encode,
                texts,
                batch_size=batch_size,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,  # 不需要 ColBERT 多向量，节省算力
            )

        dense_vectors = output["dense_vecs"].tolist()

        sparse_vectors = [
            {int(token_id): float(weight) for token_id, weight in weights.items()}
            for weights in output["lexical_weights"]
        ]

        return dense_vectors, sparse_vectors

    async def _encode_queries(
        self,
        queries: list[str],
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        """批量编码多个用户 query，返回与 queries 顺序一致的 dense/sparse 向量。

        一次性批量编码比逐个 query 调用模型更高效；主 collection 的所有检索方法
        以及 image collection 的 dense/sparse/hybrid 检索都会使用该函数。
        """
        return await self.encode(queries, batch_size=max(1, len(queries)))

    async def _encode_query(self, query: str) -> tuple[list[float], dict[int, float]]:
        """单个 query 的编码便捷包装（内部保留使用）。"""
        dense_vectors, sparse_vectors = await self._encode_queries([query])
        return dense_vectors[0], sparse_vectors[0]

    # ------------------------------------------------------------------
    # Schema 与索引定义（主 collection：chunks）
    # ------------------------------------------------------------------

    def _build_main_schema(self):
        """构造主 collection 的 CollectionSchema。

        Milvus 常用类型说明（便于学习）：
        - VARCHAR(max_length=...)：变长字符串，max_length 是允许的最大字符数/字节数
          （按 Milvus 版本实现，这里给足上限，避免长内容被截断）；
        - INT32 / BOOL / FLOAT：标量类型；
        - ARRAY：标量数组，需要指定 element_type 和 max_capacity；
        - FLOAT_VECTOR：稠密向量，必须指定 dim；
        - SPARSE_FLOAT_VECTOR：稀疏向量，长度不固定，不需要指定 dim；
        - nullable=True：该字段允许为 null（例如 text 行没有 table_id）。
        """
        # auto_id=False：主键由调用方提供（确定性 chunk_id），而不是 Milvus 自动生成。
        # enable_dynamic_field=False：schema 之外的字段不会被接受，避免字段结构混乱。
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)

        # ---- 主键与基础字段 ----
        # 使用确定性 chunk_id 作为主键：同一 chunk 重复导入可以做幂等 upsert，
        # 也方便在结果中关联原文、表格和图片。
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("source_file", DataType.VARCHAR, max_length=255)
        # chunk_type 只允许 text / table（image 不入主 collection）
        schema.add_field("chunk_type", DataType.VARCHAR, max_length=16)
        schema.add_field("chunk_index", DataType.INT32)
        schema.add_field("page_start", DataType.INT32)
        schema.add_field("page_end", DataType.INT32)
        # 印刷页码在部分文档中可能不存在，因此允许 nullable
        schema.add_field("book_page_start", DataType.INT32, nullable=True)
        schema.add_field("book_page_end", DataType.INT32, nullable=True)
        # 标题路径由调用方拼接成字符串后传入（例如 "总览 > SSL 2 对比 SSL 2+"）
        schema.add_field("heading_path", DataType.VARCHAR, max_length=512)
        # content 保留原始占位符 [表: ...] / [图: ...]，供后续 prompt 拼接阶段处理
        schema.add_field("content", DataType.VARCHAR, max_length=65535)
        # 上下文相邻块 ID；首/末块为 null
        schema.add_field("prev_chunk_id", DataType.VARCHAR, max_length=64, nullable=True)
        schema.add_field("next_chunk_id", DataType.VARCHAR, max_length=64, nullable=True)
        # 关联 chunk ID 列表；ARRAY 中每个元素都是 VARCHAR(64)
        schema.add_field(
            "related_chunk_ids",
            DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=64,
            max_length=64,
        )
        # 代码块相关字段（本手册没有代码块，但 schema 保留通用性）
        schema.add_field("contains_code", DataType.BOOL)
        schema.add_field(
            "code_languages",
            DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=16,
            max_length=32,
        )

        # ---- table 专属字段（text 行为 null）----
        schema.add_field("table_id", DataType.VARCHAR, max_length=64, nullable=True)
        schema.add_field("table_title", DataType.VARCHAR, max_length=512, nullable=True)
        schema.add_field("part_index", DataType.INT32, nullable=True)
        schema.add_field("part_total", DataType.INT32, nullable=True)
        schema.add_field("table_image_uri", DataType.VARCHAR, max_length=512, nullable=True)

        # ---- 可选元数据字段（调用方可传入，也可传 None）----
        schema.add_field("token_count", DataType.INT32, nullable=True)
        schema.add_field("content_hash", DataType.VARCHAR, max_length=64, nullable=True)
        schema.add_field("parser_version", DataType.VARCHAR, max_length=16, nullable=True)
        schema.add_field("is_ocr", DataType.BOOL, nullable=True)
        schema.add_field("ocr_confidence", DataType.FLOAT, nullable=True)

        # ---- 向量字段 ----
        schema.add_field(self.DENSE_FIELD, DataType.FLOAT_VECTOR, dim=self.TEXT_DENSE_DIM)
        schema.add_field(self.SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)

        return schema

    def _build_main_index_params(self):
        """构造主 collection 的索引参数。

        索引概念说明：
        - HNSW 是近似最近邻索引；M 是每个节点的最大连接数，
          efConstruction 是建索引时的候选集合大小（越大越准越慢）；
        - COSINE 是余弦相似度，因为 BGE-M3 的稠密向量已做 L2 归一化，
          用余弦相似度衡量方向相近程度；
        - 稀疏向量用倒排索引 SPARSE_INVERTED_INDEX，metric 用 IP（内积）；
        - drop_ratio_build=0.2 表示建索引时丢弃权重最小的 20% 维度以减小索引体积。
        """
        index_params = AsyncMilvusClient.prepare_index_params()

        # 稠密向量索引
        index_params.add_index(
            field_name=self.DENSE_FIELD,
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )

        # 稀疏向量索引
        index_params.add_index(
            field_name=self.SPARSE_FIELD,
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )

        return index_params

    async def create_main_collection(self) -> None:
        """创建主 collection（text + table）。

        约定：调用前该 collection 不存在（例如首次初始化时调用一次）。
        """
        client = self._ensure_client()
        schema = self._build_main_schema()
        index_params = self._build_main_index_params()

        print(f">>> 创建主 collection: {self.main_collection_name}")
        await client.create_collection(
            self.main_collection_name,
            schema=schema,
            index_params=index_params,
        )
        # 检索前需要 load collection；create 之后先 load 便于后续操作
        await client.load_collection(self.main_collection_name)
        print(f">>> 主 collection 创建完成: {self.main_collection_name}")

    # ------------------------------------------------------------------
    # 主 collection 插入与检索（内部调用 BGE-M3 编码）
    # ------------------------------------------------------------------

    async def insert_main_rows(
        self,
        rows: list[dict[str, Any]],
        texts: list[str],
        encode_batch_size: int = 32,
        insert_batch_size: int = 500,
    ) -> int:
        """向主 collection 批量插入 text/table 行。

        参数：
        - rows: 已经按主 collection schema 准备好的标量字段 dict 列表。
          本方法**不会**对 rows 做字段拼接/派生/默认值填充；调用方负责把字段
          准备成 schema 要求的名称和类型（不包含向量字段）。
        - texts: 与 rows 一一对应的 embedding 文本（即上游的 embedding_text），
          只用于本方法内部调用 BGE-M3 生成 ``dense_embedding`` 和 ``sparse_embedding``；
          本方法不把 texts 写入 collection。
        - encode_batch_size: BGE-M3 编码批次大小。
        - insert_batch_size: 每次写入 Milvus 的行数。

        返回：成功插入的总行数。
        """
        client = self._ensure_client()
        if len(rows) != len(texts):
            raise ValueError(f"rows 和 texts 长度不一致: {len(rows)} != {len(texts)}")
        if not rows:
            return 0

        total = 0
        for start in range(0, len(rows), insert_batch_size):
            batch_rows = rows[start : start + insert_batch_size]
            batch_texts = texts[start : start + insert_batch_size]

            # 1) 对 embedding 文本生成稠密/稀疏向量
            dense_vectors, sparse_vectors = await self.encode(
                batch_texts,
                batch_size=encode_batch_size,
            )

            # 2) 把算好的向量合入对应的 row（复制 dict，不修改调用方传入的 row）
            payload = [
                {
                    **row,
                    self.DENSE_FIELD: dense,
                    self.SPARSE_FIELD: sparse,
                }
                for row, dense, sparse in zip(batch_rows, dense_vectors, sparse_vectors)
            ]

            # 3) 写入 Milvus
            result = await client.insert(self.main_collection_name, payload)
            total += result["insert_count"]

        # flush 让新写入的数据对后续检索可见
        await client.flush(self.main_collection_name)
        return total

    def _format_hits(self, hits: Iterable[Any], id_field: str) -> list[dict[str, Any]]:
        """把 Milvus 的原始 hit 统一整理成普通 dict。

        Milvus search 返回的每个 hit 一般包含：
        - id：主键值（主 collection 是 chunk_id，image collection 是 image_id）；
        - distance：相似度分数（本项目里统一名叫 score）；
        - entity：output_fields 中的标量字段。
        """
        results: list[dict[str, Any]] = []
        for hit in hits:
            entity = hit.get("entity") or {}
            item: dict[str, Any] = {
                "id": hit.get("id"),
                "score": hit.get("distance"),
            }
            # 展开 entity 中的标量字段（content / heading_path / image_uri 等）
            item.update(entity)
            # 某些情况下 output_fields 没包含主键字段，用 hit["id"] 补齐主键字段
            if id_field and id_field not in item:
                item[id_field] = hit.get("id")
            results.append(item)
        return results

    async def _search_main_dense_vector(
        self,
        dense_vector: list[float],
        top_k: int,
        filter: str = "",
    ) -> list[dict[str, Any]]:
        """用单个稠密向量检索主 collection（调用前需保证 collection 已 load）。"""
        hits = (await self._ensure_client().search(
            collection_name=self.main_collection_name,
            data=[dense_vector],
            anns_field=self.DENSE_FIELD,
            limit=top_k,
            filter=filter,
            output_fields=self.MAIN_OUTPUT_FIELDS,
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},  # 查询阶段 HNSW 的候选列表大小
            },
        ))[0]
        return self._format_hits(hits, "chunk_id")

    async def _search_main_sparse_vector(
        self,
        sparse_vector: dict[int, float],
        top_k: int,
        filter: str = "",
    ) -> list[dict[str, Any]]:
        """用单个稀疏向量检索主 collection（调用前需保证 collection 已 load）。"""
        hits = (await self._ensure_client().search(
            collection_name=self.main_collection_name,
            data=[sparse_vector],
            anns_field=self.SPARSE_FIELD,
            limit=top_k,
            filter=filter,
            output_fields=self.MAIN_OUTPUT_FIELDS,
            search_params={
                "metric_type": "IP",
                "params": {"drop_ratio_search": 0.2},  # 查询时忽略权重最小的 20% 维度
            },
        ))[0]
        return self._format_hits(hits, "chunk_id")

    async def main_dense_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 稠密向量检索（支持多 query，query 之间结果隔离）。

        参数：
        - queries: 单个 query 字符串或 query 列表；内部用 BGE-M3 批量编码；
        - top_k: 每个 query 各自返回的结果数量；
        - filter: Milvus 标量过滤表达式，原样透传，例如
          ``chunk_type == "text"`` 或 ``chunk_type in ["text", "table"]``。

        返回：每个 query 一个 ``{"query": ..., "results": [...]}`` 分组，
        不同 query 的结果各自独立、不合并。``content`` 仍保留原始占位符。
        """
        query_list = _normalize_queries(queries)
        dense_vectors, _ = await self._encode_queries(query_list)
        await self._ensure_client().load_collection(self.main_collection_name)

        groups: list[QuerySearchResult] = []
        for query, dense_vector in zip(query_list, dense_vectors):
            results = await self._search_main_dense_vector(
                dense_vector,
                top_k=top_k,
                filter=filter,
            )
            groups.append({"query": query, "results": results})
        return groups

    async def main_sparse_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 稀疏向量检索（支持多 query，query 之间结果隔离）。

        类似关键词/术语精确匹配；每个 query 用自己编码的稀疏向量检索，
        返回与输入 queries 顺序一致的分组结果。
        """
        query_list = _normalize_queries(queries)
        _, sparse_vectors = await self._encode_queries(query_list)
        await self._ensure_client().load_collection(self.main_collection_name)

        groups: list[QuerySearchResult] = []
        for query, sparse_vector in zip(query_list, sparse_vectors):
            results = await self._search_main_sparse_vector(
                sparse_vector,
                top_k=top_k,
                filter=filter,
            )
            groups.append({"query": query, "results": results})
        return groups

    async def main_hybrid_search_manually(
        self,
        queries: str | list[str],
        top_k: int = 3,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 混合检索（手动实现 RRF，支持多 query）。

        RRF（Reciprocal Rank Fusion，倒数排名融合）公式：

            RRF(d) = Σ_i 1 / (rrf_k + rank_i(d))

        其中 rank_i(d) 是文档 d 在第 i 路检索结果中的排名（从 1 开始）。
        为什么用排名而不是直接相加分数：稠密检索的 COSINE 分数和稀疏检索的 IP
        分数不在同一个量纲上，不能直接相加；RRF 只使用排名，天然规避这个问题。

        多 query 时**每个 query 独立做 dense+sparse 的 RRF 融合**，query 与 query
        之间不融合；每个 query 的候选数由 candidate_k 控制。
        """
        query_list = _normalize_queries(queries)
        if candidate_k is None:
            candidate_k = top_k * 4

        dense_vectors, sparse_vectors = await self._encode_queries(query_list)
        await self._ensure_client().load_collection(self.main_collection_name)

        groups: list[QuerySearchResult] = []
        for query, dense_vector, sparse_vector in zip(
            query_list, dense_vectors, sparse_vectors
        ):
            dense_hits = await self._search_main_dense_vector(
                dense_vector,
                top_k=candidate_k,
                filter=filter,
            )
            sparse_hits = await self._search_main_sparse_vector(
                sparse_vector,
                top_k=candidate_k,
                filter=filter,
            )

            # 用 chunk_id 作为当前 query 内部融合的 key
            fused: dict[str, dict[str, Any]] = {}

            def merge(route_name: str, hits: list[dict[str, Any]]) -> None:
                for rank, hit in enumerate(hits, start=1):
                    chunk_id = hit["chunk_id"]
                    item = fused.get(chunk_id)
                    if item is None:
                        # 复制基础字段（去掉单路原始 score，稍后用 rrf_score 作为 score）
                        base = {k: v for k, v in hit.items() if k != "score"}
                        item = {
                            **base,
                            "score": 0.0,
                            "rrf_score": 0.0,
                            "dense_rank": None,
                            "dense_score": None,
                            "sparse_rank": None,
                            "sparse_score": None,
                        }
                        fused[chunk_id] = item
                    item[f"{route_name}_rank"] = rank
                    item[f"{route_name}_score"] = hit["score"]
                    item["rrf_score"] += 1.0 / (rrf_k + rank)

            merge("dense", dense_hits)
            merge("sparse", sparse_hits)

            results = sorted(
                fused.values(),
                key=lambda item: item["rrf_score"],
                reverse=True,
            )
            for item in results:
                # 统一把融合分放在 score 字段，方便调用方统一按 score 过滤
                item["score"] = item["rrf_score"]

            groups.append({"query": query, "results": results[:top_k]})

        return groups

    async def main_hybrid_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 混合检索（默认方式：Milvus 内置 hybrid_search + RRFRanker）。

        支持多 query：每个 query 分别构造自己的 dense + sparse 两个
        AnnSearchRequest，并单独调用 Milvus 内置融合；不同 query 的结果彼此隔离。
        两路检索和 RRF 融合都在 Milvus 服务端完成，客户端只拿每个 query 的最终 top_k。
        """
        query_list = _normalize_queries(queries)
        if candidate_k is None:
            candidate_k = top_k * 4

        client = self._ensure_client()
        dense_vectors, sparse_vectors = await self._encode_queries(query_list)
        await client.load_collection(self.main_collection_name)

        groups: list[QuerySearchResult] = []
        for query, dense_vector, sparse_vector in zip(
            query_list, dense_vectors, sparse_vectors
        ):
            # 当前 query 的两路检索封装为 AnnSearchRequest；filter 可限制 chunk_type
            requests = [
                AnnSearchRequest(
                    data=[dense_vector],
                    anns_field=self.DENSE_FIELD,
                    param={"metric_type": "COSINE", "params": {"ef": 64}},
                    limit=candidate_k,
                    filter=filter or None,
                ),
                AnnSearchRequest(
                    data=[sparse_vector],
                    anns_field=self.SPARSE_FIELD,
                    param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
                    limit=candidate_k,
                    filter=filter or None,
                ),
            ]

            hits = (
                await client.hybrid_search(
                    collection_name=self.main_collection_name,
                    reqs=requests,
                    ranker=RRFRanker(k=rrf_k),
                    limit=top_k,
                    output_fields=self.MAIN_OUTPUT_FIELDS,
                )
            )[0]

            groups.append(
                {
                    "query": query,
                    "results": self._format_hits(hits, "chunk_id"),
                }
            )

        return groups

    async def get_tables_by_ids(
        self,
        table_ids: list[str],
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """按 table_id 批量查询主 collection 中的 table 行。

        用途：主检索命中 text chunk 后，如果它包含 ``[表: table_id]`` 占位符，
        而对应 table chunk 不在本次检索结果中，检索阶段可以调用本方法补齐表格，
        再交给 prompt 工具做占位符替换。

        参数：
        - table_ids: 调用方传入的现成 table_id 列表（本方法不解析占位符）；
        - output_fields: 需要返回的字段，默认使用 ``TABLE_OUTPUT_FIELDS``。

        返回：匹配到的 table 行列表（可能为空）。
        """
        if not table_ids:
            return []

        # 去重并保持顺序
        unique_ids = list(dict.fromkeys(str(tid) for tid in table_ids if tid))

        # 构造 Milvus filter 表达式：table_id in ["id1", "id2", ...]
        # 对字符串里的反斜杠和双引号做转义，避免表达式语法错误。
        def escape(value: str) -> str:
            return value.replace("\\", "\\\\").replace('"', '\\"')

        quoted_ids = ", ".join(f'"{escape(tid)}"' for tid in unique_ids)
        filter_expr = f'table_id in [{quoted_ids}] and chunk_type == "table"'

        client = self._ensure_client()
        await client.load_collection(self.main_collection_name)
        rows = await client.query(
            collection_name=self.main_collection_name,
            filter=filter_expr,
            output_fields=output_fields or self.TABLE_OUTPUT_FIELDS,
        )
        return list(rows)

    # ------------------------------------------------------------------
    # Schema 与索引定义（image collection：image_chunks）
    # ------------------------------------------------------------------

    def _build_image_schema(self):
        """构造 image collection 的 CollectionSchema。

        约定：
        - 主键是 ``image_id``（与 text 中 ``[图: image_id]`` 占位符完全对应）；
        - ``caption`` 由调用方传入**已经拼接好的完整文本**（后续可包含 VLM 生成的描述）；
        - ``dense_embedding`` / ``sparse_embedding`` 是 caption 的文本向量；
        - ``image_embedding`` 是图片自身的多模态向量（CLIP 类模型），维度由
          ``self.multimodal_dim`` 决定。
        """
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)

        # ---- 主键与图片基础字段 ----
        schema.add_field("image_id", DataType.VARCHAR, is_primary=True, max_length=64)
        # chunk_id 方便回查上游原始 image chunk；它不是主键
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=64)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("source_file", DataType.VARCHAR, max_length=255)
        schema.add_field("image_uri", DataType.VARCHAR, max_length=512)
        # caption 是完整向量化文本（调用方拼接好，本文件不做拼接）
        schema.add_field("caption", DataType.VARCHAR, max_length=65535)
        schema.add_field("heading_path", DataType.VARCHAR, max_length=512)
        schema.add_field("page_start", DataType.INT32)
        schema.add_field("page_end", DataType.INT32)
        schema.add_field("book_page_start", DataType.INT32, nullable=True)
        schema.add_field("book_page_end", DataType.INT32, nullable=True)

        # ---- 可选元数据字段 ----
        schema.add_field("token_count", DataType.INT32, nullable=True)
        schema.add_field("content_hash", DataType.VARCHAR, max_length=64, nullable=True)
        schema.add_field("parser_version", DataType.VARCHAR, max_length=16, nullable=True)
        schema.add_field("is_ocr", DataType.BOOL, nullable=True)
        schema.add_field("ocr_confidence", DataType.FLOAT, nullable=True)

        # ---- 三个向量字段 ----
        schema.add_field(self.DENSE_FIELD, DataType.FLOAT_VECTOR, dim=self.TEXT_DENSE_DIM)
        schema.add_field(self.SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(
            self.IMAGE_VECTOR_FIELD,
            DataType.FLOAT_VECTOR,
            dim=self.multimodal_dim,
        )

        return schema

    def _build_image_index_params(self):
        """构造 image collection 的索引参数：caption 稠密 + caption 稀疏 + 图片多模态。"""
        index_params = AsyncMilvusClient.prepare_index_params()

        # caption 稠密向量索引（COSINE）
        index_params.add_index(
            field_name=self.DENSE_FIELD,
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )

        # caption 稀疏向量索引（IP）
        index_params.add_index(
            field_name=self.SPARSE_FIELD,
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )

        # 图片多模态向量索引（CLIP 向量通常也会归一化，因此用 COSINE）
        index_params.add_index(
            field_name=self.IMAGE_VECTOR_FIELD,
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )

        return index_params

    async def create_image_collection(self) -> None:
        """创建 image collection（image_chunks）。

        约定：调用前该 collection 不存在（例如首次初始化时调用一次）。
        """
        client = self._ensure_client()
        schema = self._build_image_schema()
        index_params = self._build_image_index_params()

        print(f">>> 创建 image collection: {self.image_collection_name}")
        await client.create_collection(
            self.image_collection_name,
            schema=schema,
            index_params=index_params,
        )
        await client.load_collection(self.image_collection_name)
        print(f">>> image collection 创建完成: {self.image_collection_name}")

    # ------------------------------------------------------------------
    # image collection 插入与检索（全部只接收现成参数）
    # ------------------------------------------------------------------

    async def insert_image_rows(
        self,
        rows: list[dict[str, Any]],
        insert_batch_size: int = 500,
    ) -> int:
        """向 image collection 批量插入已准备好的图片行。

        参数：
        - rows: 每项已经是完整的一行数据，包含：
          * 全部标量字段（image_id、image_uri、caption 等，caption 由调用方拼接好）；
          * 已算好的 ``dense_embedding``（caption 的 BGE-M3 稠密向量，1024 维）；
          * 已算好的 ``sparse_embedding``（caption 的 BGE-M3 稀疏向量，dict）；
          * 已算好的 ``image_embedding``（图片多模态向量，维度等于 self.multimodal_dim）。
        - insert_batch_size: 每批写入行数。

        本方法不做模型推理、不拼接 caption、不读取图片、不做字段转换，
        只做基础参数校验后分批 insert + flush。
        返回：成功插入的总行数。
        """
        if not rows:
            return 0

        client = self._ensure_client()
        required_vector_fields = (
            self.DENSE_FIELD,
            self.SPARSE_FIELD,
            self.IMAGE_VECTOR_FIELD,
        )

        # 提前校验向量字段，避免把不完整数据写入 Milvus 才报错
        for index, row in enumerate(rows):
            missing = [field for field in required_vector_fields if field not in row]
            if missing:
                raise ValueError(f"第 {index} 行缺少向量字段: {missing}")

            dense = row[self.DENSE_FIELD]
            if len(dense) != self.TEXT_DENSE_DIM:
                raise ValueError(
                    f"第 {index} 行 {self.DENSE_FIELD} 维度为 {len(dense)}，"
                    f"期望 {self.TEXT_DENSE_DIM}"
                )

            sparse = row[self.SPARSE_FIELD]
            if not isinstance(sparse, dict):
                raise TypeError(
                    f"第 {index} 行 {self.SPARSE_FIELD} 应为 dict[int, float]，"
                    f"实际为 {type(sparse).__name__}"
                )

            image_vector = row[self.IMAGE_VECTOR_FIELD]
            if len(image_vector) != self.multimodal_dim:
                raise ValueError(
                    f"第 {index} 行 {self.IMAGE_VECTOR_FIELD} 维度为 {len(image_vector)}，"
                    f"期望 {self.multimodal_dim}"
                )

        total = 0
        for start in range(0, len(rows), insert_batch_size):
            batch = rows[start : start + insert_batch_size]
            result = await client.insert(self.image_collection_name, batch)
            total += result["insert_count"]

        await client.flush(self.image_collection_name)
        return total

    def _apply_score_threshold(
        self,
        hits: list[dict[str, Any]],
        score_threshold: float | None,
    ) -> list[dict[str, Any]]:
        """按 score 过滤检索结果（低于阈值的丢弃）。

        Milvus 的 search 接口本身返回按相似度排序的 top_k，这里在客户端按
        调用方给定的阈值再筛一次；低于阈值的结果不返回给上层，从而决定是否
        有必要把某张图片带进 prompt。
        """
        if score_threshold is None:
            return hits
        return [
            hit
            for hit in hits
            if hit.get("score") is not None and hit["score"] >= score_threshold
        ]

    async def _search_image_vector(
        self,
        query_vector: list[float] | dict[int, float],
        *,
        anns_field: str,
        search_params: dict[str, Any],
        top_k: int,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """用单个查询向量检索 image collection（调用前需保证 collection 已 load）。

        dense / sparse / 多模态三路只是 anns_field、search_params 和查询向量不同，
        这里统一封装 search + hit 格式化和 score_threshold 过滤。
        """
        hits = (
            await self._ensure_client().search(
                collection_name=self.image_collection_name,
                data=[query_vector],
                anns_field=anns_field,
                limit=top_k,
                filter=filter,
                output_fields=self.IMAGE_OUTPUT_FIELDS,
                search_params=search_params,
            )
        )[0]
        return self._apply_score_threshold(
            self._format_hits(hits, "image_id"),
            score_threshold,
        )

    async def image_dense_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection：用用户文本 query 检索 caption 的稠密向量（支持多 query）。

        每个 query 内部用 BGE-M3 编码成 1024 维稠密向量，再与 caption 的
        ``dense_embedding`` 做 COSINE 相似度检索；不同 query 的结果彼此隔离。

        参数：
        - queries: 单个 query 或 query 列表；
        - top_k: 每个 query 各自返回的数量；
        - filter: Milvus 过滤表达式（可选）；
        - score_threshold: 对每个 query 的余弦分数独立过滤，低于阈值的结果不返回。

        返回：每个 query 一个 ``{"query": ..., "results": [...]}`` 分组。
        """
        query_list = _normalize_queries(queries)
        dense_vectors, _ = await self._encode_queries(query_list)
        await self._ensure_client().load_collection(self.image_collection_name)

        groups: list[QuerySearchResult] = []
        for query, dense_vector in zip(query_list, dense_vectors):
            results = await self._search_image_vector(
                dense_vector,
                anns_field=self.DENSE_FIELD,
                search_params={
                    "metric_type": "COSINE",
                    "params": {"ef": 64},
                },
                top_k=top_k,
                filter=filter,
                score_threshold=score_threshold,
            )
            groups.append({"query": query, "results": results})
        return groups

    async def image_sparse_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection：用用户文本 query 检索 caption 的稀疏向量（支持多 query）。

        每个 query 内部用 BGE-M3 编码成稀疏词权重（dict[token_id, weight]），
        再与 caption 的 ``sparse_embedding`` 做 IP 相似度检索；query 之间结果隔离。
        """
        query_list = _normalize_queries(queries)
        _, sparse_vectors = await self._encode_queries(query_list)
        await self._ensure_client().load_collection(self.image_collection_name)

        groups: list[QuerySearchResult] = []
        for query, sparse_vector in zip(query_list, sparse_vectors):
            results = await self._search_image_vector(
                sparse_vector,
                anns_field=self.SPARSE_FIELD,
                search_params={
                    "metric_type": "IP",
                    "params": {"drop_ratio_search": 0.2},
                },
                top_k=top_k,
                filter=filter,
                score_threshold=score_threshold,
            )
            groups.append({"query": query, "results": results})
        return groups

    async def image_multimodal_search(
        self,
        queries: str | list[str],
        query_multimodal_embeddings: list[float] | list[list[float]],
        top_k: int = 3,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection：用查询文本的多模态向量检索图片（支持多 query）。

        注意：检索的是 ``image_embedding`` 字段（入库时由 CLIP 类模型的图像编码器
        对图片编码得到），查询向量必须是**同一模型的文本编码器**对用户文本 query
        编码得到的向量，二者才处于同一个多模态向量空间。

        ``query_multimodal_embeddings`` 需与 ``queries`` 一一对应：
        - 单个 query 时可以传单个 ``list[float]``；
        - 多个 query 时传等长的 ``list[list[float]]``。
        每个 query 的检索和 score_threshold 过滤互相独立。
        """
        query_list = _normalize_queries(queries)
        multimodal_vectors = _normalize_multimodal_embeddings(
            query_multimodal_embeddings,
            len(query_list),
        )
        if multimodal_vectors is None:
            raise ValueError("image_multimodal_search 需要提供 query_multimodal_embeddings")

        await self._ensure_client().load_collection(self.image_collection_name)

        groups: list[QuerySearchResult] = []
        for query, multimodal_vector in zip(query_list, multimodal_vectors):
            results = await self._search_image_vector(
                multimodal_vector,
                anns_field=self.IMAGE_VECTOR_FIELD,
                search_params={
                    "metric_type": "COSINE",
                    "params": {"ef": 64},
                },
                top_k=top_k,
                filter=filter,
                score_threshold=score_threshold,
            )
            groups.append({"query": query, "results": results})
        return groups

    async def image_hybrid_search(
        self,
        queries: str | list[str],
        query_multimodal_embeddings: list[float] | list[list[float]] | None = None,
        top_k: int = 3,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection 多路文本检索 + Milvus 内置 RRF 融合（支持多 query）。

        对**每个 query 独立地**做多路检索与融合：
        1. dense  ：BGE-M3 稠密向量 → ``dense_embedding``（caption 向量，COSINE）；
        2. sparse ：BGE-M3 稀疏向量 → ``sparse_embedding``（caption 向量，IP）；
        3. 多模态 ：CLIP 类模型文本编码器向量 → ``image_embedding``（图片向量，COSINE），
           由调用方通过 ``query_multimodal_embeddings`` 传入；不传则只做前两路。

        多 query 时每个 query 单独构造自己的 AnnSearchRequest 并调用一次
        Milvus 内置 ``hybrid_search`` + ``RRFRanker``；不同 query 的结果不融合。
        返回与输入 queries 顺序一致的分组列表，每组结果按融合分 ``score`` 降序排列，
        ``rrf_score`` 与 ``score`` 相同；``score_threshold`` 按每个 query 独立过滤。
        """
        query_list = _normalize_queries(queries)
        if candidate_k is None:
            candidate_k = top_k * 4

        client = self._ensure_client()
        # 批量编码所有 query 的 dense/sparse 向量；多模态向量由调用方准备
        dense_vectors, sparse_vectors = await self._encode_queries(query_list)
        multimodal_vectors = _normalize_multimodal_embeddings(
            query_multimodal_embeddings,
            len(query_list),
        )

        await client.load_collection(self.image_collection_name)

        groups: list[QuerySearchResult] = []
        for index, (query, dense_vector, sparse_vector) in enumerate(
            zip(query_list, dense_vectors, sparse_vectors)
        ):
            # 当前 query 的多路检索封装为 AnnSearchRequest
            requests = [
                AnnSearchRequest(
                    data=[dense_vector],
                    anns_field=self.DENSE_FIELD,
                    param={"metric_type": "COSINE", "params": {"ef": 64}},
                    limit=candidate_k,
                    filter=filter or None,
                ),
                AnnSearchRequest(
                    data=[sparse_vector],
                    anns_field=self.SPARSE_FIELD,
                    param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
                    limit=candidate_k,
                    filter=filter or None,
                ),
            ]
            if multimodal_vectors is not None:
                requests.append(
                    AnnSearchRequest(
                        data=[multimodal_vectors[index]],
                        anns_field=self.IMAGE_VECTOR_FIELD,
                        param={"metric_type": "COSINE", "params": {"ef": 64}},
                        limit=candidate_k,
                        filter=filter or None,
                    )
                )

            # Milvus 原生 hybrid_search：服务端执行当前 query 的多路检索并 RRF 融合
            hits = (
                await client.hybrid_search(
                    collection_name=self.image_collection_name,
                    reqs=requests,
                    ranker=RRFRanker(k=rrf_k),
                    limit=top_k,
                    output_fields=self.IMAGE_OUTPUT_FIELDS,
                )
            )[0]

            results = self._format_hits(hits, "image_id")
            for item in results:
                # 融合分同时放到 rrf_score，方便与手动 RRF 的字段保持一致
                item["rrf_score"] = item["score"]

            groups.append(
                {
                    "query": query,
                    "results": self._apply_score_threshold(results, score_threshold),
                }
            )

        return groups


async def _demo() -> None:
    # ------------------------------------------------------------------
    # 演示：使用内存中的示例参数，不读取任何 JSON 文件
    # ------------------------------------------------------------------
    # 真实使用时：
    # - rows / texts / caption / 图片向量由入库脚本准备（例如读取 rag_output JSON、
    #   调用 VLM 生成描述、调用 BGE-M3 和 CLIP 生成向量）；
    # - 本文件只负责 schema、插入和检索。
    operator = MilvusOperator()
    await operator.initialize()
    try:
        await _run_demo(operator)
    finally:
        await operator.close()


async def _run_demo(operator: MilvusOperator) -> None:
    # ========== 主 collection 演示（text + table） ==========
    await operator.create_main_collection()

    # 示例标量行：字段需与主 collection schema 对应（这里仅为演示）；
    # texts 是与 rows 一一对应的 embedding_text，由 insert_main_rows 内部编码。
    sample_main_rows = [
        {
            "chunk_id": "text-demo-0001",
            "doc_id": "demo-doc",
            "source_file": "demo.pdf",
            "chunk_type": "text",
            "chunk_index": 0,
            "page_start": 1,
            "page_end": 1,
            "book_page_start": 1,
            "book_page_end": 1,
            "heading_path": "示例章节 > 连接说明",
            "content": "使用 USB 线缆连接声卡。[图: image_p01_01]\n详细参数见下表：[表: table_p01_01]",
            "prev_chunk_id": None,
            "next_chunk_id": "table-demo-0002",
            "related_chunk_ids": [],
            "contains_code": False,
            "code_languages": [],
            "table_id": None,
            "table_title": None,
            "part_index": None,
            "part_total": None,
            "table_image_uri": None,
            "token_count": 25,
            "content_hash": "demo-hash-text",
            "parser_version": "1.0.0",
            "is_ocr": False,
            "ocr_confidence": None,
        },
        {
            "chunk_id": "table-demo-0002",
            "doc_id": "demo-doc",
            "source_file": "demo.pdf",
            "chunk_type": "table",
            "chunk_index": 1,
            "page_start": 1,
            "page_end": 1,
            "book_page_start": 1,
            "book_page_end": 1,
            "heading_path": "示例章节 > 连接说明",
            "content": "[表: table_p01_01]\n表题：示例参数表\n行数据：\n- 参数：输入 | 值：2",
            "prev_chunk_id": "text-demo-0001",
            "next_chunk_id": None,
            "related_chunk_ids": [],
            "contains_code": False,
            "code_languages": [],
            "table_id": "table_p01_01",
            "table_title": "示例参数表",
            "part_index": 1,
            "part_total": 1,
            "table_image_uri": None,
            "token_count": 20,
            "content_hash": "demo-hash-table",
            "parser_version": "1.0.0",
            "is_ocr": False,
            "ocr_confidence": None,
        },
    ]
    sample_main_texts = [
        "示例章节 > 连接说明\n" + sample_main_rows[0]["content"],
        "示例章节 > 连接说明\n" + sample_main_rows[1]["content"],
    ]

    inserted_main = await operator.insert_main_rows(sample_main_rows, sample_main_texts)
    print(f">>> 主 collection 插入 {inserted_main} 行")

    # 多 query 示例：每个 query 的结果独立返回
    queries = ["如何连接声卡？", "USB 线缆如何选择？"]

    def print_chunk_groups(title: str, groups: list[QuerySearchResult]) -> None:
        print(f"\n===== {title} =====")
        for group in groups:
            print(f"--- query: {group['query']}")
            for hit in group["results"]:
                print("   ", hit["chunk_id"], hit["score"], hit["content"][:60])

    print_chunk_groups(
        "主 collection：稠密检索",
        await operator.main_dense_search(queries, top_k=2),
    )
    print_chunk_groups(
        "主 collection：稀疏检索",
        await operator.main_sparse_search(queries, top_k=2),
    )
    print_chunk_groups(
        "主 collection：混合检索（默认 native）",
        await operator.main_hybrid_search(queries, top_k=2),
    )
    print_chunk_groups(
        "主 collection：混合检索（手动 RRF）",
        await operator.main_hybrid_search_manually(queries, top_k=2),
    )
    print("\n===== 主 collection：按 table_id 补查表格 =====")
    for row in await operator.get_tables_by_ids(["table_p01_01"]):
        print(row["table_id"], row["table_title"], row["content"][:40])

    # ========== image collection 演示 ==========
    await operator.create_image_collection()

    # 入库向量（示例用固定值）：真实场景下 caption 的 dense/sparse 由 BGE-M3 计算，
    # 入库的 image_embedding 由 CLIP 类模型的图像编码器计算。
    # 查询时 dense/sparse 由 image_*_search 内部调用 BGE-M3 编码 query；
    # 多模态查询向量由 CLIP 类模型的文本编码器生成（与入库图片编码器同一模型），
    # 这里同样用固定值演示接口。
    demo_dense = [1.0 / MilvusOperator.TEXT_DENSE_DIM] * MilvusOperator.TEXT_DENSE_DIM
    demo_image_vec = [1.0 / operator.multimodal_dim] * operator.multimodal_dim
    demo_multimodal_query = [1.0 / operator.multimodal_dim] * operator.multimodal_dim
    demo_sparse = {101: 1.0, 202: 0.5}

    sample_image_rows = [
        {
            "image_id": "image_p01_01",
            "chunk_id": "image-demo-0003",
            "doc_id": "demo-doc",
            "source_file": "demo.pdf",
            "image_uri": "assets/images/image_p01_01.png",
            "caption": "示例章节 > 连接说明\n图片展示声卡背面的 USB 接口位置。",
            "heading_path": "示例章节 > 连接说明",
            "page_start": 1,
            "page_end": 1,
            "book_page_start": 1,
            "book_page_end": 1,
            "token_count": 18,
            "content_hash": "demo-hash-image",
            "parser_version": "1.0.0",
            "is_ocr": False,
            "ocr_confidence": None,
            "dense_embedding": demo_dense,
            "sparse_embedding": demo_sparse,
            "image_embedding": demo_image_vec,
        }
    ]

    inserted_images = await operator.insert_image_rows(sample_image_rows)
    print(f"\n>>> image collection 插入 {inserted_images} 行")

    # 每个 query 对应的多模态查询向量（CLIP 文本编码器生成；这里用固定值演示）
    demo_multimodal_queries = [demo_multimodal_query for _ in queries]

    def print_image_groups(title: str, groups: list[QuerySearchResult]) -> None:
        print(f"\n===== {title} =====")
        for group in groups:
            print(f"--- query: {group['query']}")
            for hit in group["results"]:
                print("   ", hit["image_id"], hit["score"], hit["caption"][:50])

    print_image_groups(
        "image collection：caption 稠密检索（文本 query）",
        await operator.image_dense_search(queries, top_k=2, score_threshold=0.0),
    )
    print_image_groups(
        "image collection：caption 稀疏检索（文本 query）",
        await operator.image_sparse_search(queries, top_k=2),
    )
    print_image_groups(
        "image collection：多模态向量检索（文本 query 的 CLIP 文本向量）",
        await operator.image_multimodal_search(
            queries,
            demo_multimodal_queries,
            top_k=2,
        ),
    )
    print_image_groups(
        "image collection：多路文本检索 + 内置 RRF 融合",
        await operator.image_hybrid_search(
            queries,
            query_multimodal_embeddings=demo_multimodal_queries,
            top_k=2,
        ),
    )


if __name__ == "__main__":
    asyncio.run(_demo())
