"""
Milvus 向量数据库操作：主 collection（text + table）与 image collection。

本文件包含两类 collection 的 schema 定义、索引创建、插入与检索逻辑：

1. 主 collection（默认名 ``chunks``）
   - 只存 ``text`` 和 ``table`` 类型的 chunk，不存图片；
   - 两个向量字段：
     * ``dense_embedding``：稠密向量（FLOAT_VECTOR，1024 维，COSINE）；
     * ``sparse_embedding``：稀疏词权重（SPARSE_FLOAT_VECTOR，IP）；
   - 入库时由调用方通过 ModelClient 生成向量并放入 row，本类只写库；
   - 查询时本类通过注入的 ModelClient 生成 query 向量。

2. image collection（默认名 ``image_chunks``）
   - 存图片的路径/元数据与 caption 文本；
   - 主键与主 collection 保持一致，都是 ``chunk_id``（与 text 中的
     ``[图: chunk_id]`` 占位符对应），同样带 ``chunk_index`` 与主 collection 对齐；
   - 三个向量：
     * ``dense_embedding``：caption 的文本稠密向量；
     * ``sparse_embedding``：caption 的文本稀疏向量；
     * ``image_embedding``：图片自身的 CLIP 类多模态向量；
   - 入库时由调用方通过 ModelClient 完成 VLM 描述、caption 文本向量化和图片 CLIP
     向量化，本类只接收准备完整的 row；
   - 检索时 dense/sparse 使用 ModelClient 的文本向量，image_embedding 使用与入库图片
     同一 CLIP 类模型的文本编码器生成的向量（文本搜图）。

两个 collection 都支持多文档共享：检索时可通过 ``filter``（例如
``doc_id == "..."``）限定文档；表格补查 ``get_tables_by_chunk_ids`` 直接按
全局唯一的 ``chunk_id`` 查询。

设计约定（很重要）：
- 本文件不导入/解析任何 JSON 数据，也不知道上游 JSON 的字段结构；
  不读取文件、不拼接字段（例如不 join heading_path、不派生 caption），
  所有标量字段和向量都作为现成参数由调用方传入。
- 本类不初始化或持有任何模型，只依赖构造时注入的 ModelClient 接口；模型初始化、
  健康检查和资源关闭由调用方负责。
- 对外方法均为异步：Milvus 网络 I/O 使用 ``await``，模型请求由 ModelClient 负责异步执行。
- text 中的 ``[表: chunk_id]``、``[图: chunk_id]`` 占位符在检索结果中保持原样，
  占位符替换、表格补查与 prompt/message 拼接在 ``prompt_builder.py`` 中完成。
- 所有检索方法都支持多 query，返回按 query 隔离的分组列表
  ``[{"query": 问题, "results": [...]}, ...]``；query 之间结果不融合，
  混合检索的 RRF 只在单个 query 内部的多路之间进行。
"""

from __future__ import annotations

import asyncio
from typing import Any, Iterable, TypedDict

from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, RRFRanker

from model_client import DefaultModelClient, ModelClient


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


def _escape_filter_value(value: str) -> str:
    """转义 Milvus filter 表达式中的字符串字面量。"""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _normalize_chunk_ids(chunk_ids: Iterable[str]) -> list[str]:
    """把 chunk_id 列表去除空白项并按首次出现顺序去重。"""
    normalized: list[str] = []
    seen: set[str] = set()
    for chunk_id in chunk_ids:
        value = str(chunk_id).strip() if chunk_id is not None else ""
        if not value:
            continue
        if value not in seen:
            seen.add(value)
            normalized.append(value)
    return normalized


def _fuse_route_hits(
    route_hits: list[tuple[str, list[dict[str, Any]]]],
    *,
    id_field: str,
    rrf_k: int,
    top_k: int,
) -> list[dict[str, Any]]:
    """对单个 query 的多路检索结果做客户端 RRF 融合。

    ``route_hits`` 中每一路应已按该路的相似度阈值过滤，列表顺序即该路排名顺序。
    融合结果保留每路的 ``{route}_score`` / ``{route}_rank``、``rrf_score``，并将
    ``score`` 统一设为 ``rrf_score``，方便调用方按统一字段排序。
    """
    route_names = [route_name for route_name, _ in route_hits]
    fused: dict[Any, dict[str, Any]] = {}

    for route_name, hits in route_hits:
        for rank, hit in enumerate(hits, start=1):
            item_id = hit[id_field]
            item = fused.get(item_id)
            if item is None:
                # 复制基础字段（去掉单路原始 score，稍后用融合分作为 score）
                base = {k: v for k, v in hit.items() if k != "score"}
                item = {
                    **base,
                    "score": 0.0,
                    "rrf_score": 0.0,
                }
                for name in route_names:
                    item[f"{name}_score"] = None
                    item[f"{name}_rank"] = None
                fused[item_id] = item

            item[f"{route_name}_rank"] = rank
            item[f"{route_name}_score"] = hit["score"]
            item["rrf_score"] += 1.0 / (rrf_k + rank)

    results = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )
    for item in results:
        item["score"] = item["rrf_score"]
    return results[:top_k]


class MilvusOperator:
    """主 collection 与 image collection 的统一操作类。

    一个 ``MilvusOperator`` 实例共享：
    - 一个 ``AsyncMilvusClient``（同一 Milvus 异步连接）；
    - 一个调用方注入的 ``ModelClient`` 接口，用于检索阶段的向量生成。

    请记住向量字段名约定：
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

    # 文本稠密向量维度（建表时必须与模型输出一致）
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
        "table_title",
        "table_image_uri",
        "token_count",
        "parser_version",
        "is_ocr",
        "ocr_confidence",
    ]

    # 按 chunk_id 补查表格时默认取回的字段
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
        "table_title",
        "table_image_uri",
    ]

    # image collection 检索时取回的标量字段
    IMAGE_OUTPUT_FIELDS = [
        "chunk_id",
        "doc_id",
        "source_file",
        "chunk_index",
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
        model_client: ModelClient,
        main_collection_name: str = "chunks",
        image_collection_name: str = "image_chunks",
        multimodal_dim: int = 512,
        uri: str = "http://localhost:19530",
    ):
        """初始化 Milvus 操作类。

        参数：
        - model_client: 模型请求接口实例，由调用方创建、初始化和关闭；
          本类只使用它生成检索 query 向量，不持有或关闭它的生命周期。
        - main_collection_name: 主 collection 名称（text + table），默认 ``chunks``。
        - image_collection_name: image collection 名称，默认 ``image_chunks``。
        - multimodal_dim: 图片多模态向量的维度，建表时写入 schema，后续传入的
          ``image_embedding`` 必须与该维度一致。修改维度需要重建 image collection。
        - uri: Milvus 服务地址，默认本机 ``http://localhost:19530``。

        ``AsyncMilvusClient`` 的构造函数只保存配置并延迟建立连接，不执行网络 I/O，
        因此这里直接创建客户端，不需要额外的异步初始化步骤。
        """
        self.model_client = model_client
        self.main_collection_name = main_collection_name
        self.image_collection_name = image_collection_name
        self.multimodal_dim = multimodal_dim
        self.uri = uri
        self.client: AsyncMilvusClient | None = AsyncMilvusClient(uri=self.uri)

    async def close(self) -> None:
        """关闭底层 Milvus 异步客户端，释放连接资源。"""
        if self.client is not None:
            await self.client.close()
            self.client = None

    def _ensure_client(self) -> AsyncMilvusClient:
        if self.client is None:
            raise RuntimeError("MilvusOperator 已关闭")
        return self.client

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
        - nullable=True：该字段允许为 null（例如 text 行没有 table_title）。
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
        schema.add_field("table_title", DataType.VARCHAR, max_length=512, nullable=True)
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
        - COSINE 是余弦相似度，文本 embedding 的稠密向量通常已做 L2 归一化，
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
    # 主 collection 插入与检索（调用方提供入库向量，检索使用 ModelClient）
    # ------------------------------------------------------------------

    async def insert_main_rows(
        self,
        rows: list[dict[str, Any]],
        insert_batch_size: int = 500,
    ) -> int:
        """向主 collection 批量插入已准备好的 text/table 行。

        参数：
        - rows: 每项包含主 collection schema 的标量字段，以及调用方通过
          ``ModelClient.embed_texts`` 预先算好的 ``dense_embedding`` 和
          ``sparse_embedding``。本方法不生成向量、不拼接字段、不读取文件。
        - insert_batch_size: 每次写入 Milvus 的行数。

        返回：成功插入的总行数。
        """
        if not rows:
            return 0

        client = self._ensure_client()
        required_vector_fields = (self.DENSE_FIELD, self.SPARSE_FIELD)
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

        total = 0
        for start in range(0, len(rows), insert_batch_size):
            batch = rows[start : start + insert_batch_size]
            result = await client.insert(self.main_collection_name, batch)
            total += result["insert_count"]

        # flush 让新写入的数据对后续检索可见
        await client.flush(self.main_collection_name)
        return total

    def _format_hits(self, hits: Iterable[Any], id_field: str) -> list[dict[str, Any]]:
        """把 Milvus 的原始 hit 统一整理成普通 dict。

        Milvus search 返回的每个 hit 一般包含：
        - id：主键值（两个 collection 都是 chunk_id）；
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

    async def _search_main_dense_vectors(
        self,
        dense_vectors: list[list[float]],
        top_k: int,
        filter: str = "",
    ) -> list[list[dict[str, Any]]]:
        """批量检索主 collection 稠密向量，返回顺序与 dense_vectors 一致。"""
        hits_per_vector = await self._ensure_client().search(
            collection_name=self.main_collection_name,
            data=dense_vectors,
            anns_field=self.DENSE_FIELD,
            limit=top_k,
            filter=filter,
            output_fields=self.MAIN_OUTPUT_FIELDS,
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},  # 查询阶段 HNSW 的候选列表大小
            },
        )
        return [self._format_hits(hits, "chunk_id") for hits in hits_per_vector]

    async def _search_main_sparse_vectors(
        self,
        sparse_vectors: list[dict[int, float]],
        top_k: int,
        filter: str = "",
    ) -> list[list[dict[str, Any]]]:
        """批量检索主 collection 稀疏向量，返回顺序与 sparse_vectors 一致。"""
        hits_per_vector = await self._ensure_client().search(
            collection_name=self.main_collection_name,
            data=sparse_vectors,
            anns_field=self.SPARSE_FIELD,
            limit=top_k,
            filter=filter,
            output_fields=self.MAIN_OUTPUT_FIELDS,
            search_params={
                "metric_type": "IP",
                "params": {"drop_ratio_search": 0.2},  # 查询时忽略权重最小的 20% 维度
            },
        )
        return [self._format_hits(hits, "chunk_id") for hits in hits_per_vector]

    async def main_dense_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 稠密向量检索（支持多 query，query 之间结果隔离）。

        参数：
        - queries: 单个 query 字符串或 query 列表；内部用 ModelClient 批量编码；
        - top_k: 每个 query 各自返回的结果数量；
        - filter: Milvus 标量过滤表达式，原样透传，例如
          ``chunk_type == "text"`` 或 ``chunk_type in ["text", "table"]``。

        返回：每个 query 一个 ``{"query": ..., "results": [...]}`` 分组，
        不同 query 的结果各自独立、不合并。``content`` 仍保留原始占位符。
        """
        query_list = _normalize_queries(queries)
        embedding = await self.model_client.embed_texts(query_list)
        await self._ensure_client().load_collection(self.main_collection_name)

        results_per_query = await self._search_main_dense_vectors(
            embedding.dense,
            top_k=top_k,
            filter=filter,
        )
        return [
            {"query": query, "results": results}
            for query, results in zip(query_list, results_per_query)
        ]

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
        embedding = await self.model_client.embed_texts(query_list)
        await self._ensure_client().load_collection(self.main_collection_name)

        results_per_query = await self._search_main_sparse_vectors(
            embedding.sparse,
            top_k=top_k,
            filter=filter,
        )
        return [
            {"query": query, "results": results}
            for query, results in zip(query_list, results_per_query)
        ]

    async def main_hybrid_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 混合检索（默认手动实现 RRF，支持多 query）。

        RRF（Reciprocal Rank Fusion，倒数排名融合）公式：

            RRF(d) = Σ_i 1 / (rrf_k + rank_i(d))

        其中 rank_i(d) 是文档 d 在第 i 路检索结果中的排名（从 1 开始）。
        为什么用排名而不是直接相加分数：稠密检索的 COSINE 分数和稀疏检索的 IP
        分数不在同一个量纲上，不能直接相加；RRF 只使用排名，天然规避这个问题。

        多 query 时**每个 query 独立做 dense+sparse 的 RRF 融合**，query 与 query
        之间不融合；每个 query 的候选数由 candidate_k 控制。每条结果保留
        ``dense_score`` / ``sparse_score``、对应 rank、``rrf_score``，并将
        ``score`` 统一设为 ``rrf_score``。
        """
        query_list = _normalize_queries(queries)
        if candidate_k is None:
            candidate_k = top_k * 4

        embedding = await self.model_client.embed_texts(query_list)
        await self._ensure_client().load_collection(self.main_collection_name)

        # 所有 query 的 dense/sparse 各批量取回一次，再逐 query 在客户端融合。
        dense_hits_per_query = await self._search_main_dense_vectors(
            embedding.dense,
            top_k=candidate_k,
            filter=filter,
        )
        sparse_hits_per_query = await self._search_main_sparse_vectors(
            embedding.sparse,
            top_k=candidate_k,
            filter=filter,
        )

        groups: list[QuerySearchResult] = []
        for query, dense_hits, sparse_hits in zip(
            query_list, dense_hits_per_query, sparse_hits_per_query
        ):
            results = _fuse_route_hits(
                [("dense", dense_hits), ("sparse", sparse_hits)],
                id_field="chunk_id",
                rrf_k=rrf_k,
                top_k=top_k,
            )
            groups.append({"query": query, "results": results})

        return groups

    async def main_hybrid_search_native(
        self,
        queries: str | list[str],
        top_k: int = 3,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        filter: str = "",
    ) -> list[QuerySearchResult]:
        """主 collection 混合检索（Milvus 内置 hybrid_search + RRFRanker）。

        支持多 query：每个 query 分别构造自己的 dense + sparse 两个
        AnnSearchRequest，并单独调用 Milvus 内置融合；不同 query 的结果彼此隔离。
        两路检索和 RRF 融合都在 Milvus 服务端完成，客户端只拿每个 query 的最终 top_k。
        该实现拿不到分路原始分数和排名，仅返回融合后的 ``score`` 并同步到
        ``rrf_score``。
        """
        query_list = _normalize_queries(queries)
        if candidate_k is None:
            candidate_k = top_k * 4

        client = self._ensure_client()
        embedding = await self.model_client.embed_texts(query_list)
        await client.load_collection(self.main_collection_name)

        groups: list[QuerySearchResult] = []
        for query, dense_vector, sparse_vector in zip(
            query_list, embedding.dense, embedding.sparse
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

            results = self._format_hits(hits, "chunk_id")
            for item in results:
                # Milvus 内置 RRF 只返回融合分，同步到 rrf_score；分路字段置空保持结构一致
                item["rrf_score"] = item["score"]
                for field in ("dense_score", "sparse_score", "dense_rank", "sparse_rank"):
                    item.setdefault(field, None)

            groups.append({"query": query, "results": results})

        return groups

    async def get_tables_by_chunk_ids(
        self,
        chunk_ids: Iterable[str],
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """按 chunk_id 批量查询主 collection 中的 table 行。

        用途：主检索命中 text chunk 后，如果它包含 ``[表: chunk_id]`` 占位符，
        而对应 table chunk 不在本次检索结果中，检索阶段可以调用本方法补齐表格，
        再交给 prompt 工具做占位符替换。

        参数：
        - chunk_ids: 需要查询的 table chunk_id 列表（本方法不解析占位符）；
        - output_fields: 需要返回的字段，默认使用 ``TABLE_OUTPUT_FIELDS``。

        返回：匹配到的 table 行列表（可能为空）。
        """
        unique_ids = _normalize_chunk_ids(chunk_ids)
        if not unique_ids:
            return []

        values = ", ".join(
            f'"{_escape_filter_value(chunk_id)}"' for chunk_id in unique_ids
        )
        filter_expr = f'chunk_id in [{values}] and chunk_type == "table"'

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
        - 主键与主 collection 一致，都是 ``chunk_id``（全局唯一，便于两个 collection
          通过 chunk_id 关联，也支持多文档共享）；
        - 同样包含 ``chunk_index``，与主 collection 的全文阅读顺序保持一致；
        - ``caption`` 由调用方传入**已经拼接好的完整文本**（后续可包含 VLM 生成的描述）；
        - ``dense_embedding`` / ``sparse_embedding`` 是 caption 的文本向量；
        - ``image_embedding`` 是图片自身的多模态向量（CLIP 类模型），维度由
          ``self.multimodal_dim`` 决定。
        """
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)

        # ---- 主键与图片基础字段 ----
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("source_file", DataType.VARCHAR, max_length=255)
        schema.add_field("chunk_index", DataType.INT32)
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
        - rows: 每项已经是完整的一行数据，由调用方通过 ModelClient 准备好：
          * 全部标量字段（chunk_id、chunk_index、image_uri、caption 等；caption 由调用方结合
            ``ModelClient.describe_image`` 的输出处理后写入）；
          * ``dense_embedding``（caption 文本的稠密向量，1024 维）；
          * ``sparse_embedding``（caption 文本的稀疏向量，dict）；
          * ``image_embedding``（调用方通过 ``ModelClient.embed_clip_images``
            生成的图片向量，维度等于 self.multimodal_dim）。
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

    async def _search_image_vectors(
        self,
        query_vectors: list[Any],
        *,
        anns_field: str,
        search_params: dict[str, Any],
        top_k: int,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[list[dict[str, Any]]]:
        """批量检索 image collection，返回顺序与 query_vectors 一致。

        dense / sparse / 多模态三路只是 anns_field、search_params 和查询向量不同，
        这里统一封装单次批量 search + hit 格式化和 score_threshold 过滤。
        """
        hits_per_vector = await self._ensure_client().search(
            collection_name=self.image_collection_name,
            data=query_vectors,
            anns_field=anns_field,
            limit=top_k,
            filter=filter,
            output_fields=self.IMAGE_OUTPUT_FIELDS,
            search_params=search_params,
        )
        return [
            self._apply_score_threshold(
                self._format_hits(hits, "chunk_id"),
                score_threshold,
            )
            for hits in hits_per_vector
        ]

    async def image_dense_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection：用用户文本 query 检索 caption 的稠密向量（支持多 query）。

        每个 query 内部通过 ModelClient 编码成 1024 维稠密向量，再与 caption 的
        ``dense_embedding`` 做 COSINE 相似度检索；不同 query 的结果彼此隔离。

        参数：
        - queries: 单个 query 或 query 列表；
        - top_k: 每个 query 各自返回的数量；
        - filter: Milvus 过滤表达式（可选）；
        - score_threshold: 对每个 query 的余弦分数独立过滤，低于阈值的结果不返回。

        返回：每个 query 一个 ``{"query": ..., "results": [...]}`` 分组。
        """
        query_list = _normalize_queries(queries)
        embedding = await self.model_client.embed_texts(query_list)
        await self._ensure_client().load_collection(self.image_collection_name)

        results_per_query = await self._search_image_vectors(
            embedding.dense,
            anns_field=self.DENSE_FIELD,
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},
            },
            top_k=top_k,
            filter=filter,
            score_threshold=score_threshold,
        )
        return [
            {"query": query, "results": results}
            for query, results in zip(query_list, results_per_query)
        ]

    async def image_sparse_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection：用用户文本 query 检索 caption 的稀疏向量（支持多 query）。

        每个 query 内部用文本 embedding 生成稀疏词权重（dict[token_id, weight]），
        再与 caption 的 ``sparse_embedding`` 做 IP 相似度检索；query 之间结果隔离。
        """
        query_list = _normalize_queries(queries)
        embedding = await self.model_client.embed_texts(query_list)
        await self._ensure_client().load_collection(self.image_collection_name)

        results_per_query = await self._search_image_vectors(
            embedding.sparse,
            anns_field=self.SPARSE_FIELD,
            search_params={
                "metric_type": "IP",
                "params": {"drop_ratio_search": 0.2},
            },
            top_k=top_k,
            filter=filter,
            score_threshold=score_threshold,
        )
        return [
            {"query": query, "results": results}
            for query, results in zip(query_list, results_per_query)
        ]

    async def image_multimodal_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        filter: str = "",
        score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection：用 CLIP 文本向量检索图片（支持多 query）。

        检索的是 ``image_embedding`` 字段（入库时由 CLIP 类模型的图像编码器
        对图片编码得到），类内调用 ``ModelClient.embed_clip_texts`` 生成查询向量，
        使查询文本和图片向量处于同一个多模态向量空间。
        每个 query 的检索和 score_threshold 过滤互相独立。
        """
        query_list = _normalize_queries(queries)
        multimodal_vectors = await self.model_client.embed_clip_texts(query_list)
        await self._ensure_client().load_collection(self.image_collection_name)

        results_per_query = await self._search_image_vectors(
            multimodal_vectors,
            anns_field=self.IMAGE_VECTOR_FIELD,
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},
            },
            top_k=top_k,
            filter=filter,
            score_threshold=score_threshold,
        )
        return [
            {"query": query, "results": results}
            for query, results in zip(query_list, results_per_query)
        ]

    async def image_hybrid_search(
        self,
        queries: str | list[str],
        top_k: int = 3,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        filter: str = "",
        dense_score_threshold: float | None = None,
        clip_score_threshold: float | None = None,
    ) -> list[QuerySearchResult]:
        """image collection 手动两路检索 + RRF 融合（支持多 query）。

        对**每个 query 独立地**做两路检索与融合：
        1. dense：文本 embedding 稠密向量 → ``dense_embedding``（caption 向量，COSINE）；
        2. clip ：CLIP 文本向量 → ``image_embedding``（图片向量，COSINE）。

        sparse 路由不参与 image hybrid：caption 由 VLM 生成，关键词匹配不可靠。
        两路分别在 RRF 融合前按自身阈值过滤：

        - ``dense_score_threshold`` 过滤 dense 余弦分数；
        - ``clip_score_threshold`` 过滤 CLIP 余弦分数。

        阈值为 None 时不启用该路过滤；过滤后结果少于 top_k 时不回填未达标结果。
        每条结果保留 ``dense_score`` / ``clip_score``、``dense_rank`` / ``clip_rank``、
        ``rrf_score``，且 ``score == rrf_score``。
        """
        query_list = _normalize_queries(queries)
        if candidate_k is None:
            candidate_k = top_k * 4

        embedding = await self.model_client.embed_texts(query_list)
        multimodal_vectors = await self.model_client.embed_clip_texts(query_list)
        await self._ensure_client().load_collection(self.image_collection_name)

        # 两路分别批量检索全部 query，并在融合前应用各自的相似度阈值。
        dense_hits_per_query = await self._search_image_vectors(
            embedding.dense,
            anns_field=self.DENSE_FIELD,
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},
            },
            top_k=candidate_k,
            filter=filter,
            score_threshold=dense_score_threshold,
        )
        clip_hits_per_query = await self._search_image_vectors(
            multimodal_vectors,
            anns_field=self.IMAGE_VECTOR_FIELD,
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},
            },
            top_k=candidate_k,
            filter=filter,
            score_threshold=clip_score_threshold,
        )

        groups: list[QuerySearchResult] = []
        for query, dense_hits, clip_hits in zip(
            query_list, dense_hits_per_query, clip_hits_per_query
        ):
            results = _fuse_route_hits(
                [("dense", dense_hits), ("clip", clip_hits)],
                id_field="chunk_id",
                rrf_k=rrf_k,
                top_k=top_k,
            )
            groups.append({"query": query, "results": results})

        return groups


async def _demo() -> None:
    # ------------------------------------------------------------------
    # 演示：使用内存中的示例参数，不读取任何 JSON 文件
    # ------------------------------------------------------------------
    # 真实使用时：
    # - rows / caption / 图片向量由入库脚本通过 ModelClient 准备（例如读取
    #   chunk_output JSON、调用 VLM 生成描述、调用 text embedding 和 CLIP 生成向量）；
    # - 本文件只负责 schema、插入和检索。
    model_client = DefaultModelClient()
    await model_client.initialize()
    operator = MilvusOperator(model_client=model_client)
    try:
        await _run_demo(operator)
    finally:
        await operator.close()
        await model_client.close()


async def _run_demo(operator: MilvusOperator) -> None:
    # ========== 主 collection 演示（text + table） ==========
    await operator.create_main_collection()

    # 示例标量行：字段需与主 collection schema 对应（这里仅为演示）；
    # 入库前由调用方通过 ModelClient 生成向量并放入 row。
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
            "content": "使用 USB 线缆连接声卡。[图: image-demo-0003]\n详细参数见下表：[表: table-demo-0002]",
            "prev_chunk_id": None,
            "next_chunk_id": "table-demo-0002",
            "related_chunk_ids": [],
            "contains_code": False,
            "code_languages": [],
            "table_title": None,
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
            "content": "[表: table-demo-0002]\n表题：示例参数表\n行数据：\n- 参数：输入 | 值：2",
            "prev_chunk_id": "text-demo-0001",
            "next_chunk_id": None,
            "related_chunk_ids": [],
            "contains_code": False,
            "code_languages": [],
            "table_title": "示例参数表",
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
    main_embedding = await operator.model_client.embed_texts(sample_main_texts)
    sample_main_rows = [
        {
            **row,
            MilvusOperator.DENSE_FIELD: dense,
            MilvusOperator.SPARSE_FIELD: sparse,
        }
        for row, dense, sparse in zip(
            sample_main_rows, main_embedding.dense, main_embedding.sparse
        )
    ]

    inserted_main = await operator.insert_main_rows(sample_main_rows)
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
        "主 collection：混合检索（默认手动 RRF）",
        await operator.main_hybrid_search(queries, top_k=2),
    )
    print_chunk_groups(
        "主 collection：混合检索（Milvus 内置 RRF）",
        await operator.main_hybrid_search_native(queries, top_k=2),
    )
    print("\n===== 主 collection：按 chunk_id 补查表格 =====")
    for row in await operator.get_tables_by_chunk_ids(["table-demo-0002"]):
        print(row["chunk_id"], row["table_title"], row["content"][:40])

    # ========== image collection 演示 ==========
    await operator.create_image_collection()

    # 入库向量由调用方通过 ModelClient 生成：caption 的 dense/sparse 来自
    # embed_texts，image_embedding 来自 embed_clip_images。
    # 检索时 dense/sparse 和 CLIP 查询向量由 image_*_search 内部生成。
    demo_image_bytes = DefaultModelClient.HEALTHCHECK_IMAGE_PNG
    demo_caption = "示例章节 > 连接说明\n图片展示声卡背面的 USB 接口位置。"
    demo_caption_embedding = await operator.model_client.embed_texts([demo_caption])
    demo_dense = demo_caption_embedding.dense[0]
    demo_sparse = demo_caption_embedding.sparse[0]
    demo_image_vec = (
        await operator.model_client.embed_clip_images([demo_image_bytes])
    )[0]

    sample_image_rows = [
        {
            "chunk_id": "image-demo-0003",
            "doc_id": "demo-doc",
            "source_file": "demo.pdf",
            "chunk_index": 2,
            "image_uri": "pdf-rag-chunker-demo0000/chunk_output/assets/images/image-demo-0003.png",
            "caption": demo_caption,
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

    def print_image_groups(title: str, groups: list[QuerySearchResult]) -> None:
        print(f"\n===== {title} =====")
        for group in groups:
            print(f"--- query: {group['query']}")
            for hit in group["results"]:
                print("   ", hit["chunk_id"], hit["score"], hit["caption"][:50])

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
        await operator.image_multimodal_search(queries, top_k=2),
    )
    print_image_groups(
        "image collection：三路检索 + 内置 RRF 融合",
        await operator.image_hybrid_search(queries, top_k=2),
    )


if __name__ == "__main__":
    asyncio.run(_demo())
