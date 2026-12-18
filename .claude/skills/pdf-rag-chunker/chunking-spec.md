# 一、版面分析与预处理
1. 识别元素类型：标题、正文、列表、代码块、表格、图片、公式、图题/表题、页眉页脚、目录、脚注。
2. 去除页眉、页脚、页码、水印、目录页，不进入任何 chunk。
3. 按正确的阅读顺序排列（注意多栏布局）。
4. 合并排版造成的折行和跨页断开的段落，处理英文连字符断词。
5. 根据书签、字号、编号构建标题层级树。
6. 扫描页走 OCR，并在 metadata 中标记。

# 二、文本分块
1. 大小参数（可配置）：目标 500–800 tokens，硬上限 8192 tokens。token 数用所选 embedding model 的 tokenizer 计算，且包含拼接的标题路径。
2. 优先按章节分块。超出目标大小时，依次按段落、换行、句末标点（。！？.!?）、分号和逗号切分，最后按 token 硬切。切开后再贪心合并到接近目标大小。
3. 不要在小数、缩写、URL 中间切分。
4. 过小的块（<100 tokens）与同一章节的相邻块合并，不跨一级章节。
5. 同一章节内的相邻块保留约 10% 重叠，按完整句子重叠。
6. 图片、表格在原位置留占位符，如 [表: table_id]、[图: image_id]，并记录关联 ID。

# 三、代码块
1. 作为段落嵌入文本块，用 ``` 包裹，能识别语言则标注。
2. 合并跨页代码块，去除混入的页眉页脚和行号，尽量按坐标还原缩进。
3. 正常情况下不切断代码块，可为此超过目标大小。只有超过硬上限时，才按函数/类、空行、行的顺序切分，每段补齐 ```，并标记 part_index / part_total。

# 四、表格
1. 一个表格为一个 chunk，合并跨页表格，去除重复表头。
2. 每行拼接表头，如：姓名：小张 | 性别：男 | 年龄：25。处理多级表头和合并单元格。
3. chunk 内容包含：标题路径、表题、紧邻的说明文字（前后各最多一段）、行数据。
4. 超过硬上限时按行切分，每段重复表题和表头，共享同一 table_id。
5. metadata 保存完整原表的 HTML 和表格区域截图路径。原表不参与向量化。

# 五、图片
1. 提取并保存图片，记录 uri。矢量绘制的流程图、架构图按区域渲染为图片。
2. 过滤 logo、图标、装饰线等无意义图片，过滤清单写入报告。
3. 保留图题、前后文、图内 OCR 文字（如有）。

# 六、字段
所有 chunk 包含：
- chunk_id（确定性生成，重复运行不变）、doc_id（文件内容哈希）、source_file
- chunk_type（text / table / image）、chunk_index（全文阅读顺序）
- page_start、page_end、bbox 列表
- heading_path（如 ["第3章", "3.2 节"]）
- content（原始内容）、embedding_text（拼接标题路径后用于向量化的内容）
- token_count、content_hash、prev_chunk_id、next_chunk_id、related_chunk_ids
- parser_version

类型专属字段：
- table：table_id、table_html、table_image_uri、part_index、part_total
- image：image_id、image_uri、caption、context_before、context_after
- text：contains_code、code_languages

# 七、输出
1. text_chunks.json、table_chunks.json、image_chunks.json（UTF-8，中文不转义）。
2. preview.md：按阅读顺序展示所有 chunk 及页码、token 数，便于人工核对。
3. report.json：各类型数量、token 分布，以及告警（超限、疑似断裂的表格/代码、识别置信度低的页面）。
4. 精简输出示例见 [examples/output_example.md](examples/output_example.md)，对齐其字段结构与文件组织即可；实际生成的大 JSON 按需抽查，不要整文件读取。

# 八、代码要求
- 解析、清理、分块、输出分模块实现，参数集中配置。
- 自动校验：无 chunk 超过硬上限、代码围栏成对、ID 唯一、关联 ID 都存在。
- 无法确定的识别结果记入告警，不要静默丢弃内容。