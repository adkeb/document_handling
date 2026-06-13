# Document Handling

独立文档处理模块，抽自当前 RAG 项目的文档入库链路。它负责把 PDF、图片、Office、文本类文件解析成可入库的页级 Markdown/文本，并保留 OCR/解析证据链，后续可接 chunk、embedding、Milvus 或其他向量库。

## 目标

- PDF 优先使用文本层，避免对可抽取文本做不必要 OCR。
- 混合 PDF 支持页级分流：文本层有效页保留文本层，低文本页单独送 MinerU OCR。
- 文本层 PDF 页面里的大块嵌入图片可自动裁剪，并单独用 MinerU OCR 补充到该页内容。
- 扫描 PDF、图片页使用 MinerU `hybrid-engine --effort medium` 生成 Markdown。
- 每页保留原图、Markdown、纯文本、raw JSON、框图和质量报告。
- 输出统一的 `ParsedDocument / ParsedPage`，方便接入 RAG 入库。
- 内置面向法律/研报文档的结构化 chunker。

## 目录结构

```text
document_handling/
├── README.md
├── requirements.txt
├── examples/
│   └── parse_file.py
└── document_handling/
    ├── __init__.py
    ├── document_quality.py
    ├── ingestion_paths.py
    ├── local_document_parser.py
    ├── mineru_document_parser.py
    ├── parser_router.py
    └── structured_chunker.py
```

核心文件说明：

- `parser_router.py`：统一解析入口，负责按文件类型路由。
- `mineru_document_parser.py`：封装 MinerU CLI，解析 MinerU 输出。
- `local_document_parser.py`：本地解析器，处理 TXT/MD/HTML/DOCX/XLSX/PPTX，以及旧接口兼容。
- `document_quality.py`：页级质量门控。
- `ingestion_paths.py`：原件和证据链路径管理。
- `structured_chunker.py`：结构化切块。

## 安装

建议使用独立虚拟环境。

```bash
cd /root/sakura/work/document_handling
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

系统依赖建议安装 Poppler 工具：

```bash
apt-get update
apt-get install -y poppler-utils
```

需要这些命令：

- `pdftotext`：提取 PDF 文本层
- `pdftoppm`：渲染 PDF 页面和 MinerU layout PDF
- `pdfseparate` / `pdfunite`：可选，用于限制 PDF OCR 页数

Python 依赖里包含 `PyMuPDF`，用于检测和裁剪 PDF 页面中的嵌入图片。

## MinerU 配置

默认使用 MinerU hybrid medium：

```bash
export LOCAL_OCR_BACKEND=mineru_hybrid_medium
export MINERU_MODEL_SOURCE=modelscope
export MINERU_HYBRID_EFFORT=medium
export MINERU_PARSE_METHOD=auto
export MINERU_LANG=ch
export MINERU_TIMEOUT=1800
```

如果 `mineru` 不在 `PATH` 中，指定完整路径：

```bash
export MINERU_BIN=/path/to/.venv/bin/mineru
```

实际调用形态：

```bash
mineru -p <file> -o <output_dir> -b hybrid-engine --effort medium -m auto -l ch
```

## 解析策略

### PDF

PDF 使用 text-layer first：

```text
PDF
-> pdftotext -layout
-> pdfplumber
-> 如果整页文本层有效：直接使用文本层
-> 如果部分页面文本不足：只把低文本页送 MinerU hybrid medium OCR
-> 如果页面有大块嵌入图片：裁剪图片区域并用 MinerU OCR 补充到该页
-> 如果整份 PDF 文本层为空/不足：整份 PDF 送 MinerU hybrid medium OCR
```

这样可以降低法律条文、数字、案号、表格 OCR 误差。只有扫描 PDF、低文本页或文本页中的大图区域才会进入 OCR。

内嵌图片 OCR 的输出会写入：

```text
storage/artifacts/{document_id}/pages/{page_no}/embedded_image_ocr/
```

并合并到该页的 `ocr.md`、`ocr.txt`、`ocr_raw.json` 和质量报告里。

### 图片

图片直接走 MinerU hybrid medium，并按单页文档处理。

### Office / 文本文件

- DOCX：`python-docx`
- XLSX：`openpyxl`
- PPTX：`python-pptx`
- TXT/MD/HTML/CSV/JSON/YAML/XML：直接读取或 HTML 转文本

## 输出产物

默认输出根目录为：

```text
storage/artifacts/{document_id}/
```

页级证据链：

```text
storage/artifacts/{document_id}/pages/{page_no}/
├── page_{page_no}.png
├── ocr_raw.json
├── ocr.md
├── ocr.txt
├── spotting_raw.json
├── spotting_boxes.png
└── quality.json
```

字段含义：

- `page_*.png`：页面原图或输入图片。
- `ocr_raw.json`：MinerU 页级 blocks、Markdown、源文件路径等。
- `ocr.md`：用于后续 chunk 的 Markdown 成稿。
- `ocr.txt`：从 Markdown 提取的纯文本。
- `spotting_raw.json`：MinerU block/bbox 信息。
- `spotting_boxes.png`：MinerU layout PDF 渲染图，或根据 bbox 绘制的框图。
- `quality.json`：质量门控结果。

## Python 使用

### 解析文件

```python
from document_handling import ParserRouter

parsed = ParserRouter().parse(
    file_path="/path/to/file.pdf",
    file_name="file.pdf",
    document_id="demo_doc_001",
)

print(parsed.method)
for page in parsed.pages:
    print(page.page_no, page.parser_method, page.quality_report["decision"])
    print(page.ocr_text_path)
```

### 结构化切块

```python
from document_handling import ParserRouter, chunk_parsed_text

parsed = ParserRouter().parse(
    file_path="/path/to/file.pdf",
    file_name="file.pdf",
    document_id="demo_doc_001",
)

chunks = []
next_index = 0
for page in parsed.pages:
    page_chunks = chunk_parsed_text(
        page.text,
        parser_method=page.parser_method,
        page_no=page.page_no,
        quality_score=float(page.quality_report.get("quality_score") or 0),
        source_artifact_path=page.source_artifact_path,
        start_index=next_index,
    )
    chunks.extend(page_chunks)
    next_index += len(page_chunks)

print(len(chunks))
```

### 命令行示例

```bash
cd /root/sakura/work/document_handling
PYTHONPATH=. python examples/parse_file.py /path/to/file.pdf --document-id demo_doc --chunks
```

## 质量门控

`document_quality.py` 会输出 deterministic quality report：

```json
{
  "text_layer_chars": 0,
  "ocr_chars": 1234,
  "ocr_to_text_ratio": null,
  "spotting_box_count": 42,
  "generated_phrase_flags": [],
  "quality_score": 100.0,
  "decision": "accept",
  "reasons": [],
  "parser_method": "mineru:hybrid:medium:auto"
}
```

默认会拦截：

- 空文本
- OCR 文本过短
- OCR 文本较长但没有 bbox
- OCR 与文本层长度比例异常
- 明显生成式补写短语，例如 `以下是`、`总结如下`、`建议您`

## Chunk 策略

`structured_chunker.py` 支持：

- Markdown 标题边界
- 法规/规章的 `章/节/条/款/项`
- 案例结构，如 `裁判要旨/基本案情/裁判理由/裁判结果`
- 目标 chunk 长度约 `300-800` 中文字符
- 默认 overlap `80` 字符

每个 chunk 会包含：

- `content`
- `content_hash`
- `chunk_index`
- `page_no`
- `section_title`
- `parser_method`
- `quality_score`
- `source_artifact_path`

## 与 RAG 入库衔接

推荐入库链路：

```text
upload original file
-> ParserRouter.parse()
-> quality gate
-> chunk_parsed_text()
-> embedding
-> vector index / sparse index
-> retrieval + rerank
```

解析模块不直接依赖数据库、Milvus、Redis 或 Celery。它只负责输出可检索文本、Markdown 和证据链。调用方可以根据 `ParsedPage.quality_report["decision"]` 决定是否入库。

## 常用环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DOCUMENT_STORAGE_ROOT` | `./storage` | 证据链输出根目录 |
| `LOCAL_TEXT_MIN_CHARS` | `20` | 判定文本层有效的最小字符数 |
| `LOCAL_OCR_BACKEND` | `mineru_hybrid_medium` | OCR 后端 |
| `LOCAL_OCR_DPI` | `200` | PDF 渲染 DPI |
| `LOCAL_OCR_MAX_PAGES` | `0` | OCR 最大页数，0 表示不限 |
| `PDF_IMAGE_OCR_ENABLED` | `true` | 是否对文本层 PDF 页面中的大块嵌入图片做 OCR |
| `PDF_IMAGE_OCR_MIN_AREA_RATIO` | `0.03` | 图片区域占页面面积达到该比例才 OCR |
| `PDF_IMAGE_OCR_MIN_WIDTH_PT` | `72` | 图片区域最小宽度，单位 PDF point |
| `PDF_IMAGE_OCR_MIN_HEIGHT_PT` | `72` | 图片区域最小高度，单位 PDF point |
| `PDF_IMAGE_OCR_MAX_REGIONS_PER_PAGE` | `4` | 每页最多 OCR 的图片区域数 |
| `MINERU_BIN` | 空 | MinerU CLI 路径 |
| `MINERU_MODEL_SOURCE` | `modelscope` | MinerU 模型源 |
| `MINERU_HYBRID_EFFORT` | `medium` | MinerU hybrid effort |
| `MINERU_PARSE_METHOD` | `auto` | MinerU parse method |
| `MINERU_LANG` | `ch` | MinerU 语言 |
| `MINERU_TIMEOUT` | `1800` | MinerU 单次解析超时时间 |

## PaddleOCR-VL 后备

模块仍保留 PaddleOCR-VL 后备逻辑，但默认不启用。只有显式设置：

```bash
export LOCAL_OCR_BACKEND=paddleocr_vl
```

才会尝试使用 PaddleOCR-VL。当前推荐默认路线是 MinerU hybrid medium。

## 注意事项

- MinerU hybrid medium 首次运行会下载模型，耗时较长。
- CPU 可以运行，但生产环境建议配置 GPU/vLLM 或 MinerU 推荐推理环境。
- 对 born-digital PDF，不建议强制 OCR；文本层更稳定。
- 对扫描 PDF，`ocr.md` 应作为 chunk 输入，而不是只使用纯文本。
- 对质量门控 `review_required` 的页面，应进入人工复核后再入库。
