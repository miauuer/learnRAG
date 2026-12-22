import hashlib
import re
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. 定义路径与切分版本（修改切分/清洗策略时递增版本号，自动触发重建索引）
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
PIPELINE_VERSION = "v3_chunk300_ov60_header"

_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def compute_file_hash(file_path: Path) -> str:
    h = hashlib.sha256(file_path.read_bytes())
    h.update(PIPELINE_VERSION.encode("utf-8"))
    return h.hexdigest()


def clean_markdown(text: str) -> str:
    """清洗 Markdown 中的表格排版噪音、HTML 换行和图片链接，提升检索与小模型阅读质量。"""
    # 1. 统一换行符与不间断空格，去掉图片链接与转义下划线
    text = text.replace("\r\n", "\n").replace("\u00a0", " ")
    text = _IMAGE_MD_RE.sub("", text)
    text = text.replace(r"\_", "_")

    cleaned_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        # 2. 跳过 Markdown 表格分隔行（如 | --- | --- |）
        if _TABLE_SEP_RE.match(stripped):
            continue

        # 3. 清洗表格行，去掉多余空列并展开单元格内的 <br>
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            non_empty = [c for c in cells if c]
            if not non_empty:
                continue

            has_br = any(_BR_TAG_RE.search(c) for c in non_empty)
            if has_br:
                expanded = [_BR_TAG_RE.sub("\n", c) for c in non_empty]
                cleaned_lines.append("\n".join(expanded))
            else:
                cleaned_lines.append(" | ".join(non_empty))
            continue

        cleaned_lines.append(_BR_TAG_RE.sub("\n", line))

    # 4. 清理每行多余缩进与连续空行
    normalized = "\n".join(
        re.sub(r"^[ \t]+", "", l).rstrip() for l in "\n".join(cleaned_lines).split("\n")
    )
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def load_documents(docs_dir: Path):
    txt_loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    md_loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    txt_docs = txt_loader.load()
    md_docs = md_loader.load()

    for doc in txt_docs:
        doc.metadata["file_type"] = "txt"
        doc.metadata["file_hash"] = compute_file_hash(Path(doc.metadata["source"]))

    for doc in md_docs:
        doc.page_content = clean_markdown(doc.page_content)
        doc.metadata["file_type"] = "md"
        doc.metadata["file_hash"] = compute_file_hash(Path(doc.metadata["source"]))

    return txt_docs, md_docs


def inject_chunk_header(chunks):
    """在每个切片正文开头注入来源与章节路径，防止二次切分后丢失上下文归属。"""
    for chunk in chunks:
        meta = chunk.metadata or {}
        file_name = Path(meta.get("source", "未知文档")).name
        headers = [meta[h] for h in ("h1", "h2", "h3") if meta.get(h)]
        section_path = " > ".join(headers) if headers else "正文"
        prefix = f"[来源: {file_name} | 章节: {section_path}]\n"
        if not chunk.page_content.startswith("[来源:"):
            chunk.page_content = prefix + chunk.page_content.strip()
    return chunks


def split_single_document(doc):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,      # 小块建索引保证高召回，配合章节前缀与混合检索
        chunk_overlap=60,    # 相邻片段重叠 60 字，防止上下文被切断
    )

    if doc.metadata.get("file_type") == "md":
        # Markdown 先按标题层级切分，保留章节结构与标题语义
        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )
        sections = []
        for section in md_splitter.split_text(doc.page_content):
            section.metadata = {**doc.metadata, **section.metadata}
            sections.append(section)
        return inject_chunk_header(text_splitter.split_documents(sections))

    return inject_chunk_header(text_splitter.split_documents([doc]))


def get_existing_source_hashes(vectorstore: Chroma) -> dict[str, set]:
    """读取向量库中已有的 source -> {file_hash} 映射，用于增量去重。"""
    existing = vectorstore.get(include=["metadatas"])
    source_hashes: dict[str, set] = {}
    for meta in existing.get("metadatas") or []:
        if not meta:
            continue
        source = meta.get("source")
        if source:
            source_hashes.setdefault(source, set()).add(meta.get("file_hash"))
    return source_hashes


def main():
    print("1. 正在扫描并加载文档...")
    txt_docs, md_docs = load_documents(DOCS_DIR)
    all_docs = txt_docs + md_docs
    print(f"   共发现 {len(all_docs)} 份文档（.txt: {len(txt_docs)}，.md: {len(md_docs)}）。")

    print("2. 正在连接本地 Chroma 数据库并比对变更...")
    embeddings = OllamaEmbeddings(model="bge-m3")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    existing_hashes = get_existing_source_hashes(vectorstore)
    current_sources = {doc.metadata["source"] for doc in all_docs}

    # 清理磁盘上已删除文档的旧向量
    removed_sources = [s for s in existing_hashes if s not in current_sources]
    for old_source in removed_sources:
        vectorstore.delete(where={"source": old_source})

    updated_docs = 0
    skipped_docs = 0
    added_chunks = 0

    print("3. 正在执行增量切分与入库...")
    for doc in all_docs:
        source = doc.metadata["source"]
        file_hash = doc.metadata["file_hash"]
        file_name = Path(source).name

        # 哈希完全一致且无旧版无哈希残留片段，直接跳过
        if existing_hashes.get(source) == {file_hash}:
            skipped_docs += 1
            continue

        # 已存在但内容有变（或旧版入库无 file_hash），先删除旧片段再重新写入
        if source in existing_hashes:
            vectorstore.delete(where={"source": source})

        splits = split_single_document(doc)
        if not splits:
            continue

        chunk_ids = [
            hashlib.sha256(f"{source}::{i}".encode("utf-8")).hexdigest()[:24]
            for i in range(len(splits))
        ]
        vectorstore.add_documents(documents=splits, ids=chunk_ids)
        updated_docs += 1
        added_chunks += len(splits)
        print(f"   ✅ 已入库: {file_name}（{len(splits)} 个片段）")

    print(
        f"\n🎉 增量入库完成！新增/更新 {updated_docs} 份（{added_chunks} 个片段），"
        f"跳过未变更 {skipped_docs} 份，清理已删除 {len(removed_sources)} 份。"
    )
    print(f"   向量索引位置: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
