from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. 定义路径
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"
CHROMA_DIR = BASE_DIR / "data" / "chroma"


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
    return txt_docs, md_docs


def split_documents(txt_docs, md_docs):
    # Markdown 先按标题层级切分，保留章节结构与标题语义
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )

    md_sections = []
    for doc in md_docs:
        for section in md_splitter.split_text(doc.page_content):
            section.metadata = {**doc.metadata, **section.metadata}
            md_sections.append(section)

    # 统一按字数二次切分，避免单个章节过长
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,      # 每个片段约 300 字
        chunk_overlap=50,    # 相邻片段重叠 50 字，防止上下文被切断
    )
    return text_splitter.split_documents(txt_docs + md_sections)


def main():
    print("1. 正在加载文档...")
    txt_docs, md_docs = load_documents(DOCS_DIR)
    total_docs = len(txt_docs) + len(md_docs)
    print(f"   共加载了 {total_docs} 份文档（.txt: {len(txt_docs)}，.md: {len(md_docs)}）。")
    if total_docs == 0:
        print("⚠️ 未找到任何 .txt 或 .md 文档，已退出。")
        return

    print("2. 正在切分文本块 (Chunking)...")
    splits = split_documents(txt_docs, md_docs)
    print(f"   文档被切分成了 {len(splits)} 个片段。")

    print("3. 正在向量化并写入本地 Chroma 数据库...")
    embeddings = OllamaEmbeddings(model="bge-m3")

    # 创建并持久化向量库
    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"✅ 入库完成！向量索引已保存至: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
