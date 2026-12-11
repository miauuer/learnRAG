from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. 定义路径
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

def main():
    print("1. 正在加载文档...")
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    docs = loader.load()
    print(f"   共加载了 {len(docs)} 份文档。")

    print("2. 正在切分文本块 (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,      # 每个片段约 300 字
        chunk_overlap=50,    # 相邻片段重叠 50 字，防止上下文被切断
    )
    splits = text_splitter.split_documents(docs)
    print(f"   文档被切分成了 {len(splits)} 个片段。")

    print("3. 正在向量化并写入本地 Chroma 数据库...")
    embeddings = OllamaEmbeddings(model="bge-m3")
    
    # 创建并持久化向量库
    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    print(f"✅ 入库完成！向量索引已保存至: {CHROMA_DIR}")

if __name__ == "__main__":
    main()
    