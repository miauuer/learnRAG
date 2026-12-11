from pathlib import Path
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. 定义向量库路径
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"

def format_docs(docs):
    # 把检索到的片段拼接成一段上下文，顺便打印出来让你看清底层检索到了什么
    print("\n--- [底层检索到的参考片段] ---")
    for i, doc in enumerate(docs, 1):
        source = Path(doc.metadata.get("source", "未知")).name
        print(f"[{i}] 来源: {source} | 内容: {doc.page_content.strip()[:60]}...")
    print("------------------------------\n")
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    # 2. 连接本地向量库与大模型
    embeddings = OllamaEmbeddings(model="bge-m3")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )
    # 每次检索最相关的 3 个片段
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)

    # 3. 编写防幻觉提示词模板
    prompt = ChatPromptTemplate.from_template("""你是一个严谨的企业知识库助手。请严格根据以下【参考资料】回答用户的问题。
如果参考资料中没有相关信息，请直接回答“资料中未提及”，严禁自己编造。

【参考资料】：
{context}

用户问题：{question}
""")

    # 4. 组装 RAG 处理链 (LCEL 语法)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("🤖 本地知识库助手已启动（输入 exit 退出）")
    while True:
        query = input("\n请输入问题: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue
        
        answer = rag_chain.invoke(query)
        print(f"💡 回答:\n{answer}")

if __name__ == "__main__":
    main()
    