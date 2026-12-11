from pathlib import Path
from operator import itemgetter  # ⭐ 新增：用于从字典中提取指定字段
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # ⭐ 新增
from langchain_core.messages import HumanMessage, AIMessage  # ⭐ 新增
from langchain_core.output_parsers import StrOutputParser

# 1. 定义向量库路径与记忆轮数
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
MAX_HISTORY_TURNS = 3  # ⭐ 保留最近 3 轮对话

def format_docs(docs):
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
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)

    # 3. ⭐ 改为 from_messages，插入历史对话占位符
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个严谨的企业知识库助手。请严格根据以下【参考资料】回答用户的问题。
如果参考资料中没有相关信息，请直接回答“资料中未提及”，严禁自己编造。

【参考资料】：
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),  # ⭐ 历史记录插槽
        ("human", "{question}")
    ])

    # 4. ⭐ 改造 RAG 链：输入从纯字符串改为字典 {"question": ..., "chat_history": ...}
    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question"),
            "chat_history": itemgetter("chat_history"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    chat_history = []  # ⭐ 初始化记忆列表

    print("🤖 本地知识库助手已启动（已开启 3 轮记忆 + 流式输出，输入 exit 退出）")
    while True:
        query = input("\n请输入问题: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue

        print("💡 回答:\n", end="", flush=True)  # ⭐ 先打印前缀，不换行
        full_answer = ""  # ⭐ 用来攒完整回答，方便后面存进记忆

        # ⭐ 1. invoke 改成 stream
        for chunk in rag_chain.stream({
            "question": query,
            "chat_history": chat_history
        }):
            print(chunk, end="", flush=True)  # ⭐ 2. 逐字打印，flush=True 防止缓冲卡顿
            full_answer += chunk              # ⭐ 3. 拼接完整回答

        print()  # ⭐ 流式输出结束后补一个换行

        # ⭐ 4. 把拼好的 full_answer 存进历史记忆
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=full_answer))
        chat_history = chat_history[-(MAX_HISTORY_TURNS * 2):]

if __name__ == "__main__":
    main()