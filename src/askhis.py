from pathlib import Path
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  
from langchain_core.messages import HumanMessage, AIMessage  
from langchain_core.output_parsers import StrOutputParser
from retriever import HybridRetriever

# 1. 定义向量库路径与记忆轮数
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
MAX_HISTORY_TURNS = 3  # ⭐ 保留最近 3 轮对话

def format_docs(docs):
    print("\n--- [底层检索到的参考片段] ---")
    blocks = []
    for i, doc in enumerate(docs, 1):
        source = Path(doc.metadata.get("source", "未知")).name
        vec_r = doc.metadata.get("vec_rank")
        bm25_r = doc.metadata.get("bm25_rank")
        rank_tag = f" [vec:{vec_r or '-'} bm25:{bm25_r or '-'}]" if (vec_r or bm25_r) else ""
        print(f"[{i}] 来源: {source}{rank_tag} | 内容: {doc.page_content.strip()[:80]}...")
        blocks.append(f"=== 片段 {i} ===\n{doc.page_content.strip()}")
    print("------------------------------\n")
    return "\n\n".join(blocks)


REWRITE_PROMPT = ChatPromptTemplate.from_template("""你是一个检索词改写助手。请根据【对话历史】，把【最新问题】改写成一个独立、完整、不包含“它/他/她/前者/后者/这个”等模糊指代的检索问题。

改写规则：
1. 如果出现“前者”“后者”，必须先看用户上一轮提问中并列提到的两个对象（如“A和B”），确定“前者=A、后者=B”，再结合助手回答替换为对应的具体实体名称。
2. 只输出改写后的那一句问题，绝对不要回答问题，也不要加任何解释、引号或前缀。
3. 如果最新问题已经独立完整，或与历史无关，请原样输出。

示例：
【对话历史】
用户: 张三和李四各自负责什么系统？
助手: 张三负责「天枢系统」和「瑶光系统」。李四负责「风行系统」。
【最新问题】
后者的上线时间是什么时候？
改写结果: 风行系统的上线时间是什么时候？

---
【对话历史】
{history_text}
【最新问题】
{question}
改写结果:""")


def format_history(chat_history):
    lines = []
    for msg in chat_history:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def rewrite_query(question: str, chat_history, rewrite_chain) -> str:
    """结合对话历史生成检索问题，首轮直接使用原问题。"""
    if not chat_history:
        return question

    rewritten = rewrite_chain.invoke({
        "history_text": format_history(chat_history),
        "question": question,
    }).strip()
    print(f"\n🔍 [Query 改写]: {question} -> {rewritten}")
    return rewritten


def main():
    # 2. 连接本地向量库与大模型
    embeddings = OllamaEmbeddings(model="bge-m3")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )
    retriever = HybridRetriever(vectorstore, k=5, mode="hybrid")
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)

    rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()

    # 3. ⭐ 改为 from_messages，插入历史对话占位符
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个严谨的企业知识库助手。请严格根据以下【参考资料】回答用户的问题。

回答要求：
1. 全面阅读所有【参考资料】片段，不要只看某一个片段就下结论；若问题包含多个子问，请逐一核对并完整回答。
2. 严禁凭常识惯性自行重排顺序或脑补（例如原文若写“从左到右为 1、3、2”，结论必须严格保持 1、3、2，绝不可擅自改为 1、2、3）。
3. 如果不同章节对同一概念存在不同表述，必须把所有表述及所属章节一并列出，不要遗漏。
4. 如果参考资料中完全没有相关信息，直接回答“资料中未提及”，严禁编造。
5. 回答格式：
   - 【原文依据】：摘录参考资料中与问题相关的所有关键原文（可多条）
   - 【结论】：严格基于上述原文逐点给出清晰、完整的回答；若用户提问的前提与原文不符，请直接指出并纠正

【参考资料】：
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),  # ⭐ 历史记录插槽
        ("human", "{question}")
    ])

    rag_chain = prompt | llm | StrOutputParser()

    chat_history = []  # ⭐ 初始化记忆列表

    print("🤖 本地知识库助手已启动（已开启 3 轮记忆 + 流式输出，输入 exit 退出）")
    while True:
        query = input("\n请输入问题: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue
        # 改写后的问题只用于检索，回答时保留用户原话。
        search_query = rewrite_query(query, chat_history, rewrite_chain)
        docs = retriever.invoke(search_query)
        context = format_docs(docs)

        print("💡 回答:\n", end="", flush=True)
        full_answer = ""
        for chunk in rag_chain.stream({
            "context": context,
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
    