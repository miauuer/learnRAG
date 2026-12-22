from pathlib import Path
from operator import itemgetter  # ⭐ 新增：用于从字典中提取指定字段
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # ⭐ 新增
from langchain_core.messages import HumanMessage, AIMessage  # ⭐ 新增
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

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

    def format_history(chat_history):
        lines = []
        for msg in chat_history:
            role = "用户" if isinstance(msg, HumanMessage) else "助手"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    # 2.5 ⭐ 结合历史对话改写检索词（首轮直接跳过，避免多余调用）
    rewrite_prompt = ChatPromptTemplate.from_template("""你是一个检索词改写助手。请根据【对话历史】，把【最新问题】改写成一个独立、完整、不包含“它/他/她/前者/后者/这个”等模糊指代的检索问题。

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
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()

    def contextualize_query(inputs):
        if not inputs["chat_history"]:
            return inputs["question"]
        rewritten = rewrite_chain.invoke({
            "history_text": format_history(inputs["chat_history"]),
            "question": inputs["question"],
        }).strip()
        print(f"\n🔍 [Query 改写]: {inputs['question']} -> {rewritten}")
        return rewritten

    # 3. ⭐ 改为 from_messages，插入历史对话占位符
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个严谨的企业知识库助手。请严格根据以下【参考资料】回答用户的问题。

回答要求：
1. 如果参考资料中没有相关信息，直接回答“资料中未提及”，严禁编造。
2. 回答前先逐字核对参考资料中的关键原文（尤其是顺序、数字、编号对应关系和是非判断），不要被用户提问中的预设或常识惯性带偏。
3. 回答格式：
   - 【原文依据】：摘录参考资料中与问题直接相关的 1~2 句关键原文
   - 【结论】：严格基于上述原文给出清晰回答；若用户问题中的前提或顺序与原文不符，请直接指出并纠正

【参考资料】：
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),  # ⭐ 历史记录插槽
        ("human", "{question}")
    ])

    # 4. ⭐ 改造 RAG 链：输入从纯字符串改为字典 {"question": ..., "chat_history": ...}
    rag_chain = (
        {
            "context": RunnableLambda(contextualize_query) | retriever | format_docs,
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