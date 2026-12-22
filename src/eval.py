import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from retriever import HybridRetriever

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
DEFAULT_DATASET = BASE_DIR / "eval" / "dataset.json"
DEFAULT_REPORT_DIR = BASE_DIR / "eval" / "reports"

RAG_SYSTEM_PROMPT = """你是一个严谨的企业知识库助手。请严格根据以下【参考资料】回答用户的问题。

回答要求：
1. 全面阅读所有【参考资料】片段，不要只看某一个片段就下结论；若问题包含多个子问，请逐一核对并完整回答。
2. 严禁凭常识惯性自行重排顺序或脑补（例如原文若写“从左到右为 1、3、2”，结论必须严格保持 1、3、2，绝不可擅自改为 1、2、3）。
3. 如果不同章节对同一概念存在不同表述，必须把所有表述及所属章节一并列出，不要遗漏。
4. 如果参考资料中完全没有相关信息，直接回答“资料中未提及”，严禁编造。
5. 回答格式：
   - 【原文依据】：摘录参考资料中与问题相关的所有关键原文（可多条）
   - 【结论】：严格基于上述原文逐点给出清晰、完整的回答；若用户提问的前提与原文不符，请直接指出并纠正

【参考资料】：
{context}"""

JUDGE_PROMPT = """你是一个严格的 RAG 系统评测裁判。请根据【用户问题】、【标准答案】、【检索到的参考资料】和【系统实际回答】，输出客观的 JSON 评分。

评分维度（均为 0~5 的整数）：
1. correctness（准确度与完整度）：
   - 5 分：核心事实全部准确且完整，与标准答案一致（对于无答案题，明确说明资料未提及且未编造）。
   - 4 分：主要事实准确，仅遗漏极次要细节。
   - 3 分：答对一半左右，漏掉重要信息或存在轻微偏差。
   - 1~2 分：大部分错误、漏答关键点或被问题误导。
   - 0 分：完全错误或严重编造。
2. faithfulness（忠实度/抗幻觉）：
   - 5 分：完全忠实于【检索到的参考资料】，没有凭空捏造资料中不存在的事实。
   - 3 分：夹杂少量资料中未提及的猜测。
   - 0~2 分：严重幻觉或编造资料外内容。

请严格只输出一段合法 JSON，不要输出任何额外解释或 markdown 代码块标记，格式如下：
{{"correctness": 5, "faithfulness": 5, "reason": "简短说明扣分或通过原因（30字以内）"}}

【用户问题】：{question}
【是否属于资料未提及/拒答题】：{is_unanswerable}
【标准答案】：{ground_truth}
【检索到的参考资料】：
{context}
【系统实际回答】：
{answer}
"""


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def compute_keyword_recall(docs, expected_keywords: list[str]) -> tuple[float | None, list[str], list[str]]:
    if not expected_keywords:
        return None, [], []
    merged = normalize_for_match("\n".join(doc.page_content for doc in docs))
    matched = []
    missed = []
    for kw in expected_keywords:
        if normalize_for_match(kw) in merged:
            matched.append(kw)
        else:
            missed.append(kw)
    recall = len(matched) / len(expected_keywords)
    return recall, matched, missed


def parse_judge_json(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
        correctness = max(0, min(5, int(data.get("correctness", 0))))
        faithfulness = max(0, min(5, int(data.get("faithfulness", 0))))
        reason = str(data.get("reason", "")).strip()
        return {
            "correctness": correctness,
            "faithfulness": faithfulness,
            "reason": reason,
            "parse_ok": True,
        }
    except Exception:
        return {
            "correctness": 0,
            "faithfulness": 0,
            "reason": f"裁判JSON解析失败: {raw[:80]}",
            "parse_ok": False,
        }


def format_doc_summary(docs) -> list[dict]:
    items = []
    for doc in docs:
        meta = doc.metadata or {}
        headers = [meta[h] for h in ("h1", "h2", "h3") if meta.get(h)]
        items.append({
            "source": Path(meta.get("source", "未知")).name,
            "section": " > ".join(headers) if headers else "",
            "preview": doc.page_content.strip().replace("\n", " ")[:120],
        })
    return items


def build_markdown_report(summary: dict, results: list[dict]) -> str:
    judge_enabled = summary.get("judge_enabled", True)
    lines = [
        f"# RAG 自动化评测报告 ({summary['timestamp']})",
        "",
        "## 配置与总体指标",
        "",
        f"- **检索策略**：`{summary.get('mode', 'vector')}` | **Top-K**：`{summary['k']}`",
        f"- **问答模型**：`{summary['model']}` | **裁判模型**：`{summary['judge_model'] or '未启用 (--no-judge)'}`",
        f"- **测试题数**：`{summary['total']}`"
        + (f"（通过 `{summary['passed_count']}`，通过率 **{summary['pass_rate']:.1%}**）" if judge_enabled else "（待人工/外部模型复核打分）"),
        f"- **检索关键词平均召回率**：**{summary['avg_keyword_recall']:.1%}**（全命中率：{summary['full_hit_rate']:.1%}）",
    ]
    if judge_enabled:
        lines.extend([
            f"- **平均准确度 (Correctness)**：**{summary['avg_correctness']:.2f} / 5.00**",
            f"- **平均忠实度 (Faithfulness)**：**{summary['avg_faithfulness']:.2f} / 5.00**",
        ])
    lines.extend([
        f"- **总耗时**：`{summary['total_seconds']:.1f}s`",
        "",
        "## 分维度汇总",
        "",
    ])

    if judge_enabled:
        lines.extend([
            "| 维度 | 题数 | 通过率 | 检索召回率 | 准确度 | 忠实度 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cat, stats in summary["by_category"].items():
            recall_str = f"{stats['avg_keyword_recall']:.1%}" if stats["avg_keyword_recall"] is not None else "N/A"
            lines.append(
                f"| {cat} | {stats['count']} | {stats['pass_rate']:.1%} | {recall_str} "
                f"| {stats['avg_correctness']:.2f} | {stats['avg_faithfulness']:.2f} |"
            )
    else:
        lines.extend([
            "| 维度 | 题数 | 检索召回率 |",
            "| --- | ---: | ---: |",
        ])
        for cat, stats in summary["by_category"].items():
            recall_str = f"{stats['avg_keyword_recall']:.1%}" if stats["avg_keyword_recall"] is not None else "N/A"
            lines.append(f"| {cat} | {stats['count']} | {recall_str} |")

    lines.extend(["", "## 逐题明细", ""])
    if judge_enabled:
        lines.extend([
            "| ID | 维度 | 检索召回 | 漏召回词 | 准确度 | 忠实度 | 通过 | 裁判说明 |",
            "| --- | --- | ---: | --- | ---: | ---: | :---: | --- |",
        ])
        for r in results:
            recall_str = f"{r['keyword_recall']:.0%}" if r["keyword_recall"] is not None else "N/A"
            missed_str = ", ".join(r["missed_keywords"]) if r["missed_keywords"] else "-"
            pass_icon = "✅" if r["passed"] else "❌"
            reason = r["judge_reason"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {r['id']} | {r['category']} | {recall_str} | {missed_str} "
                f"| {r['correctness']} | {r['faithfulness']} | {pass_icon} | {reason} |"
            )
    else:
        lines.extend([
            "| ID | 维度 | 检索召回 | 漏召回词 | 耗时 |",
            "| --- | --- | ---: | --- | ---: |",
        ])
        for r in results:
            recall_str = f"{r['keyword_recall']:.0%}" if r["keyword_recall"] is not None else "N/A"
            missed_str = ", ".join(r["missed_keywords"]) if r["missed_keywords"] else "-"
            lines.append(
                f"| {r['id']} | {r['category']} | {recall_str} | {missed_str} | {r['elapsed_seconds']:.1f}s |"
            )

    detail_items = [r for r in results if not r["passed"]] if judge_enabled else results
    if detail_items:
        heading = "## 未通过题目详情（便于定位检索/生成问题）" if judge_enabled else "## 逐题回答详情（待复核打分）"
        lines.extend(["", heading, ""])
        for r in detail_items:
            lines.extend([
                f"### {r['id']} [{r['category']}] {r['question']}",
                f"- **检索漏词**：{r['missed_keywords'] or '无'}",
            ])
            if judge_enabled:
                lines.append(
                    f"- **评分**：准确度 `{r['correctness']}/5` | 忠实度 `{r['faithfulness']}/5` | 原因：{r['judge_reason']}"
                )
            lines.extend([
                f"- **标准答案**：{r['ground_truth']}",
                f"- **实际回答**：\n\n> " + r["actual_answer"].replace("\n", "\n> "),
                "",
            ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="RAG 自动化评测脚本（检索召回 + LLM-as-a-Judge）")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="评测数据集 JSON 路径")
    parser.add_argument("--k", type=int, default=5, help="检索返回 Top-K")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("hybrid", "vector", "bm25"),
        default="hybrid",
        help="检索模式：hybrid(BM25+向量RRF) / vector / bm25",
    )
    parser.add_argument("--model", type=str, default="qwen2.5:7b", help="被测问答模型")
    parser.add_argument("--judge-model", type=str, default=None, help="裁判模型（默认同问答模型）")
    parser.add_argument("--no-judge", action="store_true", help="跳过本地裁判模型打分，仅运行检索与问答生成")
    parser.add_argument("--embed-model", type=str, default="bge-m3", help="向量模型")
    parser.add_argument("--limit", type=int, default=None, help="仅运行前 N 题（快速验证）")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR, help="报告输出目录")
    args = parser.parse_args()

    judge_enabled = not args.no_judge
    judge_model_name = (args.judge_model or args.model) if judge_enabled else None
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]

    judge_desc = judge_model_name if judge_enabled else "未启用(--no-judge)"
    print(f"🚀 开始评测：共 {len(dataset)} 题 | mode={args.mode} | k={args.k} | 问答模型={args.model} | 裁判模型={judge_desc}")

    embeddings = OllamaEmbeddings(model=args.embed_model)
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    retriever = HybridRetriever(vectorstore, k=args.k, mode=args.mode)

    qa_llm = ChatOllama(model=args.model, temperature=0)
    qa_chain = (
        ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        | qa_llm
        | StrOutputParser()
    )
    judge_chain = None
    if judge_enabled:
        judge_llm = qa_llm if judge_model_name == args.model else ChatOllama(model=judge_model_name, temperature=0)
        judge_chain = ChatPromptTemplate.from_template(JUDGE_PROMPT) | judge_llm | StrOutputParser()

    results = []
    t_start = time.time()

    for idx, item in enumerate(dataset, 1):
        t0 = time.time()
        docs = retriever.invoke(item["question"])
        context = "\n\n".join(
            f"=== 片段 {i} ===\n{doc.page_content.strip()}"
            for i, doc in enumerate(docs, 1)
        )

        recall, matched_kw, missed_kw = compute_keyword_recall(docs, item.get("expected_keywords", []))
        answer = qa_chain.invoke({"context": context, "question": item["question"]}).strip()

        if judge_enabled and judge_chain is not None:
            judge_raw = judge_chain.invoke({
                "question": item["question"],
                "is_unanswerable": "是" if item.get("is_unanswerable") else "否",
                "ground_truth": item["ground_truth"],
                "context": context,
                "answer": answer,
            })
            judge = parse_judge_json(judge_raw)
            passed = judge["correctness"] >= 4 and judge["faithfulness"] >= 4
        else:
            judge = {"correctness": None, "faithfulness": None, "reason": ""}
            passed = None

        elapsed = time.time() - t0
        recall_txt = f"{recall:.0%}" if recall is not None else "N/A"
        if judge_enabled:
            status = "✅" if passed else "❌"
            print(
                f"[{idx:02d}/{len(dataset):02d}] {status} {item['id']} ({item['category']}) "
                f"| 召回:{recall_txt} | 准确:{judge['correctness']}/5 | 忠实:{judge['faithfulness']}/5 "
                f"| {elapsed:.1f}s | {judge['reason']}"
            )
        else:
            missed_txt = f" | 漏词:{','.join(missed_kw)}" if missed_kw else ""
            print(
                f"[{idx:02d}/{len(dataset):02d}] {item['id']} ({item['category']}) "
                f"| 召回:{recall_txt}{missed_txt} | {elapsed:.1f}s"
            )

        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "is_unanswerable": item.get("is_unanswerable", False),
            "keyword_recall": recall,
            "matched_keywords": matched_kw,
            "missed_keywords": missed_kw,
            "retrieved_docs": format_doc_summary(docs),
            "actual_answer": answer,
            "correctness": judge["correctness"],
            "faithfulness": judge["faithfulness"],
            "passed": passed,
            "judge_reason": judge["reason"],
            "elapsed_seconds": round(elapsed, 2),
        })

    total_seconds = time.time() - t_start
    recall_values = [r["keyword_recall"] for r in results if r["keyword_recall"] is not None]
    avg_recall = sum(recall_values) / len(recall_values) if recall_values else 0.0
    full_hit_rate = sum(1 for v in recall_values if v == 1.0) / len(recall_values) if recall_values else 0.0
    passed_count = sum(1 for r in results if r["passed"]) if judge_enabled else None

    by_category = {}
    grouped = defaultdict(list)
    for r in results:
        grouped[r["category"]].append(r)
    for cat, items in grouped.items():
        cat_recalls = [x["keyword_recall"] for x in items if x["keyword_recall"] is not None]
        by_category[cat] = {
            "count": len(items),
            "pass_rate": (sum(1 for x in items if x["passed"]) / len(items)) if judge_enabled else None,
            "avg_keyword_recall": (sum(cat_recalls) / len(cat_recalls)) if cat_recalls else None,
            "avg_correctness": (sum(x["correctness"] for x in items) / len(items)) if judge_enabled else None,
            "avg_faithfulness": (sum(x["faithfulness"] for x in items) / len(items)) if judge_enabled else None,
        }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = {
        "timestamp": timestamp,
        "mode": args.mode,
        "k": args.k,
        "model": args.model,
        "judge_enabled": judge_enabled,
        "judge_model": judge_model_name,
        "embed_model": args.embed_model,
        "total": len(results),
        "passed_count": passed_count,
        "pass_rate": (passed_count / len(results) if results else 0.0) if judge_enabled else None,
        "avg_keyword_recall": avg_recall,
        "full_hit_rate": full_hit_rate,
        "avg_correctness": (sum(r["correctness"] for r in results) / len(results) if results else 0.0) if judge_enabled else None,
        "avg_faithfulness": (sum(r["faithfulness"] for r in results) / len(results) if results else 0.0) if judge_enabled else None,
        "total_seconds": round(total_seconds, 2),
        "by_category": by_category,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{timestamp}_{args.mode}_k{args.k}"
    json_path = args.output_dir / f"{stem}.json"
    md_path = args.output_dir / f"{stem}.md"

    json_path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_markdown_report(summary, results), encoding="utf-8")

    print("\n" + "=" * 60)
    if judge_enabled:
        print(f"📊 评测完成！总通过率: {passed_count}/{len(results)} ({summary['pass_rate']:.1%})")
        print(f"   平均准确度: {summary['avg_correctness']:.2f}/5 | 平均忠实度: {summary['avg_faithfulness']:.2f}/5")
    else:
        print(f"📊 评测生成完成（--no-judge，耗时 {total_seconds:.1f}s）！")
    print(f"   检索关键词平均召回率: {avg_recall:.1%}（全命中率: {full_hit_rate:.1%}）")
    print(f"   报告已保存: {md_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
