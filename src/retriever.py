import math
import re
from collections import Counter

from langchain_chroma import Chroma
from langchain_core.documents import Document

_EN_NUM_RE = re.compile(r"[a-zA-Z0-9_]+")
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_mixed(text: str) -> list[str]:
    """中英文混合分词：保留英文/数字/代码标识符，并对中文提取单字与双字词（2-gram）。"""
    tokens: list[str] = []

    for m in _EN_NUM_RE.findall(text):
        lower = m.lower()
        tokens.append(lower)
        if "_" in lower:
            tokens.extend(part for part in lower.split("_") if part)

    for run in _ZH_RUN_RE.findall(text):
        tokens.extend(list(run))
        if len(run) >= 2:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))

    return tokens


class BM25Index:
    """轻量级纯 Python BM25Okapi 索引，直接从 Chroma 已有切片构建，零额外依赖。"""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for doc in docs:
            toks = tokenize_mixed(doc.page_content)
            freq = Counter(toks)
            self.doc_freqs.append(freq)
            self.doc_lens.append(len(toks))
            for term in freq:
                self.df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0

    def search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        if not self.docs:
            return []

        q_tokens = tokenize_mixed(query)
        if not q_tokens:
            return []

        scores: list[tuple[int, float]] = []
        for idx, freq in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0) / denom)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.docs[idx], sc) for idx, sc in scores[:k]]


class HybridRetriever:
    """BM25 关键词检索 + Chroma 向量检索，采用 RRF（Reciprocal Rank Fusion）融合排序。"""

    def __init__(
        self,
        vectorstore: Chroma,
        k: int = 5,
        mode: str = "hybrid",
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
    ):
        self.vectorstore = vectorstore
        self.k = k
        self.mode = mode
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self._bm25 = self._build_bm25(vectorstore) if mode in ("hybrid", "bm25") else None

    @staticmethod
    def _build_bm25(vectorstore: Chroma) -> BM25Index:
        raw = vectorstore.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        texts = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        docs = []
        for doc_id, text, meta in zip(ids, texts, metas):
            m = dict(meta or {})
            m["_chunk_id"] = doc_id
            docs.append(Document(page_content=text, metadata=m))
        return BM25Index(docs)

    @staticmethod
    def _doc_key(doc: Document) -> str:
        source = doc.metadata.get("source", "")
        return f"{source}::{doc.page_content}"

    def invoke(self, query: str) -> list[Document]:
        if self.mode == "vector":
            return self.vectorstore.similarity_search(query, k=self.k)

        if self.mode == "bm25":
            assert self._bm25 is not None
            return [doc for doc, _ in self._bm25.search(query, k=self.k)]

        # hybrid: 分别做粗召回，再使用 RRF 融合
        candidate_k = max(self.k * 2, 10)
        vec_docs = self.vectorstore.similarity_search(query, k=candidate_k)
        assert self._bm25 is not None
        bm25_hits = self._bm25.search(query, k=candidate_k)

        fused_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        rank_info: dict[str, dict[str, int | None]] = {}

        for rank, doc in enumerate(vec_docs, 1):
            key = self._doc_key(doc)
            doc_map[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + self.vector_weight / (self.rrf_k + rank)
            rank_info.setdefault(key, {"vec_rank": None, "bm25_rank": None})["vec_rank"] = rank

        for rank, (doc, _) in enumerate(bm25_hits, 1):
            key = self._doc_key(doc)
            if key not in doc_map:
                doc_map[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + self.bm25_weight / (self.rrf_k + rank)
            rank_info.setdefault(key, {"vec_rank": None, "bm25_rank": None})["bm25_rank"] = rank

        ranked_keys = sorted(fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True)
        results: list[Document] = []
        for key in ranked_keys[: self.k]:
            doc = doc_map[key]
            meta = dict(doc.metadata or {})
            meta["rrf_score"] = round(fused_scores[key], 5)
            meta["vec_rank"] = rank_info[key]["vec_rank"]
            meta["bm25_rank"] = rank_info[key]["bm25_rank"]
            results.append(Document(page_content=doc.page_content, metadata=meta))
        return results
