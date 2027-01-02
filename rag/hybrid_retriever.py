import re
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langsmith import traceable
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def rrf(rankings, k=10):
    """Merge ranked chunk lists. A chunk scores higher the closer to the top it sits in any list."""
    scores, chunks = {}, {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking):
            cid = chunk.metadata["chunk_id"]
            chunks[cid] = chunk
            scores[cid] = scores.get(cid, 0) + 1 / (k + rank + 1)
    return [chunks[cid] for cid in sorted(scores, key=scores.get, reverse=True)]


class HybridRetriever:
    """FAISS for meaning, BM25 for exact terms. The FAISS docstore is the single
    source of chunks, so both indexes always cover the same collection."""

    def __init__(self, embeddings, index_dir="faiss_db", reranker=None):
        self.embeddings = embeddings
        self.dir = Path(index_dir)
        self.reranker = reranker  # optional callable: (query, chunks) -> chunks
        self.store = None
        self.chunks = {}
        self.bm25 = None
        if (self.dir / "index.faiss").exists():
            # safe here: we only load index files this app wrote itself
            self.store = FAISS.load_local(str(self.dir), embeddings, allow_dangerous_deserialization=True)
            self._refresh()

    def add(self, doc_id, chunks):
        """Index a document's chunks, replacing anything stored earlier under the same doc_id."""
        self.remove(doc_id)
        ids = [c.metadata["chunk_id"] for c in chunks]
        if self.store is None:
            self.store = FAISS.from_documents(chunks, self.embeddings, ids=ids)
        else:
            self.store.add_documents(chunks, ids=ids)
        self.store.save_local(str(self.dir))
        self._refresh()

    def remove(self, doc_id):
        stale = [cid for cid, c in self.chunks.items() if c.metadata["doc_id"] == doc_id]
        if stale:
            self.store.delete(stale)
            self.store.save_local(str(self.dir))
            self._refresh()

    def _refresh(self):
        self.chunks = {i: self.store.docstore.search(i) for i in self.store.index_to_docstore_id.values()}
        corpus = [tokenize(c.page_content) for c in self.chunks.values()]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def semantic(self, query, k):
        return self.store.similarity_search(query, k=k) if self.store else []

    def keyword(self, query, k):
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ids = list(self.chunks)
        best = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[ids[i]] for i in best if scores[i] > 0]

    @traceable(name="hybrid_search", run_type="retriever")
    def search(self, query, k=5, pool=30, expand_pages=1):
        """Top-k hybrid seeds plus chunks from neighbouring pages.

        Slide/PDF answers often sit next to the best-matching page, so the
        returned context is larger than k chunks. Callers that need exactly
        k chunks should pass expand_pages=0.
        """
        fused = rrf([self.semantic(query, pool), self.keyword(query, pool)])
        for chunk in fused:  # drop scores left over from an earlier query
            chunk.metadata.pop("rerank_score", None)
        if self.reranker:
            # A reranker may return scores (blended 50/50 with the RRF rank,
            # which beat either signal alone) or a reordered chunk list.
            head, tail = fused[:15], fused[15:]  # reranking more adds latency, not recall
            result = self.reranker(query, head)
            if result and isinstance(result[0], (int, float)):
                for chunk, score in zip(head, result):
                    chunk.metadata["rerank_score"] = float(score)
                lo, hi = min(result), max(result)
                blended = [0.5 * (s - lo) / (hi - lo + 1e-9) + 0.5 / (rank + 1)
                           for rank, s in enumerate(result)]
                fused = [c for _, c in sorted(zip(blended, head), key=lambda x: x[0], reverse=True)] + tail
            else:
                fused = result + tail
        seeds = fused[:k]
        if not expand_pages:
            return seeds
        wanted = {(c.metadata["doc_id"], c.metadata["page"] + d)
                  for c in seeds for d in range(-expand_pages, expand_pages + 1)}
        seed_ids = {c.metadata["chunk_id"] for c in seeds}
        neighbours = [c for c in self.chunks.values()
                      if (c.metadata["doc_id"], c.metadata["page"]) in wanted
                      and c.metadata["chunk_id"] not in seed_ids]
        neighbours.sort(key=lambda c: (c.metadata["page"], c.metadata["chunk_id"]))
        for chunk in neighbours:
            chunk.metadata.pop("rerank_score", None)
        return seeds + neighbours
