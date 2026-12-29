from evals.common import load


def score(search, rows, k):
    """A chunk counts as relevant when it comes from a page that holds the answer."""
    recall = precision = mrr = 0
    for row in rows:
        relevant = set(row["pages"])
        ranked = [c.metadata["page"] for c in search(row["question"], k)]
        hits = [page in relevant for page in ranked]
        recall += len(relevant & set(ranked)) / len(relevant)
        precision += sum(hits) / k
        mrr += 1 / (hits.index(True) + 1) if True in hits else 0
    n = len(rows)
    return {f"recall@{k}": recall / n, f"precision@{k}": precision / n, "mrr": mrr / n}


def score_expanded(retriever, rows, k=5, expand_pages=1):
    """Recall/hit-rate for seed+neighbour context, with its real size.

    This is not Recall@k: the returned context contains more than k chunks,
    so average chunks/pages/chars are reported alongside the recall.
    """
    recall = hit = chunks = pages = chars = 0
    for row in rows:
        context = retriever.search(row["question"], k=k, expand_pages=expand_pages)
        found = {c.metadata["page"] for c in context}
        recall += len(set(row["pages"]) & found) / len(row["pages"])
        hit += bool(set(row["pages"]) & found)
        chunks += len(context)
        pages += len(found)
        chars += sum(len(c.page_content) for c in context)
    n = len(rows)
    return {"expanded_recall": recall / n, "gold_page_hit_rate": hit / n,
            "avg_context_chunks": chunks / n, "avg_context_pages": pages / n,
            "avg_context_chars": chars / n}


def run(retriever, k=4):
    rows = load("qa")
    modes = {"vector": retriever.semantic, "keyword": retriever.keyword,
             "hybrid": lambda q, kk: retriever.search(q, kk, expand_pages=0)}
    return {**{name: score(search, rows, k) for name, search in modes.items()},
            "hybrid_expanded_k5_pm1": score_expanded(retriever, rows)}
