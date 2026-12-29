import re

ABSTAIN = "The documents don't establish an answer to this question."
MIN_EVIDENCE_SCORE = 0.5
_CITE = re.compile(r"\(([^,()]+),\s*p\.(\d+)\)")
_LABEL = re.compile(r"\[(\d+)\] \(([^,()]+), p\.(\d+)\)")


def format_context(hits):
    """Numbered passages; the bracket label is the exact citation to copy."""
    return "\n\n".join(
        f"[{i}] ({h.metadata['source']}, p.{h.metadata['page']})\n{h.page_content}"
        for i, h in enumerate(hits, 1))


def evidence_sufficient(hits):
    scores = [h.metadata["rerank_score"] for h in hits if "rerank_score" in h.metadata]
    return not scores or max(scores) >= MIN_EVIDENCE_SCORE


def sources_in(tool_text):
    """Ordered (source, page) pairs from format_context labels in tool output."""
    seen, out = set(), []
    for _, source, page in _LABEL.findall(tool_text):
        if (source, int(page)) not in seen:
            seen.add((source, int(page)))
            out.append((source, int(page)))
    return out


def finalize(answer, sources):
    """Strip citations to pages not retrieved; if none remain, attach the
    top retrieved sources so a grounded answer never ships uncited."""
    if not sources or "don't establish" in answer or "do not establish" in answer:
        return ABSTAIN if sources else answer
    valid = set(sources)
    answer = _CITE.sub(lambda m: m.group(0) if (m.group(1).strip(), int(m.group(2))) in valid else "", answer)
    answer = re.sub(r" {2,}", " ", answer).strip()
    if not _CITE.search(answer):
        answer += "\nSources: " + "; ".join(f"({s}, p.{p})" for s, p in sources[:2])
    return answer
