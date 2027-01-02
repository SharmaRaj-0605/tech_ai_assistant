from types import SimpleNamespace

from rag import grounding


def hit(source="notes.pdf", page=3, text="passage", score=None):
    metadata = {"source": source, "page": page}
    if score is not None:
        metadata["rerank_score"] = score
    return SimpleNamespace(metadata=metadata, page_content=text)


def test_format_context_labels():
    text = grounding.format_context([hit(), hit(page=4, text="more")])
    assert text.startswith("[1] (notes.pdf, p.3)\npassage")
    assert "[2] (notes.pdf, p.4)\nmore" in text


def test_sources_in_reads_labels_once():
    text = grounding.format_context([hit(), hit(), hit(page=9)])
    assert grounding.sources_in(text) == [("notes.pdf", 3), ("notes.pdf", 9)]


def test_evidence_gate():
    assert grounding.evidence_sufficient([hit()])  # no rerank scores: gate off
    assert grounding.evidence_sufficient([hit(score=0.9)])
    assert not grounding.evidence_sufficient([hit(score=0.1)])


def test_finalize_strips_unretrieved_citations():
    answer = "Real claim (notes.pdf, p.3). Made up (notes.pdf, p.99)."
    out = grounding.finalize(answer, [("notes.pdf", 3)])
    assert "(notes.pdf, p.3)" in out
    assert "p.99" not in out


def test_finalize_attaches_sources_when_uncited():
    out = grounding.finalize("A grounded answer.", [("notes.pdf", 3)])
    assert out.endswith("Sources: (notes.pdf, p.3)")


def test_finalize_abstains():
    assert grounding.finalize(grounding.ABSTAIN, [("notes.pdf", 3)]) == grounding.ABSTAIN
    assert grounding.finalize("anything", []) == "anything"
