# Evaluation results

Measured 28–29 December 2026 on the dataset in `dataset.jsonl`
(39 QA, 4 unanswerable, 12 guardrail cases, built from the
"Agentic AI using LangGraph" notes PDF, 595 pages / 921 chunks).

## Retrieval

- Recall@4: **0.718**
- MRR: **0.615**
- Expanded-context gold-evidence recall: **89.7%**

Hybrid FAISS + BM25 with Reciprocal Rank Fusion, top-5 seeds plus
neighbouring-page expansion. The cross-encoder reranker was not part of
these runs.

## Answer quality (39 QA questions)

- Faithfulness: **0.90**
- Relevance: **0.82**
- Validated page citations: **94.9%**
- Abstention on unanswerable questions: **4/4**

Faithfulness and relevance here are **LLM-judged** scores, not RAGAS
scores. `evaluate_rag.py` runs the RAGAS versions of these metrics
(Faithfulness, ResponseRelevancy, LLMContextRecall, FactualCorrectness);
run it with your own model keys to get RAGAS numbers for your setup.
Scores will move with the chat model, embedding model and judge model,
so treat these as a record of one run, not a guarantee.
