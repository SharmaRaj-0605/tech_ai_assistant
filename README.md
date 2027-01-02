# TechPilot AI — Agentic RAG Chatbot

A technical Q&A assistant built with LangGraph. It answers from documents you
upload, cites the exact page each claim came from, and says so when the
documents don't contain an answer instead of making one up.

Streamlit is the chat UI, FastAPI serves the API, and LangGraph runs the
agent loop (chat, tool calls, human approval).

## What it does

- **Hybrid retrieval.** FAISS semantic search and BM25 keyword search run over
  the same chunks, merged with Reciprocal Rank Fusion. The BM25 corpus is
  rebuilt from the FAISS docstore, so the two indexes can't drift apart.
- **Reranking and an evidence gate.** With `RERANK_MODEL` set, a local
  fastembed cross-encoder reranks the top candidates (blended 50/50 with the
  RRF rank), and search reports insufficient evidence when the best score is
  too weak. Without `RERANK_MODEL` both are off and abstention relies on the
  system prompt, so set it if you want the gate.
- **Checked citations.** Answers cite passages as `(file, p.N)`. Citations to
  pages that weren't retrieved in that turn are stripped before the answer is
  returned.
- **Guardrails.** A regex catches obvious prompt-injection attempts, then a
  small LLM check allows technical questions and rejects off-topic ones. It
  fails closed: anything that isn't a clear ALLOW is rejected. Guardrails run
  in the API layer, so every request through the API or Streamlit is screened.
- **Human approval.** One action needs approval before it runs: `save_note`,
  which writes a note to disk. The graph pauses with a LangGraph interrupt
  and the UI shows Approve / Reject.
- **Document ingestion.** PDF, text and Markdown uploads (120 MB cap by
  default). PDFs are read page by page with pypdf, so citations keep real
  page numbers. Scanned/image-only PDFs are not supported — there is no OCR.
  Re-uploading a file with the same name replaces its old chunks.
- **Conversation threads.** Threads are listed in the sidebar and can be
  reopened. State is kept in memory by default and lost on restart; set
  `DATABASE_URL` to a PostgreSQL URL to persist checkpoints.
- **Tracing.** Hybrid search and guardrails are traced with LangSmith when
  `LANGSMITH_TRACING` is on.

Retrieval only happens when the model decides to call the `search_documents`
tool, so general technical questions can be answered without searching.

## Stack

| Part | Technology |
|---|---|
| UI | Streamlit (`app.py`) |
| API | FastAPI + Uvicorn (`api.py`) |
| Agent | LangGraph state graph (`backend.py`) |
| Models | Any LangChain `provider:model` pair, set in `.env` |
| Retrieval | FAISS + BM25 (`rank-bm25`) + RRF, optional fastembed cross-encoder |
| Ingestion | pypdf, RecursiveCharacterTextSplitter (1000/150) |
| State | In-memory, or PostgreSQL checkpointer when `DATABASE_URL` is set |
| Evaluation | Python scripts in `evals/`, RAGAS metrics |

The example config uses Google Gemini (`google_genai:`), and
`langchain-google-genai` is in `requirements.txt`. For another provider,
change `CHAT_MODEL` / `EMBEDDING_MODEL` and install that provider's LangChain
package. Embeddings can also run locally with an `EMBEDDING_MODEL` starting
`fastembed:`.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your real API key in .env
uvicorn api:app --reload         # terminal 1
streamlit run app.py             # terminal 2
```

Open the Streamlit URL it prints, upload a document, and ask about it.
API docs are at `http://localhost:8000/docs`.

Configuration lives in `.env`; see `.env.example` for every variable the code
reads. If `API_KEY` is set, API calls (except `/health`) need an
`X-API-Key` header with that value. The FAISS index is stored in `faiss_db/`
and is not committed to git — it is rebuilt from your uploads, and it only
matches the embedding model it was built with.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/chat` | Send a message, get the reply |
| `POST` | `/chat/stream` | Stream reply events |
| `GET` | `/threads` | List conversation threads |
| `GET` | `/threads/{thread_id}` | Thread history |
| `POST` | `/documents/ingest` | Upload and index a document |

Note: in streaming mode, tokens are sent as they arrive, before citation
checking runs on the final answer. The stored history holds the checked
version.

## Evaluation

`evals/dataset.jsonl` has 55 cases built from the "Agentic AI using
LangGraph" notes: 39 QA, 4 unanswerable and 12 guardrail cases. The notes
PDF itself is not in the repo — put it at `evals/data/agentic_ai_langgraph.pdf`
or point `EVAL_PDF` at it before running:

```bash
python -m evals.run_evals
```

- `evaluate_retrieval.py` — Recall@K, Precision@K and MRR for vector-only,
  keyword-only and hybrid retrieval, plus expanded-context recall.
- `evaluate_rag.py` — RAGAS faithfulness, response relevancy, context recall
  and factual correctness, plus citation validity and
  insufficient-evidence behaviour.
- `evaluate_guardrails.py` — guardrail accuracy on the 12 cases.

Measured results and how they were obtained are in
[evals/RESULTS.md](evals/RESULTS.md).

## Tests

```bash
python -m pytest tests/ -q
```

The tests cover citation formatting/stripping and the evidence gate.
They need no API keys.

## Project structure

```text
tech_ai_assistant/
├── app.py                  # Streamlit UI
├── api.py                  # FastAPI service
├── backend.py              # LangGraph agent, tools, checkpointer
├── guardrails/
│   └── checks.py           # Injection regex + topic classifier
├── rag/
│   ├── hybrid_retriever.py # FAISS + BM25 + RRF + optional reranking
│   ├── grounding.py        # Citations, evidence gate, abstain text
│   └── ingestion.py        # Upload validation, extraction, chunking
├── evals/                  # Dataset, evaluation scripts, RESULTS.md
├── tests/                  # Unit tests (no API keys needed)
├── requirements.txt
└── .env.example
```

## Security notes

- Real keys go in `.env`, never in git. `.env.example` holds placeholders only.
- Uploaded documents and user messages are treated as untrusted data, not
  instructions.
- The FAISS index is loaded with deserialization enabled, which is only safe
  for index files this app wrote itself. Don't load an index someone else
  gave you.
- Before exposing the API publicly, set `API_KEY` and put rate limits in
  front of it.
