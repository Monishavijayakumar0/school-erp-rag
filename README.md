# School ERP Help-Desk Assistant (RAG)

A Retrieval-Augmented Generation (RAG) chatbot in Python that answers School ERP help-desk questions
(attendance, fees, exams, accounts, transport) **only from a document knowledge base**, with source citations.
It uses ChromaDB as the vector database and the Google Gemini API for embeddings and answer generation.

> The knowledge-base documents in `data/` are synthetic sample content written for this project.

## How it works

```
data/*.md -> section-aware chunking (120 words, 25 overlap) -> embeddings -> ChromaDB
question -> embed -> top-k similar chunks -> grounded Gemini prompt -> answer with [1] [2] citations
```

- **Chunking** (`rag/chunking.py`): splits on markdown headings, then overlapping word windows; each chunk keeps its source file and section.
- **Embeddings** (`rag/embeddings.py`): Gemini embeddings, or an offline hashing model when no API key is set (used for tests).
- **Vector store** (`rag/store.py`): persistent ChromaDB collection with cosine distance.
- **Generation** (`rag/llm.py`): prompt instructs the model to answer only from the numbered context, cite passages and say "I don't know" otherwise.
- **Guardrail** (`rag/pipeline.py`): if the best match is too far away, the assistant refuses without calling the LLM.

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key        # free key from Google AI Studio; omit to run offline
python -m rag.cli ingest              # build the index
python -m rag.cli ask "My payment was deducted but shows pending, what should I do?"
python -m rag.cli chat                # interactive
```

Add `--offline` to use the keyword-style offline embeddings and extractive answers (no network).

## Evaluate and test

```bash
python evaluate.py --offline          # retrieval hit rate@3 and MRR on 20 labelled questions + out-of-scope refusals
python -m pytest -q                   # unit tests
```

Offline results on the sample data: hit rate@3 100%, MRR 1.00, 3/3 out-of-scope questions refused.
Re-run `python evaluate.py` with a Gemini key to compare embeddings, and record your own numbers here.

## Limitations / next steps

- Small knowledge base (5 documents), so scores are optimistic; add harder, paraphrased questions.
- The distance threshold is tuned for the offline embedder only; with Gemini, refusal relies on the prompt.
- Ideas: hybrid keyword + vector search, a reranker, answer-quality evaluation (faithfulness), a Streamlit UI, PDF ingestion.
