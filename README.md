# Production-oriented RAG retrieval starter

A small original learning project implementing the retrieval stage of RAG with FastAPI, Sentence Transformers, and FAISS cosine similarity. It is not a complete production RAG service yet: generation, persistent storage, authentication and evaluation on a labeled corpus are future work.

## Architecture

```mermaid
flowchart LR
    A[Text document] --> B[Overlapping chunks]
    B --> C[Sentence embeddings]
    C --> D[Normalized vectors / FAISS]
    E[Query] --> C
    D --> F[Ranked passages with source IDs]
    F -. Future .-> G[LLM grounded answer]
```

## Run locally

Python 3.11 recommended. First startup downloads the default embedding model; review model and dependency terms. No API key is required for retrieval.

```sh
python -m venv .venv
# Activate the environment using your shell's standard command.
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `/docs` on the local server. POST `/documents` with `{"source":"demo","text":"Voice agents use speech recognition."}`; POST `/search` with `{"query":"speech recognition","k":3}`. Results include a source identifier, chunk position, text and similarity score.

## Test

```sh
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use a deterministic toy embedder and NumPy backend; they require neither model downloads nor FAISS. They validate chunking, ranking, duplicate handling, capacity and API request handling, not semantic retrieval accuracy. A GitHub Actions workflow is provided but has not been run remotely. Docker configuration is provided but not built in this environment.

## Next milestones

1. Add FAISS/model integration tests and measure Recall@k and MRR using labeled queries.
2. Add durable per-tenant index storage and document replacement/deletion.
3. Add a grounded generation endpoint with citations and prompt-injection tests.
4. Add authentication, rate limits, request body limits, audit logs and load tests before public deployment.

This prototype uses in-memory storage, a single shared index, and serializes index operations for consistency. Do not expose it to untrusted users or ingest confidential documents. Do not commit credentials or proprietary source code. This starter was prepared with AI assistance; review, run and extend it before presenting it as your own engineering work.
