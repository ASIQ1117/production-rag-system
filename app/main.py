import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.retrieval import Retriever, SentenceEmbedder


class Document(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=100000)


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=3, ge=1, le=20)


def create_app(retriever: Retriever | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        api.state.retriever = retriever or Retriever(SentenceEmbedder(), os.getenv('INDEX_BACKEND', 'faiss'))
        yield

    api = FastAPI(title='RAG Retrieval Service', lifespan=lifespan)

    @api.get('/health')
    def health():
        return {'status': 'ok'}

    @api.post('/documents', status_code=201)
    def ingest(doc: Document):
        try:
            count = api.state.retriever.ingest(doc.source, doc.text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {'source': doc.source, 'chunks': count}

    @api.post('/search')
    def search(query: Query):
        try:
            return {'results': api.state.retriever.search(query.query, query.k)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    return api


app = create_app()
