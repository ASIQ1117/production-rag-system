import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.retrieval import Retriever, chunk_text
from app.main import create_app


class ToyEmbedder:
    def encode(self, texts):
        return np.array([[1 + t.lower().count('audio'), 1 + t.lower().count('database')] for t in texts])


def test_chunk_overlap():
    assert chunk_text('a b c d e', 3, 1) == ['a b c', 'c d e']
    assert chunk_text('  ') == []


def test_search_and_duplicates():
    r = Retriever(ToyEmbedder(), 'numpy')
    assert r.search('audio') == []
    r.ingest('a', 'audio audio audio')
    r.ingest('b', 'database database database')
    assert r.search('audio', 10)[0]['source'] == 'a'
    with pytest.raises(ValueError):
        r.ingest('a', 'duplicate')
    assert len(r.chunks) == 2


def test_capacity():
    r = Retriever(ToyEmbedder(), 'numpy', max_chunks=1)
    r.ingest('a', 'audio')
    with pytest.raises(ValueError):
        r.ingest('b', 'database')
    assert len(r.chunks) == 1


def test_api():
    with TestClient(create_app(Retriever(ToyEmbedder(), 'numpy'))) as client:
        assert client.get('/health').status_code == 200
        assert client.post('/documents', json={'source': 'demo', 'text': 'audio audio'}).status_code == 201
        assert client.post('/search', json={'query': 'audio'}).json()['results'][0]['source'] == 'demo'
        assert client.post('/search', json={'query': 'audio', 'k': 0}).status_code == 422
        assert client.post('/documents', json={'source': 'empty', 'text': '  '}).status_code == 400
