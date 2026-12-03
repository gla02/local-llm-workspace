import json
from test_chat import setup_app  # noqa: F401
from app.retrieval import chunk_lines, cosine


def test_line_chunking_and_similarity():
    chunks = chunk_lines('one\ntwo\nthree\n')
    assert chunks == [(1, 3, 'one\ntwo\nthree\n')]
    long_line = chunk_lines('x' * 2500)
    assert sum(len(t) for _, _, t in long_line) == 2500
    assert all(a == b == 1 for a, b, _ in long_line)
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([1, 0], [1]) is None


def test_rag_index_retrieval_and_sources_survive_refresh(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    doc = client.post(f'/api/conversations/{cid}/documents?mode=searchable', files={
        'file': ('project.md', 'The fictional project called Blue Lantern uses solar-powered drones.\n', 'text/markdown')
    }).json()
    assert doc['indexed_chunks'] == 0
    assert client.post(f'/api/conversations/{cid}/documents/index').status_code == 422
    cfg = {'base_url':'http://localhost:1234/v1','model':'demo-embeddings', 'api_key_env':None}
    assert client.put('/api/embeddings/config', json=cfg).status_code == 200
    async def fake_embed(conf, texts):
        # Unit vectors, independent of running a model.
        return [[1.0, 0.0] for _ in texts]
    monkeypatch.setattr(main, 'embed_texts', fake_embed)
    import app.retrieval as retrieval
    monkeypatch.setattr(retrieval, 'embed_texts', fake_embed)
    result = client.post(f'/api/conversations/{cid}/documents/index')
    assert result.status_code == 200, result.text
    assert result.json()['chunks'] == 1
    assert client.get(f'/api/conversations/{cid}/documents').json()[0]['indexed_chunks'] == 1
    payloads = []
    async def fake_stream(provider, payload):
        payloads.append(payload)
        yield 'The codename is Blue Lantern [S1].'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    response = client.post(f'/api/conversations/{cid}/send', json={'content':'What is the codename?'})
    assert 'event: sources' in response.text, response.text
    assert 'event: completed' in response.text
    contexts = '\n'.join(str(m['content']) for m in payloads[-1]['messages'])
    assert 'Blue Lantern' in contexts and '[S1]' in contexts
    assistant = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert assistant['sources'][0]['filename'] == 'project.md'
    assert assistant['sources'][0]['start_line'] == 1
    assert client.delete(f'/api/conversations/{cid}/documents/{doc["id"]}').status_code == 204
    assert client.get(f'/api/conversations/{cid}').json()['messages'][-1]['sources'][0]['filename'] == 'project.md'


def test_rag_failure_preserves_original_index(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    did = client.post(f'/api/conversations/{cid}/documents?mode=searchable', files={
        'file': ('notes.txt', b'One test line', 'text/plain')
    }).json()['id']
    client.put('/api/embeddings/config', json={'base_url':'http://127.0.0.1:1234/v1','model':'embed-one'})
    async def ok(cfg, texts):
        return [[0.6, 0.8] for _ in texts]
    monkeypatch.setattr(main, 'embed_texts', ok)
    assert client.post(f'/api/conversations/{cid}/documents/index').json()['chunks'] == 1
    async def fail(cfg, texts):
        raise ValueError('embedding offline')
    monkeypatch.setattr(main, 'embed_texts', fail)
    response = client.post(f'/api/conversations/{cid}/documents/index')
    assert response.status_code == 502
    assert client.get(f'/api/conversations/{cid}/documents').json()[0]['indexed_chunks'] == 1
    assert client.patch(f'/api/conversations/{cid}/documents/{did}', json={'mode':'direct'}).status_code == 200
    assert client.get(f'/api/conversations/{cid}/documents').json()[0]['indexed_chunks'] == 0


def test_unindexed_docs_do_not_block_normal_chat(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model':'test-model'}).json()['id']
    client.post(f'/api/conversations/{cid}/documents?mode=searchable', files={'file':('knowledge.txt', b'Hidden fact', 'text/plain')})
    captured = []
    async def mock_stream(_, payload):
        captured.append(payload)
        yield 'Normal answer'
    monkeypatch.setattr(main, 'stream_reasoning_completion', mock_stream)
    response = client.post(f'/api/conversations/{cid}/send', json={'content':'Hello'})
    assert 'event: completed' in response.text
    assert 'Hidden fact' not in str(captured[0])
