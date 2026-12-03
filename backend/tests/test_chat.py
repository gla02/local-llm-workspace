import importlib
import pytest
from local_client import LocalTestClient as TestClient

@pytest.fixture
def setup_app(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_CHAT_DB', str(tmp_path / 'chat.db'))
    import app.db as db
    import app.main as main
    importlib.reload(db)
    importlib.reload(main)
    with TestClient(main.app) as client:
        yield client, db, main

def test_chat_persistence_edit_regeneration(setup_app, monkeypatch):
    client, db, main = setup_app
    async def fake_stream(p, payload):
        assert payload['model'] == 'test-model'
        for token in ['Hello', ' world']:
            yield token
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    providers = client.get('/api/providers').json()
    assert providers[0]['name'] == 'LM Studio'
    c = client.post('/api/conversations', json={'model': 'test-model', 'system_prompt': 'Be concise'}).json()
    cid = c['id']
    r = client.post(f'/api/conversations/{cid}/send', json={'content': 'Hi'})
    assert 'event: completed' in r.text
    data = client.get(f'/api/conversations/{cid}').json()
    assert [m['content'] for m in data['messages']] == ['Hi', 'Hello world']
    r = client.post(f'/api/conversations/{cid}/regenerate')
    assert 'event: completed' in r.text
    assert len(client.get(f'/api/conversations/{cid}').json()['messages']) == 2
    uid = data['messages'][0]['id']
    client.patch(f'/api/conversations/{cid}/messages/{uid}', json={'content': 'Edited'})
    assert [m['content'] for m in client.get(f'/api/conversations/{cid}').json()['messages']] == ['Edited']
    client.delete(f'/api/conversations/{cid}')
    assert client.get(f'/api/conversations/{cid}').status_code == 404

def test_failed_regeneration_preserves_answer(setup_app, monkeypatch):
    client, db, main = setup_app
    async def ok(p, payload):
        yield 'Original'
    monkeypatch.setattr(main, 'stream_reasoning_completion', ok)
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    client.post(f'/api/conversations/{cid}/send', json={'content': 'Hi'})
    async def fail(p, payload):
        raise main.UpstreamError('unavailable')
        yield ''
    monkeypatch.setattr(main, 'stream_reasoning_completion', fail)
    r = client.post(f'/api/conversations/{cid}/regenerate')
    assert 'event: failed' in r.text
    assert client.get(f'/api/conversations/{cid}').json()['messages'][-1]['content'] == 'Original'

def test_failed_send_can_retry(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model':'test-model'}).json()['id']
    async def fail(p, payload):
        raise main.UpstreamError('Offline')
        yield ''
    monkeypatch.setattr(main, 'stream_reasoning_completion', fail)
    failed = client.post(f'/api/conversations/{cid}/send', json={'content':'Remember this'})
    assert 'event: failed' in failed.text
    assert [m['role'] for m in client.get(f'/api/conversations/{cid}').json()['messages']] == ['user']
    async def succeed(p, payload):
        assert payload['messages'][-1]['content'] == 'Remember this'
        yield 'Done'
    monkeypatch.setattr(main, 'stream_reasoning_completion', succeed)
    success = client.post(f'/api/conversations/{cid}/retry')
    assert 'event: completed' in success.text
    assert [m['content'] for m in client.get(f'/api/conversations/{cid}').json()['messages']] == ['Remember this','Done']

def test_provider_config_validation(setup_app):
    client, db, main = setup_app
    assert client.post('/api/providers', json={'name':'X','base_url':'file:///secret'}).status_code == 422
    assert client.post('/api/providers', json={'name':'X','base_url':'https://example.com/v1','api_key_env':'bad-name'}).status_code == 422
    created = client.post('/api/providers', json={'name':'X','base_url':'https://example.com/v1','api_key_env':'MY_LLM_KEY'})
    assert created.status_code == 201

def test_interrupted_provider_stream_keeps_partial_answer(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']

    async def partial_then_fail(p, payload):
        yield 'Partial answer'
        raise main.UpstreamError('Connection lost')

    monkeypatch.setattr(main, 'stream_reasoning_completion', partial_then_fail)
    result = client.post(f'/api/conversations/{cid}/send', json={'content': 'Explain this'})
    assert 'event: failed' in result.text
    saved = client.get(f'/api/conversations/{cid}').json()['messages']
    assert [(m['role'], m['content'], m['status']) for m in saved] == [
        ('user', 'Explain this', 'complete'),
        ('assistant', 'Partial answer', 'interrupted'),
    ]

    async def fixed(p, payload):
        yield 'A new complete answer'

    monkeypatch.setattr(main, 'stream_reasoning_completion', fixed)
    result = client.post(f'/api/conversations/{cid}/regenerate')
    assert 'event: completed' in result.text
    saved = client.get(f'/api/conversations/{cid}').json()['messages']
    assert len(saved) == 2
    assert saved[-1]['content'] == 'A new complete answer'
    assert saved[-1]['status'] == 'complete'


def test_failed_regeneration_with_partial_preserves_old_answer(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']

    async def success(p, payload):
        yield 'Original answer'

    monkeypatch.setattr(main, 'stream_reasoning_completion', success)
    client.post(f'/api/conversations/{cid}/send', json={'content': 'Question'})

    async def interrupted(p, payload):
        yield 'Partial replacement'
        raise main.UpstreamError('Offline')

    monkeypatch.setattr(main, 'stream_reasoning_completion', interrupted)
    result = client.post(f'/api/conversations/{cid}/regenerate')
    assert 'event: failed' in result.text
    saved = client.get(f'/api/conversations/{cid}').json()['messages']
    assert len(saved) == 2
    assert saved[-1]['content'] == 'Original answer'
    assert saved[-1]['status'] == 'complete'
