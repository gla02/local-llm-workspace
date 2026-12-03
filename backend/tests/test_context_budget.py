from test_chat import setup_app  # noqa: F401


def upload(client, cid, name, data, mode):
    return client.post(f'/api/conversations/{cid}/documents?mode={mode}',
                       files={'file': (name, data, 'text/plain')})


def test_large_searchable_document_is_not_direct_context(setup_app):
    client, _, _ = setup_app
    cid = client.post('/api/conversations', json={'model': 'demo'}).json()['id']
    large = (('The quick brown fox jumps over the lazy dog.\n' * 1200)).encode()
    assert len(large) > 24000
    response = upload(client, cid, 'large.md', large, 'searchable')
    assert response.status_code == 201, response.text
    document = response.json()
    assert document['characters'] == len(large)
    assert client.patch(f'/api/conversations/{cid}/documents/{document["id"]}',
                        json={'mode':'direct'}).status_code == 422
    persisted = client.get(f'/api/conversations/{cid}/documents').json()[0]
    assert persisted['mode'] == 'searchable'
    assert persisted['indexed_chunks'] == 0


def test_context_budget_trims_old_messages_without_deleting_history(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={
        'model': 'demo', 'context_budget': 2048, 'max_tokens': 256,
    }).json()['id']
    seen = []
    async def fake_stream(_, payload):
        seen.append(payload['messages'])
        yield 'ok'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    for number in range(4):
        result = client.post(f'/api/conversations/{cid}/send', json={
            'content': f'round-{number}: ' + 'x' * 1900,
        })
        assert 'event: completed' in result.text, result.text
    # The model receives the newest turn, but SQLite retains all four turns.
    assert len(seen[-1]) < 8
    assert seen[-1][-1]['content'].startswith('round-3:')
    assert len(client.get(f'/api/conversations/{cid}').json()['messages']) == 8
    assert client.patch(f'/api/conversations/{cid}', json={'context_budget': None}).json()['context_budget'] is None


def test_context_budget_rejects_oversized_mandatory_context(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={
        'model': 'demo', 'context_budget': 2048, 'max_tokens': 256,
    }).json()['id']
    assert upload(client, cid, 'system.txt', b'Z' * 12000, 'direct').status_code == 201
    async def should_not_call(_, payload):
        raise AssertionError('provider called with oversized context')
        yield ''
    monkeypatch.setattr(main, 'stream_reasoning_completion', should_not_call)
    result = client.post(f'/api/conversations/{cid}/send', json={'content':'Hello'})
    assert 'event: failed' in result.text
    assert 'Increase the context budget' in result.text
    assert len(client.get(f'/api/conversations/{cid}').json()['messages']) == 1


def test_context_budget_validation(setup_app):
    client, _, _ = setup_app
    assert client.post('/api/conversations',json={'context_budget':500}).status_code==422
    cid=client.post('/api/conversations',json={'context_budget':4096}).json()['id']
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['context_budget']==4096
    assert client.patch(f'/api/conversations/{cid}',json={'context_budget':8192}).json()['context_budget']==8192
