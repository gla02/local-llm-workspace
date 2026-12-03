from test_chat import setup_app  # noqa: F401 — shared isolated fixture


def upload(client, cid, name, content, mode='direct'):
    return client.post(f'/api/conversations/{cid}/documents?mode={mode}',
                       files={'file': (name, content, 'text/plain')})


def test_direct_document_included_and_persists(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model', 'system_prompt': 'Stay concise'}).json()['id']
    uploaded = upload(client, cid, 'notes.md', b'# Overview\nProject uses FastAPI.\n')
    assert uploaded.status_code == 201, uploaded.text
    doc = uploaded.json()
    assert doc['mode'] == 'direct'
    assert client.get(f'/api/conversations/{cid}/documents').json()[0]['id'] == doc['id']
    assert client.get(f'/api/conversations/{cid}').json()['documents'][0]['filename'] == 'notes.md'
    calls = []

    async def mock_stream(_, payload):
        calls.append(payload)
        yield 'Answer'

    monkeypatch.setattr(main, 'stream_reasoning_completion', mock_stream)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send', json={'content': 'Tell me about the project'}).text
    system = calls[0]['messages'][0]
    assert system['role'] == 'system'
    assert 'Stay concise' in system['content']
    assert '[Attachment ' in system['content']
    assert 'Project uses FastAPI.' in system['content']
    assert calls[0]['messages'][-1]['content'] == 'Tell me about the project'

    assert client.patch(f'/api/conversations/{cid}/documents/{doc["id"]}', json={'mode': 'searchable'}).status_code == 200
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send', json={'content': 'Second question'}).text
    assert all('Project uses FastAPI.' not in str(m['content']) for m in calls[1]['messages'])
    assert client.get(f'/api/conversations/{cid}').json()['documents'][0]['mode'] == 'searchable'
    assert client.patch(f'/api/conversations/{cid}/documents/{doc["id"]}', json={'mode': 'direct'}).status_code == 200
    assert client.delete(f'/api/conversations/{cid}/documents/{doc["id"]}').status_code == 204
    assert client.get(f'/api/conversations/{cid}/documents').json() == []


def test_document_validation_ownership_and_budget(setup_app):
    client, _, _ = setup_app
    a = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    b = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    assert upload(client, a, 'notes.pdf', b'text').status_code == 422
    assert upload(client, a, 'notes.md', b'\xff\xfe').status_code == 422
    assert upload(client, a, 'notes.txt', b'   ').status_code == 422
    assert upload(client, a, 'notes.txt', b'x' * (512 * 1024 + 1), mode='searchable').status_code == 413
    first = upload(client, a, 'large.txt', b'x' * 16000).json()
    blocked = upload(client, a, 'second.txt', b'y' * 10000)
    assert blocked.status_code == 422
    second = upload(client, a, 'second.txt', b'y' * 10000, mode='searchable').json()
    assert client.patch(f'/api/conversations/{a}/documents/{second["id"]}', json={'mode': 'direct'}).status_code == 422
    assert client.patch(f'/api/conversations/{b}/documents/{first["id"]}', json={'mode': 'searchable'}).status_code == 404
    assert client.delete(f'/api/conversations/{b}/documents/{first["id"]}').status_code == 404
    assert client.delete(f'/api/conversations/{a}').status_code == 204
    assert client.get(f'/api/conversations/{a}/documents').status_code == 404
