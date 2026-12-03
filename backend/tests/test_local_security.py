"""Release hardening A: browser boundary, mutation guards and privacy."""
import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy.exc import IntegrityError

from local_client import LocalTestClient
from test_chat import setup_app  # noqa: F401


@pytest.mark.parametrize('headers', [
    {'Origin': 'https://untrusted.example'},
    {'Origin': 'null'},
    {'Origin': 'http://127.0.0.1:4173'},  # other local port, not this request's origin
    {'Origin': 'http://127.0.0.1:5173.attacker.example'},
    {'Sec-Fetch-Site': 'cross-site'},
    {'Sec-Fetch-Site': 'same-site'},
    {'Host': 'localhost.attacker.example:8000'},
])
def test_untrusted_browser_or_host_rejected(setup_app, headers):
    client, _, _ = setup_app
    assert client.get('/api/conversations', headers=headers).status_code == 403
    assert client.post('/api/conversations', json={}, headers=headers).status_code == 403
    assert client.get('/api/conversations').json() == []


def test_no_cross_origin_preflight_or_form_submission(setup_app):
    client, _, main = setup_app
    denied = client.options('/api/conversations', headers={
        'Origin': 'https://attacker.example', 'Access-Control-Request-Method': 'POST',
        'Access-Control-Request-Headers': 'X-Local-LLM-Chat',
    })
    assert denied.status_code == 403
    assert 'access-control-allow-origin' not in denied.headers
    # No header at all: HTML forms and no-cors fetch cannot supply it.
    with LocalTestClient(main.app, headers={}) as bare:
        assert bare.get('/api/health').status_code == 200
        for method in ('POST', 'PATCH', 'PUT', 'DELETE'):
            assert bare.request(method, '/api/conversations', json={}).status_code == 403
    assert client.get('/api/conversations').json() == []


def test_loopback_peers_and_same_origin_proxy_requests(setup_app):
    client, _, main = setup_app
    with LocalTestClient(main.app, client_host='192.0.2.42') as remote:
        assert remote.get('/api/health').status_code == 403
        assert remote.post('/api/conversations', json={}).status_code == 403
    for host in ('127.0.0.1:5173', 'localhost:5173', '[::1]:4173'):
        # Starlette TestClient's URL parser cannot parse IPv6 netlocs in some
        # versions; forward the original Host explicitly, as the proxy does.
        with LocalTestClient(main.app) as frontend:
            response = frontend.post('/api/conversations', json={}, headers={
                'Host': host, 'Origin': f'http://{host}', 'Sec-Fetch-Site': 'same-origin'})
            assert response.status_code == 201, response.text
            assert response.headers['cross-origin-resource-policy'] == 'same-origin'
            assert response.headers['cache-control'] == 'no-store'
    assert len(client.get('/api/conversations').json()) == 3


def test_generation_guard_blocks_conflicts_until_stream_finishes(setup_app, monkeypatch):
    client, _, main = setup_app
    a = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    b = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    started = threading.Event()
    release = threading.Event()

    async def slow_stream(provider, payload):
        yield 'Partial '
        started.set()
        for _ in range(600):
            if release.is_set():
                break
            await asyncio.sleep(.01)
        else:
            raise RuntimeError('Test timed out waiting for release')
        yield 'answer'

    monkeypatch.setattr(main, 'stream_reasoning_completion', slow_stream)
    with ThreadPoolExecutor(max_workers=1) as pool:
        generation = pool.submit(client.post, f'/api/conversations/{a}/send', json={'content': 'Question'})
        try:
            assert started.wait(5)
            detail = client.get(f'/api/conversations/{a}').json()
            user_id = detail['messages'][0]['id']
            for method, path, body in [
                ('POST', f'/api/conversations/{a}/send', {'content': 'Conflicting send'}),
                ('POST', f'/api/conversations/{a}/regenerate', {}),
                ('POST', f'/api/conversations/{a}/retry', {}),
                ('PATCH', f'/api/conversations/{a}', {'title': 'Conflict'}),
                ('PATCH', f'/api/conversations/{a}/messages/{user_id}', {'content': 'Conflict'}),
                ('DELETE', f'/api/conversations/{a}', None),
                ('POST', f'/api/conversations/{a}/documents/index', {}),
                ('PATCH', '/api/providers/1', {'name': 'Conflict'}),
                ('PUT', '/api/embeddings/config', {'base_url': 'http://localhost:1234/v1', 'model': 'test'}),
            ]:
                res = client.request(method, path, json=body)
                assert res.status_code == 409, (path, res.text)
            # A different conversation is independent; read-only routes stay available.
            assert client.patch(f'/api/conversations/{b}', json={'title': 'Independent'}).status_code == 200
            assert client.get('/api/health').status_code == 200
        finally:
            release.set()
        result = generation.result(timeout=8)
    assert 'event: completed' in result.text
    detail = client.get(f'/api/conversations/{a}').json()
    assert [m['content'] for m in detail['messages']] == ['Question', 'Partial answer']
    assert client.patch(f'/api/conversations/{a}', json={'title': 'After completion'}).status_code == 200
    assert client.delete(f'/api/conversations/{a}').status_code == 204


def test_validation_and_provider_failure_release_guard(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    assert client.post(f'/api/conversations/{cid}/send', json={'content': ''}).status_code == 422
    async def fail(provider, payload):
        yield 'Partial'
        raise main.UpstreamError('Disconnected')
    monkeypatch.setattr(main, 'stream_reasoning_completion', fail)
    response = client.post(f'/api/conversations/{cid}/send', json={'content': 'Hello'})
    assert 'event: failed' in response.text
    assert client.get(f'/api/conversations/{cid}').json()['messages'][-1]['status'] == 'interrupted'
    assert client.delete(f'/api/conversations/{cid}').status_code == 204


@pytest.mark.asyncio
async def test_disconnect_during_send_closes_generator_before_guard_release(setup_app, monkeypatch):
    """ASGI 2.4 signals disconnect via send() raising OSError, not task cancellation."""
    from starlette.requests import ClientDisconnect
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    async def fake_stream(provider, payload):
        yield 'Persist me'
        yield 'Not sent'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    path = f'/api/conversations/{cid}/send'
    body = json.dumps({'content': 'Hello'}).encode()
    scope = {'type':'http', 'asgi':{'version':'3.0', 'spec_version':'2.4'},
             'http_version':'1.1', 'method':'POST', 'scheme':'http', 'path':path,
             'raw_path':path.encode(), 'query_string':b'', 'root_path':'',
             'client':('127.0.0.1',54321), 'server':('127.0.0.1',8000),
             'headers':[(b'host',b'127.0.0.1:8000'),(b'content-type',b'application/json'),
                        (b'x-local-llm-chat',b'1'),(b'content-length',str(len(body)).encode())]}
    received = False
    async def receive():
        nonlocal received
        if not received:
            received = True
            return {'type':'http.request','body':body,'more_body':False}
        return {'type':'http.disconnect'}
    async def send(message):
        if message['type']=='http.response.body' and b'event: delta' in message.get('body',b''):
            raise OSError('Browser disconnected')
    with pytest.raises((ClientDisconnect, OSError)):
        await main.app(scope, receive, send)
    detail = client.get(f'/api/conversations/{cid}').json()
    assert detail['messages'][-1]['content'] == 'Persist me'
    assert detail['messages'][-1]['status'] == 'interrupted'
    assert client.delete(f'/api/conversations/{cid}').status_code == 204


@pytest.mark.asyncio
async def test_disconnect_via_receive_preserves_partial_and_releases_guard(setup_app, monkeypatch):
    """ASGI 2.3 (including common Uvicorn versions) uses http.disconnect."""
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'test-model'}).json()['id']
    async def fake_stream(provider, payload):
        yield 'Partial before stop'
        await asyncio.sleep(3600)
        yield 'Never generated'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    path = f'/api/conversations/{cid}/send'
    body = json.dumps({'content': 'Question'}).encode()
    scope = {'type':'http', 'asgi':{'version':'3.0', 'spec_version':'2.3'},
             'http_version':'1.1', 'method':'POST', 'scheme':'http', 'path':path,
             'raw_path':path.encode(), 'query_string':b'', 'root_path':'',
             'client':('127.0.0.1',54321), 'server':('127.0.0.1',8000),
             'headers':[(b'host',b'127.0.0.1:8000'),(b'content-type',b'application/json'),
                        (b'x-local-llm-chat',b'1'),(b'content-length',str(len(body)).encode())]}
    received = False
    delta_sent = asyncio.Event()
    async def receive():
        nonlocal received
        if not received:
            received = True
            return {'type':'http.request','body':body,'more_body':False}
        await delta_sent.wait()
        return {'type':'http.disconnect'}
    async def send(message):
        if message['type']=='http.response.body' and b'event: delta' in message.get('body',b''):
            delta_sent.set()
    await asyncio.wait_for(main.app(scope, receive, send), timeout=5)
    detail = client.get(f'/api/conversations/{cid}').json()
    assert detail['messages'][-1]['content'] == 'Partial before stop'
    assert detail['messages'][-1]['status'] == 'interrupted'
    assert client.patch(f'/api/conversations/{cid}', json={'title':'Unlocked'}).status_code == 200


def test_foreign_keys_and_null_settings(setup_app):
    client, db, _ = setup_app
    cid = client.post('/api/conversations', json={}).json()['id']
    for key in ('title', 'model', 'system_prompt', 'enabled_tools', 'rag_mode', 'reasoning_mode'):
        assert client.patch(f'/api/conversations/{cid}', json={key: None}).status_code == 422
    with db.engine.connect() as conn:
        assert conn.exec_driver_sql('PRAGMA foreign_keys').scalar() == 1
    with db.SessionLocal() as session:
        session.add(db.Message(conversation_id=999999, role='user', content='orphan'))
        with pytest.raises(IntegrityError):
            session.commit()
    assert client.get(f'/api/conversations/{cid}').status_code == 200


def test_existing_database_violation_is_reported_without_deleting_data(setup_app):
    _, db, _ = setup_app
    # Simulate an old version that had FK enforcement disabled.
    with sqlite3.connect(db.DB_PATH) as conn:
        conn.execute('PRAGMA foreign_keys=OFF')
        conn.execute("INSERT INTO messages (conversation_id, role, content, status, reasoning_text, token_usage_json, omitted_messages, omitted_sources) VALUES (9999, 'user', 'preserve me', 'complete', '', '[]', 0, 0)")
    with pytest.raises(RuntimeError, match='Existing database has an invalid foreign key'):
        db.init_db()
    with sqlite3.connect(db.DB_PATH) as conn:
        assert conn.execute("SELECT content FROM messages WHERE conversation_id=9999").fetchone() == ('preserve me',)


def test_remote_provider_switch_and_edit_require_confirmation(setup_app):
    client, _, _ = setup_app
    remote = client.post('/api/providers', json={'name':'Remote','base_url':'https://example.test/v1'}).json()
    local = client.post('/api/providers', json={'name':'Local','base_url':'http://localhost:9000/v1'}).json()
    cid = client.post('/api/conversations', json={'provider_id':local['id'],'model':'test','system_prompt':'Private'}).json()['id']
    route = f'/api/conversations/{cid}'
    assert client.patch(route, json={'provider_id':remote['id']}).status_code == 409
    assert client.get(route).json()['conversation']['provider_id'] == local['id']
    assert client.patch(route, json={'provider_id':remote['id'], 'remote_acknowledged':'true'}).status_code == 422
    assert client.patch(route, json={'provider_id':remote['id'], 'remote_acknowledged':True}).status_code == 200
    assert client.patch(route, json={'title':'No repeat confirmation'}).status_code == 200
    assert client.patch(route, json={'provider_id':local['id']}).status_code == 200
    provider_route = f'/api/providers/{local["id"]}'
    assert client.patch(provider_route, json={'base_url':'https://other.example.test/v1'}).status_code == 409
    assert client.patch(provider_route, json={'base_url':'https://other.example.test/v1','remote_acknowledged':True}).status_code == 200
    assert client.get(route).json()['conversation']['provider_id'] == local['id']


def test_remote_embedding_endpoint_requires_confirmation(setup_app):
    client, _, _ = setup_app
    cfg = {'base_url':'https://embedding.example.test/v1', 'model':'embed'}
    assert client.put('/api/embeddings/config', json=cfg).status_code == 409
    assert client.get('/api/embeddings/config').json()['base_url'].startswith('http://127.0.0.1')
    assert client.put('/api/embeddings/config', json={**cfg, 'remote_acknowledged':True}).status_code == 200
    assert client.put('/api/embeddings/config', json={**cfg, 'model':'other'}).status_code == 200
    assert client.put('/api/embeddings/config', json={**cfg, 'base_url':'http://localhost.attacker.test/v1'}).status_code == 409
    assert client.put('/api/embeddings/config', json={**cfg, 'base_url':'http://[::1]:1234/v1'}).status_code == 200
