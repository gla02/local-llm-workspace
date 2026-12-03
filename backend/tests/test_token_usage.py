"""Provider-reported token usage, separate from approximations and tool-round sums."""
import asyncio
import importlib
import json
import sys

import httpx
import pytest
from local_client import LocalTestClient as TestClient


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_CHAT_DB', str(tmp_path / 'usage.db'))
    monkeypatch.setenv('LLM_CHAT_IMAGE_DIR', str(tmp_path / 'images'))
    for name in list(sys.modules):
        if name == 'app' or name.startswith('app.'):
            del sys.modules[name]
    main = importlib.import_module('app.main')
    with TestClient(main.app) as client:
        yield client, main
    main.engine.dispose() if hasattr(main, 'engine') else None


def test_usage_persists_and_fallback_is_labeled(app_client, monkeypatch):
    client, main = app_client

    async def with_usage(provider, payload):
        yield {'kind': 'text', 'text': 'Hello!'}
        yield {'kind': 'usage', 'input_tokens': 186, 'output_tokens': 9, 'origin': 'provider'}

    monkeypatch.setattr(main, 'stream_reasoning_completion', with_usage)
    cid = client.post('/api/conversations', json={'model': 'gemma', 'context_budget': 8192}).json()['id']
    response = client.post(f'/api/conversations/{cid}/send', json={'content': 'Hello'})
    assert 'event: completed' in response.text
    saved = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert saved['token_usage'] == [{'input_tokens': 186, 'output_tokens': 9, 'origin': 'provider'}]
    assert saved['request_context_budget'] == 8192

    async def without_usage(provider, payload):
        yield {'kind': 'text', 'text': 'Answer without counters'}

    monkeypatch.setattr(main, 'stream_reasoning_completion', without_usage)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send', json={'content': 'Another question'}).text
    saved = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert len(saved['token_usage']) == 1
    assert saved['token_usage'][0]['origin'] == 'estimate'
    assert saved['token_usage'][0]['input_tokens'] > 0
    assert saved['token_usage'][0]['output_tokens'] is None


def test_tool_rounds_have_independent_input_counts(app_client, monkeypatch):
    client, main = app_client
    cid = client.post('/api/conversations', json={'model': 'gemma', 'enabled_tools': ['calculator']}).json()['id']
    calls = 0

    async def two_rounds(provider, payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {'kind': 'usage', 'input_tokens': 110, 'output_tokens': 22}
            yield {'kind':'tool_calls','calls':[{'id':'call123', 'type':'function',
                    'function':{'name':'calculator','arguments':'{"expression":"2+3"}'}}]}
        else:
            yield {'kind': 'text', 'text': 'Five'}
            yield {'kind': 'usage', 'input_tokens': 250, 'output_tokens': 14}

    monkeypatch.setattr(main, 'stream_tool_completion', two_rounds)
    response = client.post(f'/api/conversations/{cid}/send', json={'content':'Calculate 2 + 3'})
    assert 'event: completed' in response.text
    saved = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert [v['input_tokens'] for v in saved['token_usage']] == [110, 250]
    assert [v['origin'] for v in saved['token_usage']] == ['provider', 'provider']


def test_compatible_final_usage_chunk_with_empty_choices(monkeypatch):
    provider = importlib.import_module('app.provider')
    db = importlib.import_module('app.db')
    original_client = httpx.AsyncClient
    requested = []

    def mock_response(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requested.append(payload)
        data = (
            'data: '+json.dumps({'choices':[{'delta':{'content':'Hi'}}]})+'\n\n'
            'data: '+json.dumps({'choices': [], 'usage':{'prompt_tokens':321,'completion_tokens':16,'total_tokens':337}})+'\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=data)

    monkeypatch.setattr(provider.httpx, 'AsyncClient', lambda **kwargs: original_client(transport=httpx.MockTransport(mock_response), **kwargs))

    async def collect(kind):
        p = db.Provider(name='test', base_url='http://localhost:1234/v1', kind=kind)
        return [part async for part in provider.stream_tool_completion(p, {'model':'test','messages':[],'stream':True})]

    result = asyncio.run(collect('lm_studio'))
    assert result[0] == {'kind':'text','text':'Hi'}
    assert result[1] == {'kind':'usage','input_tokens':321,'output_tokens':16,'origin':'provider'}
    assert requested[-1]['stream_options'] == {'include_usage': True}

    asyncio.run(collect('generic'))
    assert 'stream_options' not in requested[-1]
