"""Reasoning remains separate from final answers and persists across refreshes."""
import importlib
import json
import sys

import pytest
from local_client import LocalTestClient as TestClient


@pytest.fixture
def setup_reasoning(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_CHAT_DB', str(tmp_path / 'db.sqlite'))
    monkeypatch.setenv('LLM_CHAT_IMAGE_DIR', str(tmp_path / 'images'))
    for name in list(sys.modules):
        if name == 'app' or name.startswith('app.'):
            del sys.modules[name]
    db = importlib.import_module('app.db')
    main = importlib.import_module('app.main')
    with TestClient(main.app) as client:
        yield client, main
    db.engine.dispose()


def test_reasoning_stream_persists_and_regenerates(setup_reasoning, monkeypatch):
    client, main = setup_reasoning
    async def fake_stream(provider, payload):
        yield {'kind':'reasoning','text':'Checking the problem.'}
        yield {'kind':'text','text':'The result is 42.'}
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    cid = client.post('/api/conversations', json={'model':'test'}).json()['id']
    result = client.post(f'/api/conversations/{cid}/send', json={'content':'Question'})
    assert 'event: reasoning_delta' in result.text
    assert 'event: completed' in result.text
    saved = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert saved['reasoning_text'] == 'Checking the problem.'
    assert saved['content'] == 'The result is 42.'
    assert saved['reasoning_seconds'] is not None
    assert saved['reasoning_seconds'] >= 0
    async def new_stream(provider, payload):
        yield {'kind':'reasoning','text':'Re-evaluating.'}
        yield {'kind':'text','text':'The result is 43.'}
    monkeypatch.setattr(main, 'stream_reasoning_completion', new_stream)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/regenerate').text
    replacement = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert replacement['reasoning_text'] == 'Re-evaluating.'
    assert replacement['content'] == 'The result is 43.'
    assert replacement['reasoning_seconds'] is not None


def test_reasoning_only_interruption_is_persisted(setup_reasoning, monkeypatch):
    client, main = setup_reasoning
    async def broken_stream(provider, payload):
        yield {'kind':'reasoning','text':'Need more time.'}
        raise main.UpstreamError('Interrupted')
    monkeypatch.setattr(main, 'stream_reasoning_completion', broken_stream)
    cid = client.post('/api/conversations',json={'model':'test'}).json()['id']
    result=client.post(f'/api/conversations/{cid}/send',json={'content':'Question'})
    assert 'event: failed' in result.text
    saved=client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert saved['status']=='interrupted'
    assert saved['content']==''
    assert saved['reasoning_text']=='Need more time.'
    assert saved['reasoning_seconds'] is not None


def test_native_tools_explicit_reasoning_has_nonblocking_fallback(setup_reasoning, monkeypatch):
    client, main = setup_reasoning
    calls = []
    async def fake_stream(provider, payload):
        calls.append(payload)
        assert 'reasoning_effort' not in payload
        yield {'kind': 'text', 'text': 'Answer with tools enabled'}
    monkeypatch.setattr(main, 'stream_tool_completion', fake_stream)
    cid = client.post('/api/conversations', json={'model':'test','reasoning_mode':'on', 'enabled_tools':['calculator']}).json()['id']
    result = client.post(f'/api/conversations/{cid}/send', json={'content':'calculate 2+2'})
    assert 'event: completed' in result.text
    assert 'reasoning_provider_fallback' in result.text
    assert len(calls) == 1


def test_native_mode_stream_receives_separate_reasoning(setup_reasoning, monkeypatch):
    client, main = setup_reasoning
    async def fake_models(p):
        return [{'key':'test', 'reasoning':{'allowed_options':['off','on'],'default':'on'},'loaded_instances':[]}]
    import app.model_management as mm
    monkeypatch.setattr(mm,'list_models',fake_models)
    seen=[]
    async def fake_native(provider, payload, mode):
        seen.append(mode)
        yield {'kind':'reasoning','text':'Considering.'}
        yield {'kind':'text','text':'Done.'}
    monkeypatch.setattr(main,'stream_lm_studio_reasoning',fake_native)
    cid=client.post('/api/conversations',json={'model':'test','reasoning_mode':'off'}).json()['id']
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'Hello'})
    assert 'event: completed' in r.text
    assert seen==['off']
    assert client.get(f'/api/conversations/{cid}').json()['messages'][-1]['reasoning_text']=='Considering.'


def test_unsupported_reasoning_setting_gives_error(setup_reasoning, monkeypatch):
    client, main = setup_reasoning
    import app.model_management as mm
    async def fake_models(p):
        return [{'key':'test','reasoning':{'allowed_options':['off','on']},'loaded_instances':[]}]
    monkeypatch.setattr(mm,'list_models',fake_models)
    cid=client.post('/api/conversations',json={'model':'test','reasoning_mode':'high'}).json()['id']
    response=client.post(f'/api/conversations/{cid}/send',json={'content':'Hello'})
    assert 'event: failed' in response.text
    assert 'not supported' in response.text

@pytest.mark.asyncio
async def test_compatible_provider_reasoning_deltas(monkeypatch):
    from app import provider as module
    import httpx
    lines = [
        {'choices':[{'delta':{'reasoning':'Check '}}]},
        {'choices':[{'delta':{'reasoning_content':'the evidence.'}}]},
        {'choices':[{'delta':{'content':'Answer.'}}]},
    ]
    body = ''.join(f'data: {json.dumps(obj)}\n\n' for obj in lines) + 'data: [DONE]\n\n'
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=body))
    original = module.httpx.AsyncClient
    monkeypatch.setattr(module.httpx, 'AsyncClient', lambda *a, **kw: original(transport=transport))
    from app.db import Provider
    p=Provider(name='mock',base_url='http://localhost:1234/v1')
    out=[item async for item in module.stream_reasoning_completion(p, {'model':'test','messages':[], 'stream':True})]
    assert out==[
        {'kind':'reasoning','text':'Check '},
        {'kind':'reasoning','text':'the evidence.'},
        {'kind':'text','text':'Answer.'},
    ]


@pytest.mark.asyncio
async def test_native_payload_and_reasoning_stream(monkeypatch):
    from app import provider as module
    import httpx
    events=[
        {'type':'reasoning.delta','content':'Working...'},
        {'type':'message.delta','content':'Final answer'},
        {'type':'chat.end'},
    ]
    body=''.join(f'data: {json.dumps(v)}\n\n' for v in events)
    requests=[]
    def handler(req):
        requests.append(json.loads(req.content))
        return httpx.Response(200,text=body)
    transport=httpx.MockTransport(handler)
    original=module.httpx.AsyncClient
    monkeypatch.setattr(module.httpx,'AsyncClient',lambda *a,**kw: original(transport=transport))
    from app.db import Provider
    p=Provider(name='mock',base_url='http://127.0.0.1:1234/v1', kind='lm_studio')
    payload={'model':'test','messages':[{'role':'system','content':'Be concise'},
        {'role':'user','content':'First question'}, {'role':'assistant','content':'First answer'},
        {'role':'user','content':'Follow-up'}]}
    out=[part async for part in module.stream_lm_studio_reasoning(p,payload,'on')]
    assert out==[{'kind':'reasoning','text':'Working...'},{'kind':'text','text':'Final answer'}]
    assert requests[0]['reasoning']=='on'
    assert 'USER:\nFirst question' in requests[0]['input'][0]['content']
    assert requests[0]['system_prompt']=='Be concise'
    assert requests[0]['store'] is False
