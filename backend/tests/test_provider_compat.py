"""Provider settings translation and schema migration, no real inference needed."""
import importlib
import json
import sqlite3
import sys
from types import SimpleNamespace
import pytest

from app.provider_compat import prepare_generation, ollama_thinking, ollama_native_url, ProviderCompatibilityError


def provider(kind, url='http://127.0.0.1:11434/v1'):
    return SimpleNamespace(kind=kind, name='Test', base_url=url, api_key_env=None)


@pytest.mark.asyncio
async def test_openai_output_tokens_and_reasoning_tool_calls():
    p={'model':'gpt','messages':[],'max_tokens':1024,'stream':True,'tools':[{'type':'function'}]}
    route=await prepare_generation(provider('openai'),p,'high',True)
    assert p['max_completion_tokens'] == 1024 and 'max_tokens' not in p
    assert p['reasoning_effort']=='high' and not route.notice


@pytest.mark.asyncio
async def test_generic_never_assumes_reasoning_protocol():
    p={'model':'test','messages':[],'max_tokens':10}
    route=await prepare_generation(provider('generic'),p,'off',True)
    assert route.notice['effective_reasoning_mode']=='default'
    assert 'reasoning_effort' not in p and p['max_tokens']==10


@pytest.mark.asyncio
async def test_ollama_can_use_thinking_and_tools_in_same_chat_request(monkeypatch):
    from app import provider_compat as pc
    async def caps(prov,model):
        return {'options':['low','medium','high'],'default':'medium','reported':True}
    monkeypatch.setattr(pc,'ollama_thinking',caps)
    p={'model':'ollama-test','messages':[],'tools':[{'type':'function'}],'max_tokens':2048}
    route=await prepare_generation(provider('ollama'),p,'low',True)
    assert p['reasoning_effort']=='low'
    assert p['max_tokens']==2048 and not route.notice and not route.native_lm_studio


@pytest.mark.asyncio
async def test_ollama_boolean_reasoning_mapping_and_fallback(monkeypatch):
    from app import provider_compat as pc
    async def caps(prov,model):
        return {'options':['on','off'],'default':'on','reported':True}
    monkeypatch.setattr(pc,'ollama_thinking',caps)
    payload={'model':'test'}
    await prepare_generation(provider('ollama'),payload,'off',True)
    assert payload['reasoning_effort']=='none'
    payload={'model':'test'}
    await prepare_generation(provider('ollama'),payload,'on',True)
    assert payload['reasoning_effort']=='high'
    payload={'model':'test'}
    route=await prepare_generation(provider('ollama'),payload,'medium',True)
    assert route.notice and 'reasoning_effort' not in payload


@pytest.mark.asyncio
async def test_ollama_native_show_parsing(monkeypatch):
    from app import provider_compat as pc
    import httpx
    seen=[]
    def handler(req):
        seen.append((req.url.path,json.loads(req.content)))
        return httpx.Response(200,json={'thinking':{'values':[True,False],'default':True}})
    client=httpx.AsyncClient
    monkeypatch.setattr(pc.httpx,'AsyncClient',lambda *a,**kw:client(transport=httpx.MockTransport(handler)))
    result=await ollama_thinking(provider('ollama'), 'gemma4:test')
    assert result['options']==['off','on']
    assert result['default']=='on'
    assert seen==[('/api/show',{'model':'gemma4:test'})]


def test_native_ollama_inspection_is_local_only():
    assert ollama_native_url(provider('ollama'))=='http://127.0.0.1:11434'
    for url in ['https://example.org/v1','http://192.168.1.2:11434/v1','http://localhost:11434/nope','http://user:pass@localhost:11434/v1']:
        with pytest.raises(ProviderCompatibilityError):
            ollama_native_url(provider('ollama',url))


def test_provider_kind_migration_and_api(tmp_path, monkeypatch):
    file=tmp_path/'legacy.db'
    conn=sqlite3.connect(file)
    conn.execute('CREATE TABLE providers (id INTEGER PRIMARY KEY, name VARCHAR(120), base_url VARCHAR(500), api_key_env VARCHAR(120))')
    conn.execute('INSERT INTO providers (id,name,base_url) VALUES (1,?,?)',('LM Test','http://127.0.0.1:1234/v1'))
    conn.commit(); conn.close()
    monkeypatch.setenv('LLM_CHAT_DB',str(file))
    for name in list(sys.modules):
        if name == 'app' or name.startswith('app.'):
            del sys.modules[name]
    main=importlib.import_module('app.main')
    from local_client import LocalTestClient as TestClient
    with TestClient(main.app) as client:
        providers=client.get('/api/providers').json()
        assert providers[0]['kind']=='lm_studio'
        created=client.post('/api/providers',json={'name':'Ollama','kind':'ollama','base_url':'http://127.0.0.1:11434/v1'})
        assert created.status_code==201
        pid=created.json()['id']
        assert client.get(f'/api/providers/{pid}/lm-studio/models').status_code==422
        changed=client.patch(f'/api/providers/{pid}',json={'kind':'generic'})
        assert changed.json()['kind']=='generic'
        assert client.patch(f'/api/providers/{pid}',json={'kind':'lm_studio'}).status_code==200
        assert client.post('/api/providers',json={'name':'Fake','kind':'lm_studio','base_url':'https://example.org/v1'}).status_code==422
    main.SessionLocal().close()


def test_ollama_explicit_reasoning_with_tools_in_stream(tmp_path, monkeypatch):
    """Confirm the real FastAPI orchestration reuses the translated setting."""
    import importlib
    monkeypatch.setenv('LLM_CHAT_DB', str(tmp_path/'test.db'))
    for name in list(sys.modules):
        if name=='app' or name.startswith('app.'):
            del sys.modules[name]
    main=importlib.import_module('app.main')
    from local_client import LocalTestClient as TestClient
    pc=importlib.import_module('app.provider_compat')
    async def fake_caps(p,m):
        return {'options':['low','medium','high'],'default':'medium','reported':True}
    monkeypatch.setattr(pc,'ollama_thinking',fake_caps)
    calls=[]
    async def fake_model(p,payload):
        assert p.kind == 'ollama'
        calls.append(payload.copy())
        assert payload['reasoning_effort']=='medium'
        assert 'tools' in payload
        if len(calls)==1:
            yield {'kind':'tool_calls','calls':[{'id':'call_a','type':'function',
                'function':{'name':'calculator','arguments':'{"expression":"2+3"}'}}]}
        else:
            yield {'kind':'reasoning','text':'The calculator returned five.'}
            yield {'kind':'text','text':'Five.'}
    monkeypatch.setattr(main,'stream_tool_completion',fake_model)
    with TestClient(main.app) as client:
        p=client.post('/api/providers',json={'kind':'ollama','name':'Ollama','base_url':'http://127.0.0.1:11434/v1'}).json()
        cid=client.post('/api/conversations',json={'provider_id':p['id'], 'model':'example',
            'reasoning_mode':'medium','enabled_tools':['calculator']}).json()['id']
        result=client.post(f'/api/conversations/{cid}/send',json={'content':'What is two plus three?'})
        assert 'event: completed' in result.text
        assert 'reasoning_provider_fallback' not in result.text
        assert len(calls)==2
        saved=client.get(f'/api/conversations/{cid}').json()['messages'][-1]
        assert saved['content']=='Five.'
        assert saved['reasoning_text']=='The calculator returned five.'
        assert saved['tool_events'][0]['result']['data']['result']==5


@pytest.mark.asyncio
async def test_ollama_compatible_stream_reasoning_field(monkeypatch):
    import httpx
    from app import provider as module
    lines=[{'choices':[{'delta':{'reasoning':'Checking'}}]},
           {'choices':[{'delta':{'content':'Done'}}]}]
    body=''.join('data: '+json.dumps(v)+'\n\n' for v in lines)+'data: [DONE]\n\n'
    original=module.httpx.AsyncClient
    monkeypatch.setattr(module.httpx,'AsyncClient',lambda *a,**kw:original(transport=httpx.MockTransport(lambda req:httpx.Response(200,text=body))))
    p=provider('ollama')
    events=[e async for e in module.stream_reasoning_completion(p,{'model':'demo','messages':[]})]
    assert events==[{'kind':'reasoning','text':'Checking'},{'kind':'text','text':'Done'}]
