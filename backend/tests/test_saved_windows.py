from test_chat import setup_app
import pytest


def test_saved_ollama_window_survives_requests_and_clear(setup_app, monkeypatch):
    client, db, main = setup_app
    p = client.post('/api/providers',json={'name':'Ollama','kind':'ollama','base_url':'http://127.0.0.1:11434/v1'}).json()['id']
    async def preload(provider,model,length): return {'context_length':length,'loaded':True,'model':model}
    async def inspect(provider,model): return {'context_length':16384}
    monkeypatch.setattr(main,'preload_ollama_context',preload)
    monkeypatch.setattr(main,'inspect_ollama_context',inspect)
    assert client.post(f'/api/providers/{p}/ollama/context',json={'model':'gemma','context_length':16384}).status_code==200
    assert client.get(f'/api/providers/{p}/window-preference?model=gemma').json()=={'context_length':16384}
    assert client.get(f'/api/providers/{p}/window-preference?model=other').json()=={'context_length':None}
    calls=[]
    async def native(provider,payload,length):
        calls.append(length);yield {'kind':'text','text':'OK'}
    monkeypatch.setattr(main,'stream_ollama_native',native)
    cid=client.post('/api/conversations',json={'model':'gemma','provider_id':p}).json()['id']
    for prompt in ['one','two']:
        assert 'event: completed' in client.post(f'/api/conversations/{cid}/send',json={'content':prompt}).text
    assert calls==[16384,16384]
    assert client.delete(f'/api/providers/{p}/window-preference?model=gemma').status_code==204
    async def compatible(provider,payload): yield 'OK'
    monkeypatch.setattr(main,'stream_reasoning_completion',compatible)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send',json={'content':'three'}).text
    assert calls==[16384,16384]


def test_restore_lm_window(setup_app,monkeypatch):
    client,db,main=setup_app
    p=client.get('/api/providers').json()[0]['id']
    state={'length':None}
    async def reload(provider,key,length,expected):
        state['length']=length;return {'context_length':length}
    async def inspect(provider):
        return [{'key':'gemma','loaded_instances':[] if state['length'] is None else [{'id':'gemma','context_length':state['length']}]}]
    monkeypatch.setattr(main,'reload_lm_model',reload);monkeypatch.setattr(main,'list_lm_models',inspect)
    assert client.post(f'/api/providers/{p}/lm-studio/reload',json={'model_key':'gemma','context_length':8192}).status_code==200
    state['length']=None
    async def compatible(provider,payload):
        assert state['length']==8192;yield 'OK'
    monkeypatch.setattr(main,'stream_reasoning_completion',compatible)
    cid=client.post('/api/conversations',json={'model':'gemma','provider_id':p}).json()['id']
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send',json={'content':'hi'}).text


def test_native_payload_images_and_tools():
    from app.provider import ollama_chat_payload
    payload={'model':'gemma','_ollama_think':True,'max_tokens':300,'temperature':0.3,'messages':[
        {'role':'user','content':[{'type':'text','text':'hi'},{'type':'image_url','image_url':{'url':'data:image/png;base64,AAAA'}}]},
        {'role':'assistant','content':None,'thinking':'Need calculator','tool_calls':[{'id':'a','function':{'name':'calculator','arguments':'{"expression":"2+2"}'}}]},
        {'role':'tool','tool_call_id':'a','content':'4'}]}
    result=ollama_chat_payload(payload,16384)
    assert result['options']=={'num_ctx':16384,'temperature':0.3,'num_predict':300}
    assert result['think'] is True
    assert result['messages'][0]['images']==['AAAA']
    assert result['messages'][1]['thinking']=='Need calculator'
    assert result['messages'][1]['tool_calls'][0]['function']['arguments']=={'expression':'2+2'}
    assert result['messages'][2]['tool_name']=='calculator'


@pytest.mark.asyncio
async def test_native_stream_protocol(monkeypatch):
    import httpx,json
    from types import SimpleNamespace
    from app.provider import stream_ollama_native
    events=[{'message':{'thinking':'test'}},{'message':{'tool_calls':[{'function':{'name':'calculator','arguments':{'expression':'2+2'}}}]}},{'done':True,'prompt_eval_count':14,'eval_count':9}]
    class FakeResponse:
        status_code=200
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def aiter_lines(self):
            for item in events:yield json.dumps(item)
    class FakeClient:
        def __init__(self,*args,**kwargs):pass
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        def stream(self,method,url,**kwargs):
            assert url.endswith('/api/chat') and kwargs['json']['options']['num_ctx']==8192
            return FakeResponse()
    monkeypatch.setattr(httpx,'AsyncClient',FakeClient)
    p=SimpleNamespace(kind='ollama',base_url='http://localhost:11434/v1',api_key_env=None)
    out=[part async for part in stream_ollama_native(p,{'model':'gemma','messages':[]},8192)]
    assert [x['kind'] for x in out]==['reasoning','usage','tool_calls']
    assert out[1]['input_tokens']==14
    assert out[2]['calls'][0]['function']['name']=='calculator'
