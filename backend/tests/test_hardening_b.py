"""Regression tests for bounded multi-round inference and embedding consistency."""
import asyncio
import copy
import json
import threading

import httpx
import pytest
from test_tools import app_client  # noqa: F401
from test_chat import setup_app  # noqa: F401


def call(number=1):
    return {'kind':'tool_calls', 'calls':[{'id':f'call_{number}', 'type':'function',
        'function':{'name':'calculator', 'arguments':'{"expression":"2+2"}'}}]}


def test_tool_round_budget_trims_history_and_preserves_protocol(app_client, monkeypatch):
    client, main, tools = app_client
    cid = client.post('/api/conversations', json={'model':'demo','context_budget':2048,'max_tokens':256}).json()['id']
    async def normal(_, payload): yield 'old answer'
    monkeypatch.setattr(main, 'stream_reasoning_completion', normal)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send',json={'content':'old '+ 'x'*3300}).text
    assert client.patch(f'/api/conversations/{cid}',json={'enabled_tools':['calculator']}).status_code==200
    seen=[]
    monkeypatch.setattr(tools, 'execute', lambda *args,**kwargs: {'evidence':'z'*1500})
    async def provider(_, payload):
        seen.append(copy.deepcopy(payload))
        assert main.estimate_request_tokens(payload)+256 <= 2048
        if len(seen)==1: yield call()
        else: yield {'kind':'text','text':'final answer'}
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    result=client.post(f'/api/conversations/{cid}/send',json={'content':'Calculate 2+2'})
    assert 'event: completed' in result.text, result.text
    assert len(seen)==2 and len(seen[0]['messages'])==3
    assert [m['role'] for m in seen[1]['messages']]==['user','assistant','tool']
    assert seen[1]['messages'][-1]['tool_call_id']=='call_1'
    saved=client.get(f'/api/conversations/{cid}').json()['messages']
    assert len(saved)==4 and saved[-1]['omitted_messages']==2
    assert saved[-1]['token_usage'][-1]['input_tokens']==main.estimate_request_tokens(seen[1])


def test_oversized_tool_context_stops_before_upstream(app_client, monkeypatch):
    client,main,tools=app_client
    cid=client.post('/api/conversations',json={'model':'demo','enabled_tools':['calculator'],'context_budget':1024,'max_tokens':256}).json()['id']
    requests=[]
    async def provider(_,payload):
        requests.append(copy.deepcopy(payload))
        yield call()
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    monkeypatch.setattr(tools,'execute',lambda *args,**kwargs:{'evidence':'z'*9000})
    response=client.post(f'/api/conversations/{cid}/send',json={'content':'Calculate'})
    assert 'event: failed' in response.text and 'approximate input budget' in response.text
    assert len(requests)==1
    saved=client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert saved['status']=='interrupted' and len(saved['tool_events'])==1


def test_last_round_requests_answer_without_tools(app_client,monkeypatch):
    client,main,tools=app_client
    cid=client.post('/api/conversations',json={'model':'demo','enabled_tools':['calculator']}).json()['id']
    seen=[]
    worker_threads=[]
    loop_threads=[]
    original=tools.execute
    def run(*a,**kw):
        worker_threads.append(threading.get_ident())
        return original(*a,**kw)
    monkeypatch.setattr(tools,'execute',run)
    async def provider(_,payload):
        loop_threads.append(threading.get_ident())
        seen.append(copy.deepcopy(payload))
        if len(seen)<3: yield call(len(seen))
        else:
            assert 'tools' not in payload and 'tool_choice' not in payload
            assert [m['role'] for m in payload['messages']]==['user','assistant','tool','assistant','tool']
            yield {'kind':'text','text':'Four'}
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'Calculate'})
    assert 'event: completed' in r.text and 'requesting a final answer' in r.text
    assert len(seen)==3 and len(worker_threads)==2
    assert not set(worker_threads)&set(loop_threads)


def test_schema_overhead_is_included_in_initial_budget(app_client,monkeypatch):
    client,main,tools=app_client
    cid=client.post('/api/conversations',json={'model':'demo','enabled_tools':['calculator'],'context_budget':1024,'max_tokens':256}).json()['id']
    invoked=[]
    async def provider(_,payload):
        invoked.append(True)
        yield {'kind':'text','text':'unexpected'}
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    # 2,100 chars fits the message-only input limit of 768, but not with schemas.
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'x'*2100})
    assert 'event: failed' in r.text and not invoked


def test_embedding_indices_and_order(monkeypatch):
    from app import retrieval
    from types import SimpleNamespace
    original=httpx.AsyncClient
    cfg=SimpleNamespace(model='test',base_url='http://localhost/v1',api_key_env=None)
    indices=[1,0]
    def respond(request):
        return httpx.Response(200,json={'data':[{'index':i,'embedding':[float(i),1]} for i in indices]})
    monkeypatch.setattr(retrieval.httpx,'AsyncClient',lambda **kw:original(transport=httpx.MockTransport(respond),**kw))
    assert asyncio.run(retrieval.embed_texts(cfg,['a','b']))==[[0.,1],[1.,1]]
    for invalid in ([0,0],[0,2],[False,1]):
        indices[:]=invalid
        with pytest.raises(retrieval.UpstreamError): asyncio.run(retrieval.embed_texts(cfg,['a','b']))


def test_incompatible_embedding_batches_keep_old_index(setup_app,monkeypatch):
    client,db,main=setup_app
    cid=client.post('/api/conversations',json={'model':'demo'}).json()['id']
    doc=client.post(f'/api/conversations/{cid}/documents?mode=searchable',files={'file':('notes.txt',b'x'*20000,'text/plain')})
    assert doc.status_code==201
    assert client.put('/api/embeddings/config',json={'base_url':'http://localhost:1234/v1','model':'embed'}).status_code==200
    async def good(_,texts): return [[1.,0.] for _ in texts]
    monkeypatch.setattr(main,'embed_texts',good)
    r=client.post(f'/api/conversations/{cid}/documents/index')
    assert r.status_code==200 and r.json()['chunks']>16
    original=r.json()['chunks']; batches=[]
    async def bad(_,texts):
        batches.append(len(texts))
        return [[1.,0.] if len(batches)==1 else [1.,0.,0.] for _ in texts]
    monkeypatch.setattr(main,'embed_texts',bad)
    r=client.post(f'/api/conversations/{cid}/documents/index')
    assert r.status_code==502 and len(batches)==2
    assert client.get(f'/api/conversations/{cid}/documents').json()[0]['indexed_chunks']==original


def test_budget_can_allow_final_answer_without_schemas(app_client,monkeypatch):
    client,main,tools=app_client
    cid=client.post('/api/conversations',json={'model':'demo','enabled_tools':['calculator'],'context_budget':1024,'max_tokens':256}).json()['id']
    seen=[]
    # Choose evidence length so complete tool exchange fits only without schemas.
    result={'evidence':'z'*1800}
    monkeypatch.setattr(tools,'execute',lambda *args,**kwargs:result)
    async def provider(_,payload):
        seen.append(copy.deepcopy(payload))
        assert main.estimate_request_tokens(payload)+256 <=1024
        if len(seen)==1: yield call()
        else:
            assert 'tools' not in payload
            assert payload['messages'][-1]['role']=='tool'
            yield {'kind':'text','text':'Four'}
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'Calculate'})
    assert 'event: completed' in r.text and 'final answer only' in r.text, r.text
    assert len(seen)==2


def test_saved_native_window_final_answer_preserves_tool_history(setup_app, monkeypatch):
    client,db,main=setup_app
    p=client.post('/api/providers',json={'name':'Ollama','kind':'ollama','base_url':'http://127.0.0.1:11434/v1'}).json()['id']
    async def preload(provider,model,length): return {'context_length':length,'loaded':True,'model':model}
    async def inspect(provider,model): return {'context_length':8192}
    monkeypatch.setattr(main,'preload_ollama_context',preload)
    monkeypatch.setattr(main,'inspect_ollama_context',inspect)
    assert client.post(f'/api/providers/{p}/ollama/context',json={'model':'gemma','context_length':8192}).status_code==200
    cid=client.post('/api/conversations',json={'model':'gemma','provider_id':p,'enabled_tools':['calculator'],'context_budget':4096,'max_tokens':512}).json()['id']
    seen=[]
    from app.provider import ollama_chat_payload
    async def native(provider,payload,length):
        assert length==8192
        assert main.estimate_request_tokens(payload)+512<=4096
        seen.append(ollama_chat_payload(payload,length))
        if len(seen)<3:
            yield {'kind':'reasoning','text':'Need a calculation'}
            yield call(len(seen))
        else:
            assert 'tools' not in seen[-1]
            assert seen[-1]['messages'][-1]['tool_name']=='calculator'
            assert seen[-1]['messages'][-2]['thinking']=='Need a calculation'
            yield {'kind':'text','text':'Four'}
    monkeypatch.setattr(main,'stream_ollama_native',native)
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'Calculate'})
    assert 'event: completed' in r.text, r.text
    assert len(seen)==3


def test_document_state_reloaded_before_index_commit(setup_app,monkeypatch):
    client,db,main=setup_app
    cid=client.post('/api/conversations',json={'model':'demo'}).json()['id']
    doc=client.post(f'/api/conversations/{cid}/documents?mode=searchable',files={'file':('notes.txt',b'old content','text/plain')}).json()
    assert client.put('/api/embeddings/config',json={'base_url':'http://localhost:1234/v1','model':'embed'}).status_code==200
    async def changed(_,texts):
        # Simulate another local process modifying the database, bypassing A's API lock.
        with db.SessionLocal() as session:
            session.get(db.ConversationDocument,doc['id']).content='new content'
            session.commit()
        return [[1.,0.] for _ in texts]
    monkeypatch.setattr(main,'embed_texts',changed)
    r=client.post(f'/api/conversations/{cid}/documents/index')
    assert r.status_code==409, r.text
    assert client.get(f'/api/conversations/{cid}/documents').json()[0]['indexed_chunks']==0


@pytest.mark.asyncio
async def test_disconnect_waits_for_tool_worker_before_unlock(app_client,monkeypatch):
    client,main,tools=app_client
    cid=client.post('/api/conversations',json={'model':'demo','enabled_tools':['calculator']}).json()['id']
    started=threading.Event()
    release=threading.Event()
    disconnected=asyncio.Event()
    async def provider(_,payload):
        yield call()
    def blocking(*args,**kwargs):
        started.set()
        if not release.wait(5): raise RuntimeError('Test worker timed out')
        return {'result':4}
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    monkeypatch.setattr(tools,'execute',blocking)
    path=f'/api/conversations/{cid}/send'
    body=json.dumps({'content':'Calculate'}).encode()
    scope={'type':'http','asgi':{'version':'3.0','spec_version':'2.3'},'http_version':'1.1',
        'method':'POST','scheme':'http','path':path,'raw_path':path.encode(),'query_string':b'',
        'root_path':'','client':('127.0.0.1',54321),'server':('127.0.0.1',8000),
        'headers':[(b'host',b'127.0.0.1:8000'),(b'content-type',b'application/json'),
                   (b'x-local-llm-chat',b'1'),(b'content-length',str(len(body)).encode())]}
    received=False
    async def receive():
        nonlocal received
        if not received:
            received=True
            return {'type':'http.request','body':body,'more_body':False}
        await disconnected.wait()
        return {'type':'http.disconnect'}
    async def send(message): pass
    task=asyncio.create_task(main.app(scope,receive,send))
    try:
        assert await asyncio.to_thread(started.wait,3)
        disconnected.set()
        await asyncio.sleep(.05)
        assert not task.done()
        assert client.get(f'/api/conversations/{cid}').status_code==200
        assert client.patch(f'/api/conversations/{cid}',json={'title':'blocked'}).status_code==409
    finally:
        release.set()
        await asyncio.wait_for(task,5)
    assert client.patch(f'/api/conversations/{cid}',json={'title':'unlocked'}).status_code==200


def test_upstream_timeout_is_actionable_and_partial_saved(setup_app,monkeypatch):
    client,db,main=setup_app
    cid=client.post('/api/conversations',json={'model':'demo'}).json()['id']
    async def provider(_,payload):
        yield 'Partial'
        raise httpx.ReadTimeout('Read timed out')
    monkeypatch.setattr(main,'stream_reasoning_completion',provider)
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'Question'})
    assert 'Upstream request timed out' in r.text and 'event: failed' in r.text
    saved=client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert saved['status']=='interrupted' and saved['content']=='Partial'


def test_later_round_source_trimming_keeps_earlier_citation_evidence(app_client,monkeypatch):
    client,main,tools=app_client
    cid=client.post('/api/conversations',json={'model':'demo','enabled_tools':['calculator'],'context_budget':2048,'max_tokens':256}).json()['id']
    doc=client.post(f'/api/conversations/{cid}/documents?mode=searchable',files={'file':('notes.txt',b'evidence','text/plain')}).json()
    client.put('/api/embeddings/config',json={'base_url':'http://localhost:1234/v1','model':'embed'})
    async def embed(_,texts): return [[1.,0.] for _ in texts]
    monkeypatch.setattr(main,'embed_texts',embed)
    assert client.post(f'/api/conversations/{cid}/documents/index').status_code==200
    async def retrieve(*args):
        return [{'reference':f'S{i}','document_id':doc['id'],'filename':'notes.txt',
                 'start_line':i,'end_line':i,'excerpt':'evidence '+str(i)+'x'*1100,'score':1/i} for i in (1,2)]
    monkeypatch.setattr(main,'retrieve',retrieve)
    monkeypatch.setattr(tools,'execute',lambda *a,**kw:{'evidence':'z'*3000})
    seen=[]
    async def provider(_,payload):
        seen.append(copy.deepcopy(payload))
        assert main.estimate_request_tokens(payload)+256<=2048
        if len(seen)==1:
            assert '[S2]' in payload['messages'][0]['content']
            yield {'kind':'text','text':'Earlier evidence [S2]. '}
            yield call()
        else:
            assert '[S1]' in payload['messages'][0]['content'] and '[S2] notes.txt' not in payload['messages'][0]['content']
            yield {'kind':'text','text':'Final evidence [S1].'}
    monkeypatch.setattr(main,'stream_tool_completion',provider)
    r=client.post(f'/api/conversations/{cid}/send',json={'content':'Investigate'})
    assert 'event: completed' in r.text, r.text
    saved=client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert saved['omitted_sources']==1
    assert {s['reference'] for s in saved['sources']}=={'S1','S2'}
