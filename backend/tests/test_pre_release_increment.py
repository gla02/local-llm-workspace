"""Regression coverage for Ollama context, multimodal editing and RAG control."""
import io
import pytest
from PIL import Image
from test_chat import setup_app  # noqa: F401


def png(color):
    stream = io.BytesIO()
    Image.new('RGB', (10, 10), color).save(stream, format='PNG')
    return stream.getvalue()


def upload(client, cid, color):
    return client.post(f'/api/conversations/{cid}/images', files={'file': ('image.png', png(color), 'image/png')}).json()


def test_edit_image_only_and_replace_attachments(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={'model':'vision'}).json()['id']
    original = upload(client, cid, 'red')
    async def fake_stream(provider, payload):
        yield 'OK'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send', json={
        'content':'', 'image_ids':[original['id']]}).text
    message = client.get(f'/api/conversations/{cid}').json()['messages'][0]
    new_image = upload(client, cid, 'blue')
    changed = client.patch(f'/api/conversations/{cid}/messages/{message["id"]}', json={
        'content':'', 'image_ids':[new_image['id']]})
    assert changed.status_code == 200, changed.text
    assert [i['id'] for i in changed.json()['images']] == [new_image['id']]
    assert client.get(original['url']).status_code == 404
    assert client.get(new_image['url']).status_code == 200
    assert len(client.get(f'/api/conversations/{cid}').json()['messages']) == 1
    invalid = client.patch(f'/api/conversations/{cid}/messages/{message["id"]}', json={
        'content':'', 'image_ids':[]})
    assert invalid.status_code == 422
    assert client.get(new_image['url']).status_code == 200


def test_edit_image_ownership_is_checked_before_changes(setup_app, monkeypatch):
    client, _, main = setup_app
    ids = [client.post('/api/conversations',json={'model':'vision'}).json()['id'] for _ in range(2)]
    a,b = ids
    first = upload(client,a,'red')
    foreign = upload(client,b,'blue')
    async def fake_stream(provider,payload): yield 'OK'
    monkeypatch.setattr(main,'stream_reasoning_completion',fake_stream)
    client.post(f'/api/conversations/{a}/send',json={'content':'hello','image_ids':[first['id']]})
    message_id = client.get(f'/api/conversations/{a}').json()['messages'][0]['id']
    bad = client.patch(f'/api/conversations/{a}/messages/{message_id}',json={'content':'bad','image_ids':[foreign['id']]})
    assert bad.status_code == 422
    good = client.get(f'/api/conversations/{a}').json()['messages'][0]
    assert good['content']=='hello' and good['images'][0]['id']==first['id']


def test_rag_off_skips_retrieval_and_can_be_reenabled(setup_app,monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations',json={'model':'chat'}).json()['id']
    cfg={'base_url':'http://localhost:1234/v1','model':'demo'}
    client.put('/api/embeddings/config',json=cfg)
    client.post(f'/api/conversations/{cid}/documents?mode=searchable',files={'file':('notes.txt',b'Copper Fir is our secret name','text/plain')})
    async def fake_embed(config,texts): return [[1.,0.] for _ in texts]
    monkeypatch.setattr(main,'embed_texts',fake_embed)
    import app.retrieval as retrieval
    monkeypatch.setattr(retrieval,'embed_texts',fake_embed)
    assert client.post(f'/api/conversations/{cid}/documents/index').status_code==200
    captured=[]
    async def fake_stream(provider,payload):
        captured.append(str(payload));yield 'OK'
    monkeypatch.setattr(main,'stream_reasoning_completion',fake_stream)
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['rag_mode']=='always'
    assert client.patch(f'/api/conversations/{cid}',json={'rag_mode':'off'}).status_code==200
    off=client.post(f'/api/conversations/{cid}/send',json={'content':'What is our codename?'})
    assert 'event: sources' not in off.text
    assert 'Copper Fir' not in captured[-1]
    assert client.patch(f'/api/conversations/{cid}',json={'rag_mode':'always'}).status_code==200
    on=client.post(f'/api/conversations/{cid}/send',json={'content':'What is our codename?'})
    assert 'event: sources' in on.text
    assert 'Copper Fir' in captured[-1]


@pytest.mark.asyncio
async def test_ollama_management_inspection_and_preload(monkeypatch):
    from app import ollama_management as management
    from types import SimpleNamespace
    import httpx
    provider=SimpleNamespace(kind='ollama',base_url='http://127.0.0.1:11434/v1',api_key_env=None)
    class Response:
        def __init__(self,obj): self.obj=obj
        def raise_for_status(self): pass
        def json(self): return self.obj
    state={'ctx':8192}
    calls=[]
    class FakeClient:
        def __init__(self,*args,**kwargs):pass
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def get(self,url):return Response({'models':[{'name':'gemma4:e4b','context_length':state['ctx']}]})
        async def post(self,url,json):
            calls.append((url,json))
            if url.endswith('/api/show'):return Response({'model_info':{'gemma4.context_length':262144}})
            if url.endswith('/api/generate'):
                state['ctx']=json['options']['num_ctx'];return Response({'done':True})
            raise AssertionError(url)
    monkeypatch.setattr(httpx,'AsyncClient',FakeClient)
    before=await management.inspect_context(provider,'gemma4:e4b')
    assert before['context_length']==8192
    with pytest.raises(management.OllamaManagementError,match='maximum'):
        await management.preload_context(provider,'gemma4:e4b',300000)
    after=await management.preload_context(provider,'gemma4:e4b',32768)
    assert after['context_length']==32768
    assert any(url.endswith('/api/generate') for url,_ in calls)
