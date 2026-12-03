"""Tool protocol + permissions regression tests. No live model needed."""
import importlib
import json
import pytest
from local_client import LocalTestClient as TestClient


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_CHAT_DB', str(tmp_path / 'test.db'))
    import app.db as db
    import app.tools as tools
    import app.main as main
    importlib.reload(db)
    importlib.reload(tools)
    importlib.reload(main)
    with TestClient(main.app) as client:
        yield client, main, tools


def test_registration_and_safe_tools(app_client):
    client, main, tools = app_client
    definitions = client.get('/api/tools').json()
    assert {'calculator', 'local_datetime', 'find_in_documents'} <= {t['name'] for t in definitions}
    schema = tools.schemas(['calculator'])[0]['function']['parameters']
    assert schema['required'] == ['expression']
    assert tools.execute('calculator', '{"expression":"(10 + 5) * 2"}', ['calculator'], conversation_id=1)['result'] == 30
    with pytest.raises(tools.ToolError):
        tools.execute('calculator', '{"expression":"1+1"}', [], conversation_id=1)
    with pytest.raises(tools.ToolError):
        tools.execute('calculator', '{"expression":"1+1", "unexpected":42}', ['calculator'], conversation_id=1)
    # Explicitly test compatibility with Pydantic versions that do not support
    # passing extra=... to BaseModel.model_validate().
    assert 'timezone' in tools.execute('local_datetime', '{"timezone":"UTC"}', ['local_datetime'], conversation_id=1)

    with pytest.raises(tools.ToolError):
        tools.execute('calculator', '{"expression":"__import__(\"os\")"}', ['calculator'], conversation_id=1)


def test_tools_per_conversation_and_persistence(app_client):
    client, main, tools = app_client
    cid = client.post('/api/conversations', json={'model':'gemma'}).json()['id']
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['enabled_tools'] == []
    r = client.patch(f'/api/conversations/{cid}', json={'enabled_tools':['calculator','local_datetime']})
    assert r.status_code == 200
    assert r.json()['enabled_tools'] == ['calculator','local_datetime']
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['enabled_tools'] == ['calculator','local_datetime']
    assert client.patch(f'/api/conversations/{cid}', json={'enabled_tools':['nonexistent']}).status_code == 422
    assert client.patch(f'/api/conversations/{cid}', json={'enabled_tools':['calculator','calculator']}).status_code == 422
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['enabled_tools'] == ['calculator','local_datetime']


def test_stream_tool_round_trip_and_saved_events(app_client, monkeypatch):
    client, main, tools = app_client
    cid = client.post('/api/conversations', json={'model':'gemma','enabled_tools':['calculator']}).json()['id']
    calls = []
    async def fake_provider(provider, payload):
        calls.append(payload)
        if len(calls) == 1:
            assert len(payload['tools']) == 1
            assert payload['tools'][0]['function']['name'] == 'calculator'
            yield {'kind':'tool_calls','calls':[{'id':'call_123', 'type':'function', 'function':{'name':'calculator','arguments':'{"expression":"2*(3+4)"}'}}]}
        else:
            assert payload['messages'][-1]['role'] == 'tool'
            assert payload['messages'][-1]['tool_call_id'] == 'call_123'
            assert json.loads(payload['messages'][-1]['content'])['data']['result'] == 14
            yield {'kind':'text','text':'The answer is 14.'}
    monkeypatch.setattr(main, 'stream_tool_completion',fake_provider)
    r = client.post(f'/api/conversations/{cid}/send',json={'content':'Calculate 2*(3+4)'})
    assert r.status_code == 200 and 'event: tool_started' in r.text
    assert 'event: tool_completed' in r.text and 'event: completed' in r.text
    assert len(calls)==2
    msg = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert msg['content']=='The answer is 14.'
    assert msg['tool_events'][0]['name']=='calculator'
    assert msg['tool_events'][0]['result']['data']['result'] == 14


def test_document_tool_is_scoped_to_conversation(app_client):
    client, main, tools = app_client
    one = client.post('/api/conversations',json={'model':'gemma'}).json()['id']
    two = client.post('/api/conversations',json={'model':'gemma'}).json()['id']
    client.post(f'/api/conversations/{one}/documents?mode=direct', files={'file':('notes.txt', b'The secret identifier is XYPHOS-99', 'text/plain')})
    first = tools.execute('find_in_documents',json.dumps({'query':'XYPHOS-99'}),['find_in_documents'],conversation_id=one)
    second = tools.execute('find_in_documents',json.dumps({'query':'XYPHOS-99'}),['find_in_documents'],conversation_id=two)
    assert len(first['matches'])==1 and second['matches']==[]


def test_existing_chat_unchanged_without_enabled_tools(app_client, monkeypatch):
    client, main, tools = app_client
    cid = client.post('/api/conversations', json={'model':'gemma'}).json()['id']
    async def fake_text(provider,payload):
        assert 'tools' not in payload
        yield 'Hello'
    monkeypatch.setattr(main,'stream_reasoning_completion',fake_text)
    response = client.post(f'/api/conversations/{cid}/send',json={'content':'Hi'})
    assert 'event: completed' in response.text


def test_calculator_power_bounds(app_client):
    _, _, tools = app_client
    assert tools.execute('calculator', '{"expression":"5**15"}', ['calculator'], conversation_id=1)['result'] == 30517578125
    assert tools.execute('calculator', '{"expression":"2**20"}', ['calculator'], conversation_id=1)['result'] == 1048576
    for expression in ('10**1000', '2**100000000', '0**-1'):
        with pytest.raises(tools.ToolError):
            tools.execute('calculator', json.dumps({'expression': expression}), ['calculator'], conversation_id=1)
