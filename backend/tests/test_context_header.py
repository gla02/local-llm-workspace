"""Regression checks for the conversation-header context summary."""
from test_chat import setup_app  # noqa: F401


def test_trimmed_message_count_is_saved_without_deleting_history(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations', json={
        'model': 'demo', 'context_budget': 2048, 'max_tokens': 256,
    }).json()['id']

    async def generate(_, payload):
        yield {'kind': 'text', 'text': 'OK'}
        yield {'kind': 'usage', 'input_tokens': 377, 'output_tokens': 6, 'origin': 'provider'}

    monkeypatch.setattr(main, 'stream_reasoning_completion', generate)
    for i in range(4):
        response = client.post(f'/api/conversations/{cid}/send', json={
            'content': f'Message {i} ' + 'x' * 1900,
        })
        assert 'event: completed' in response.text, response.text

    detail = client.get(f'/api/conversations/{cid}').json()
    assert len(detail['messages']) == 8
    last = detail['messages'][-1]
    assert last['omitted_messages'] > 0
    assert last['omitted_messages'] % 2 == 0
    assert last['omitted_sources'] == 0
    assert last['token_usage'][-1]['input_tokens'] == 377
    assert last['request_context_budget'] == 2048
    # No trimming of persisted history, only request assembly.
    assert len(detail['messages']) == 8


def test_stats_are_optional_and_count_only_retrieval_omissions(setup_app):
    _, _, main = setup_app
    sources = [
        {'reference':'S1','filename':'doc.txt','start_line':1,'end_line':50,'excerpt':'X'*3000},
        {'reference':'S2','filename':'doc.txt','start_line':51,'end_line':100,'excerpt':'Y'*3000},
    ]
    messages = [
        {'role':'system','content':main.retrieval_context(sources)},
        {'role':'user','content':'Where is the answer?'},
    ]
    stats = {}
    selected = main.fit_context_budget(messages, 2048, 256, sources, stats=stats)
    assert stats['omitted_messages'] == 0
    assert stats['omitted_sources'] >= 1
    assert len(sources) < 2
    assert selected[-1]['role'] == 'user'


def test_default_context_counters_are_zero(setup_app, monkeypatch):
    client, _, main = setup_app
    cid = client.post('/api/conversations',json={'model':'demo'}).json()['id']
    async def provider(_, payload):
        yield 'Hi'
    monkeypatch.setattr(main,'stream_reasoning_completion',provider)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send',json={'content':'Hello'}).text
    message = client.get(f'/api/conversations/{cid}').json()['messages'][-1]
    assert message['omitted_messages'] == 0
    assert message['omitted_sources'] == 0
    assert message['request_context_budget'] is None
