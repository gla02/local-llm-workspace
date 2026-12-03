import io
import base64
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from test_chat import setup_app  # reuse isolated fixture


def png_bytes():
    file = io.BytesIO()
    Image.new('RGB', (12, 14), (30, 60, 90)).save(file, format='PNG')
    return file.getvalue()


def test_image_message_and_regeneration(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'vision-model'}).json()['id']
    uploaded = client.post(f'/api/conversations/{cid}/images', files={'file': ('photo.png', png_bytes(), 'image/png')})
    assert uploaded.status_code == 201, uploaded.text
    image = uploaded.json()
    assert client.get(image['url']).headers['content-type'].startswith('image/png')

    seen = []
    async def fake_stream(provider, payload):
        seen.append(payload)
        yield 'It is a small picture.'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    result = client.post(f'/api/conversations/{cid}/send', json={'content': 'Describe it', 'image_ids': [image['id']]})
    assert 'event: completed' in result.text
    parts = seen[0]['messages'][-1]['content']
    assert parts[0] == {'type': 'text', 'text': 'Describe it'}
    assert parts[1]['type'] == 'image_url'
    encoded = parts[1]['image_url']['url'].split(',', 1)[1]
    assert base64.b64decode(encoded) == png_bytes()
    detail = client.get(f'/api/conversations/{cid}').json()
    assert detail['messages'][0]['images'][0]['id'] == image['id']
    assert len(detail['messages']) == 2

    client.post(f'/api/conversations/{cid}/regenerate')
    assert len(client.get(f'/api/conversations/{cid}').json()['messages']) == 2
    assert seen[1]['messages'][-1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert client.delete(f'/api/conversations/{cid}').status_code == 204
    assert client.get(image['url']).status_code == 404


def test_invalid_image_and_conversation_ownership(setup_app, monkeypatch):
    client, db, main = setup_app
    a = client.post('/api/conversations', json={'model': 'vision-model'}).json()['id']
    b = client.post('/api/conversations', json={'model': 'vision-model'}).json()['id']
    rejected = client.post(f'/api/conversations/{a}/images', files={'file': ('bad.png', b'not an image', 'image/png')})
    assert rejected.status_code == 422
    image = client.post(f'/api/conversations/{a}/images', files={'file': ('ok.png', png_bytes(), 'image/png')}).json()
    assert client.get(f'/api/conversations/{b}/images/{image["id"]}').status_code == 404
    result = client.post(f'/api/conversations/{b}/send', json={'content': 'wrong conversation', 'image_ids': [image['id']]})
    assert result.status_code == 422
    result = client.post(f'/api/conversations/{a}/send', json={'content': '', 'image_ids': [image['id'], image['id']]})
    assert result.status_code == 422


def test_image_only_and_edit_cleanup(setup_app, monkeypatch):
    client, db, main = setup_app
    cid = client.post('/api/conversations', json={'model': 'vision-model'}).json()['id']
    image = client.post(f'/api/conversations/{cid}/images', files={'file': ('photo.png', png_bytes(), 'image/png')}).json()
    async def fake_stream(provider, payload):
        assert payload['messages'][-1]['content'][0]['type'] == 'image_url'
        yield 'Image response'
    monkeypatch.setattr(main, 'stream_reasoning_completion', fake_stream)
    assert 'event: completed' in client.post(f'/api/conversations/{cid}/send', json={'content': '', 'image_ids': [image['id']]}).text
    assert client.get(f'/api/conversations/{cid}').json()['messages'][0]['images']
    client.delete(f'/api/conversations/{cid}')


def test_reuploaded_image_has_fresh_url(setup_app):
    client, _, _ = setup_app
    cid = client.post('/api/conversations', json={'model': 'vision-model'}).json()['id']
    first = client.post(f'/api/conversations/{cid}/images', files={'file': ('one.png', png_bytes(), 'image/png')}).json()
    assert client.delete(f'/api/conversations/{cid}/images/{first["id"]}').status_code == 204
    second = client.post(f'/api/conversations/{cid}/images', files={'file': ('two.png', png_bytes(), 'image/png')}).json()
    assert first['url'] != second['url']
    assert client.get(second['url']).status_code == 200
