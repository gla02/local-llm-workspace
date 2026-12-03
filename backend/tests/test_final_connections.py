from test_chat import setup_app  # noqa: F401


def test_edit_connection_and_protect_referenced_conversations(setup_app):
    client, _, _ = setup_app
    p = client.post('/api/providers', json={'name':'Test','kind':'ollama','base_url':'http://localhost:11434/v1'}).json()
    cid = client.post('/api/conversations', json={'provider_id':p['id'],'model':'test'}).json()['id']
    res = client.patch(f'/api/providers/{p["id"]}', json={'name':'Renamed','base_url':'http://127.0.0.1:11434/v1','api_key_env':'OLLAMA_KEY'})
    assert res.status_code == 200, res.text
    assert res.json()['name']=='Renamed' and res.json()['kind']=='ollama'
    assert res.json()['api_key_env']=='OLLAMA_KEY'
    assert client.patch(f'/api/providers/{p["id"]}',json={'api_key_env':None}).json()['api_key_env'] is None
    bad = client.patch(f'/api/providers/{p["id"]}',json={'kind':'lm_studio','base_url':'https://example.org/v1'})
    assert bad.status_code == 422
    assert client.delete(f'/api/providers/{p["id"]}').status_code == 409
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['provider_id']==p['id']
    assert client.delete(f'/api/conversations/{cid}').status_code == 204
    assert client.delete(f'/api/providers/{p["id"]}').status_code == 204
