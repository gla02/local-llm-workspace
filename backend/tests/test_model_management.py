import pytest
from app.model_management import ModelManagementError, native_url, list_models, reload_model
from types import SimpleNamespace


def provider(url='http://127.0.0.1:1234/v1'):
    return SimpleNamespace(name='Test', base_url=url, api_key_env=None, kind='lm_studio')


def test_only_local_native_management():
    assert native_url(provider()) == 'http://127.0.0.1:1234/api/v1'
    assert native_url(provider('http://localhost:1234/v1')) == 'http://localhost:1234/api/v1'
    for addr in ['https://example.com/v1', 'http://192.168.1.9:1234/v1', 'http://127.0.0.1:1234/not-v1', 'http://user:pass@localhost:1234/v1']:
        with pytest.raises(ModelManagementError):
            native_url(provider(addr))


@pytest.mark.asyncio
async def test_inspect_and_reload(monkeypatch):
    import app.model_management as m
    calls=[]
    async def fake_request(p, method, path, data=None):
        calls.append((method, path, data))
        if path == '/models':
            return {'models': [
                {'type':'embedding','key':'embed','loaded_instances':[]},
                {'type':'llm','key':'gemma','display_name':'Gemma', 'max_context_length':262144,
                 'loaded_instances':[{'id':'gemma-instance','config':{'context_length':8192}}]},
            ]}
        if path == '/models/unload':
            return {'instance_id':'gemma-instance'}
        if path == '/models/load':
            return {'instance_id':'new-instance','load_config':{'context_length':32768}}
        raise AssertionError(path)
    monkeypatch.setattr(m, 'native_request', fake_request)
    models = await list_models(provider())
    assert models[0]['key']=='gemma'
    assert models[0]['loaded_instances'][0]['context_length']==8192
    with pytest.raises(ModelManagementError, match='changed'):
        await reload_model(provider(), 'gemma', 32768, 'wrong-instance')
    with pytest.raises(ModelManagementError, match='maximum'):
        await reload_model(provider(), 'gemma', 300000, 'gemma-instance')
    assert not any(item[1] == '/models/unload' for item in calls)
    result=await reload_model(provider(), 'gemma', 32768, 'gemma-instance')
    assert result['context_length']==32768
    assert [c[1] for c in calls[-3:]] == ['/models','/models/unload','/models/load']
    assert calls[-1][2]['model']=='gemma'


def test_native_endpoint_rejects_remote_provider(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("LLM_CHAT_DB", str(tmp_path / "chat.db"))
    import app.db as db
    import app.main as main
    importlib.reload(db)
    importlib.reload(main)
    from local_client import LocalTestClient as TestClient
    with TestClient(main.app) as client:
        response=client.post("/api/providers", json={"name":"Remote","base_url":"https://example.com/v1"})
        pid=response.json()["id"]
        result=client.get(f"/api/providers/{pid}/lm-studio/models")
        assert result.status_code==422
        assert "lm studio" in result.json()["detail"].lower()
    return

