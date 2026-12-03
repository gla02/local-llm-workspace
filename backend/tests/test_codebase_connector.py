"""Connector contract tests; fake index data isolates the optional dependency."""
import importlib
import json
import pytest
from local_client import LocalTestClient as TestClient

@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_CHAT_DB', str(tmp_path/'chat.db'))
    import app.db as db
    import app.tools as tools
    import app.main as main
    importlib.reload(db); importlib.reload(tools); importlib.reload(main)
    with TestClient(main.app) as client:
        yield client, tools


def test_absent_optional_package(env, monkeypatch, tmp_path):
    client, tools = env
    monkeypatch.setattr(tools.codebase, 'availability', lambda: (False, 'Not installed'))
    defs = client.get('/api/tools').json()
    assert len([d for d in defs if d.get('integration') == 'codebase_indexer' and not d['available']]) == 4
    assert tools.schemas(['calculator','inspect_source'])[0]['function']['name']=='calculator'
    assert len(tools.schemas(['calculator','inspect_source']))==1
    cid=client.post('/api/conversations',json={}).json()['id']
    root=tmp_path/'project'; root.mkdir()
    assert client.patch(f'/api/conversations/{cid}',json={'repository_root':str(root)}).status_code==200
    assert client.patch(f'/api/conversations/{cid}',json={'enabled_tools':['inspect_source']}).status_code==422
    assert tools.execute('calculator','{"expression":"2+2"}',['calculator'],conversation_id=cid)['result']==4


def test_authorization_search_inspect_and_revoke(env, monkeypatch, tmp_path):
    client, tools=env
    monkeypatch.setattr(tools.codebase,'availability',lambda:(True,'Installed'))
    root=tmp_path/'project';root.mkdir();(root/'a.py').write_text('def hello():\n    return 42\n',encoding='utf-8')
    other=tmp_path/'other.py';other.write_text('SECRET')
    data={'project':{'name':'project'},'paths':['a.py'],'modules':[{'path':'a.py','summary':'Example','classes':[],'functions':[{'name':'hello','signature':'hello()','line':1,'end_line':2,'kind':'function','summary':None}]}],'errors':[],'skipped_large_files':0}
    calls=[]
    def build(path):
        calls.append(path); return {**data, 'fingerprints':{'a.py':tools.codebase.fingerprint(root/'a.py')}}
    monkeypatch.setattr(tools.codebase,'build',build)
    cid=client.post('/api/conversations',json={}).json()['id']; cid2=client.post('/api/conversations',json={}).json()['id']
    names=list(tools.codebase.NAMES)
    assert client.patch(f'/api/conversations/{cid}',json={'enabled_tools':names}).status_code==422
    assert client.patch(f'/api/conversations/{cid}',json={'repository_root':str(root)}).status_code==200
    assert client.patch(f'/api/conversations/{cid}',json={'enabled_tools':names}).status_code==200
    def run(name, **args): return tools.execute(name,json.dumps(args),names,conversation_id=cid)
    assert run('search_symbols',query='hello')['matches'][0]['path']=='a.py'
    assert run('get_project_tree')['total']==1
    assert len(calls)==1
    assert run('inspect_source',path='a.py')['lines'][1]['text']=='    return 42'
    for path in ('../other.py',str(other)):
        with pytest.raises(tools.ToolError): run('inspect_source',path=path)
    with pytest.raises(tools.ToolError): tools.execute('index_repository','{}',names,conversation_id=cid2)
    assert run('index_repository')['modules']==1
    assert len(calls)==2
    (root/'a.py').write_text('def hello():\n    return 123456\n',encoding='utf-8')
    with pytest.raises(tools.ToolError, match='changed since indexing'): run('inspect_source',path='a.py')
    run('index_repository')
    assert run('inspect_source',path='a.py')['lines'][1]['text']=='    return 123456'
    (root/'a.py').unlink()
    try: (root/'a.py').symlink_to(other)
    except OSError: pass
    else:
        with pytest.raises(tools.ToolError): run('inspect_source',path='a.py')
    assert client.patch(f'/api/conversations/{cid}',json={'repository_root':None}).status_code==200
    with pytest.raises(tools.ToolError): run('index_repository')
    assert client.get(f'/api/conversations/{cid}').json()['conversation']['enabled_tools']==[]


def test_real_package_when_installed(tmp_path):
    from app import codebase_connector as c
    if not c.availability()[0]: pytest.skip('Optional Codebase Indexer 0.1.0 not installed')
    root=tmp_path/'sample';root.mkdir()
    (root/'example.py').write_text('def hello():\n    return 42\n',encoding='utf-8')
    (root/'ignored.py').write_text('def ignore(): pass',encoding='utf-8')
    (root/'.gitignore').write_text('ignored.py\n',encoding='utf-8')
    outside=tmp_path/'outside.py';outside.write_text('def secret(): pass',encoding='utf-8')
    try: (root/'link.py').symlink_to(outside)
    except OSError: pass
    data=c.build(str(root.resolve()))
    assert data['paths']==['example.py']
    assert next(c.symbols(data))['qualified_name']=='hello'
    assert not (root/'codebase-index').exists()
