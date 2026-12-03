"""Exercise the local API boundary using realistic loopback ASGI metadata.

Wrap the scope rather than depending on newer Starlette's TestClient(client=)
argument; keep compatibility with the project's declared FastAPI minimum.
"""
from fastapi.testclient import TestClient


class LocalTestClient(TestClient):
    def __init__(self, app, *, client_host='127.0.0.1', headers=None, **kwargs):
        async def local_app(scope, receive, send):
            if scope['type'] == 'http':
                scope = {**scope, 'client': (client_host, 43210)}
            await app(scope, receive, send)
        super().__init__(local_app, base_url=kwargs.pop('base_url', 'http://127.0.0.1:8000'),
                         headers={'X-Local-LLM-Chat': '1'} if headers is None else headers,
                         **kwargs)
