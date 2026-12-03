"""Local-only API boundary and single-process mutation coordination.

This is not authentication. Run a single backend worker on loopback; a trusted
local process can still use the API. Browser requests must use the same-origin
frontend proxy and the explicit mutation header. ASGI middleware (rather than
BaseHTTPMiddleware) retains the guard until streaming cleanup has finished.
"""
from ipaddress import ip_address
from threading import Lock
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

LOCAL_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})
LOCAL_PORTS = (8000, 5173, 4173)
HOSTS = frozenset(
    host + suffix
    for host in ('localhost', '127.0.0.1', '[::1]')
    for suffix in ('', *(f':{p}' for p in LOCAL_PORTS))
)
ORIGINS = frozenset(f'http://{h}' for h in HOSTS if any(h.endswith(f':{p}') for p in LOCAL_PORTS))
MUTATION_HEADER = b'x-local-llm-chat'
SAFE_METHODS = frozenset({'GET', 'HEAD', 'OPTIONS'})


def is_local_endpoint(url: str) -> bool:
    """Classify explicit loopback URLs conservatively; never resolve hostnames."""
    try:
        parsed = urlsplit(url)
        # Accessing port also rejects malformed port values.
        _ = parsed.port
        return (parsed.scheme in ('http', 'https') and parsed.hostname in LOCAL_HOSTS
                and parsed.username is None and parsed.password is None)
    except (ValueError, TypeError):
        return False


def is_loopback_peer(scope) -> bool:
    try:
        peer = ip_address(scope['client'][0])
        return peer.is_loopback or bool(getattr(peer, 'ipv4_mapped', None) and peer.ipv4_mapped.is_loopback)
    except (KeyError, TypeError, IndexError, ValueError):
        return False


def mutation_key(path: str) -> int | None:
    """Conversation mutations are exclusive by ID; shared config is global.

    Other conversations may still mutate independently. Treat unrecognized paths
    as global mutations, including creation, provider and embedding configuration.
    """
    parts = path.split('/')
    if len(parts) >= 4 and parts[1:3] == ['api', 'conversations']:
        try:
            return int(parts[3])
        except ValueError:
            pass
    return None


class LocalSecurityMiddleware:
    def __init__(self, app):
        self.app = app
        self._lock = Lock()
        self._active: set[int] = set()
        self._global = False

    def acquire(self, key: int | None) -> bool:
        with self._lock:
            if self._global or (key is None and self._active) or key in self._active:
                return False
            if key is None:
                self._global = True
            else:
                self._active.add(key)
            return True

    def release(self, key: int | None):
        with self._lock:
            if key is None:
                self._global = False
            else:
                self._active.discard(key)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not (scope['path'] == '/api' or scope['path'].startswith('/api/')):
            await self.app(scope, receive, send)
            return
        raw_headers = scope.get('headers', [])

        def values(name):
            return [value.decode('latin-1') for key, value in raw_headers if key.lower() == name]

        async def reject(status, detail):
            await JSONResponse({'detail': detail}, status_code=status,
                               headers={'Cache-Control': 'no-store', 'Cross-Origin-Resource-Policy': 'same-origin'})(scope, receive, send)

        hosts = values(b'host')
        if not is_loopback_peer(scope) or len(hosts) != 1 or hosts[0].lower() not in HOSTS:
            await reject(403, 'Local API accepts only loopback clients and approved local hosts')
            return
        origins = values(b'origin')
        if origins and (len(origins) != 1 or origins[0] not in ORIGINS
                        or origins[0] != f'http://{hosts[0].lower()}'):
            await reject(403, 'Untrusted browser origin')
            return
        fetch_site = values(b'sec-fetch-site')
        if fetch_site and (len(fetch_site) != 1 or fetch_site[0] not in ('same-origin', 'none')):
            await reject(403, 'Cross-origin browser requests are not allowed')
            return

        mutating = scope['method'] not in SAFE_METHODS
        if mutating and values(MUTATION_HEADER) != ['1']:
            await reject(403, 'Missing local application mutation header')
            return
        key = mutation_key(scope['path']) if mutating else None
        if mutating and not self.acquire(key):
            await reject(409, 'Another operation is in progress. Wait for it to finish or cancel generation and retry.')
            return

        async def send_protected(message):
            if message['type'] == 'http.response.start':
                headers = list(message.get('headers', []))
                names = {name.lower() for name, _ in headers}
                for name, value in ((b'cross-origin-resource-policy', b'same-origin'),
                                    (b'x-content-type-options', b'nosniff'),
                                    (b'cache-control', b'no-store')):
                    if name not in names:
                        headers.append((name, value))
                message = {**message, 'headers': headers}
            await send(message)

        try:
            await self.app(scope, receive, send_protected)
        finally:
            if mutating:
                self.release(key)
