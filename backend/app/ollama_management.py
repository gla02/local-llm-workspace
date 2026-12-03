"""Opt-in local Ollama model context inspection/preloading.

The native /api/generate num_ctx setting applies to this model load, not a
permanent setting for all compatible requests. Verify via /api/ps and clearly
communicate that a subsequent reload can use a different allocation.
"""
import httpx
from .db import Provider
from .provider_compat import ollama_native_url, ProviderCompatibilityError

class OllamaManagementError(ValueError):
    pass

async def inspect_context(provider: Provider, model: str) -> dict:
    try:
        base = ollama_native_url(provider)
        async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
            ps = await client.get(base+'/api/ps')
            ps.raise_for_status()
            show = await client.post(base+'/api/show', json={'model':model})
            show.raise_for_status()
            ps_data, info = ps.json(), show.json()
        if not isinstance(ps_data.get('models'),list) or not isinstance(info,dict):
            raise ValueError('Unexpected model metadata')
        loaded = next((m for m in ps_data['models'] if m.get('model') == model or m.get('name') == model), None)
        details = info.get('model_info') or {}
        max_candidates = [v for k,v in details.items() if k.endswith('.context_length') and isinstance(v,int)]
        return {'model':model,'loaded':loaded is not None,
                'context_length':loaded.get('context_length') if loaded else None,
                'max_context_length':max(max_candidates) if max_candidates else None}
    except (ProviderCompatibilityError, httpx.HTTPError, ValueError, KeyError) as exc:
        raise OllamaManagementError(f'Cannot inspect local Ollama context: {str(exc)[:200]}') from exc

async def preload_context(provider: Provider, model: str, context_length: int) -> dict:
    if context_length < 1024 or context_length > 1048576:
        raise OllamaManagementError('Context length must be between 1,024 and 1,048,576')
    before = await inspect_context(provider, model)
    if before['max_context_length'] is not None and context_length > before['max_context_length']:
        raise OllamaManagementError(f'Requested window exceeds reported model maximum ({before["max_context_length"]})')
    base = ollama_native_url(provider)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180,connect=5),trust_env=False) as client:
            response = await client.post(base+'/api/generate',json={
                'model':model,'prompt':'','stream':False,
                'options':{'num_ctx':context_length},'keep_alive':'30m',
            })
            response.raise_for_status()
    except (httpx.HTTPError,ValueError) as exc:
        raise OllamaManagementError(f'Ollama preload failed: {str(exc)[:200]}') from exc
    current = await inspect_context(provider, model)
    if current['context_length'] != context_length:
        raise OllamaManagementError(f'Ollama did not report the requested window; currently loaded: {current["context_length"]}')
    return {**current,'note':'Verified current loaded allocation. Ollama can reload the model with a different window on later requests or according to server settings.'}
