"""Opt-in LM Studio v1 management; chat remains OpenAI-compatible.

Only localhost connections can be managed. This is not a general remote model
management proxy. Callers must explicitly confirm reloads in the UI.
"""
import ipaddress
import os
from urllib.parse import urlsplit

import httpx

from .db import Provider


class ModelManagementError(Exception):
    pass


def native_url(provider: Provider) -> str:
    if provider.kind != 'lm_studio':
        raise ModelManagementError('This connection is not configured as LM Studio')
    parsed = urlsplit(provider.base_url)
    host = parsed.hostname
    if parsed.scheme != 'http' or not host or parsed.username or parsed.password:
        raise ModelManagementError('Model management is available only for local HTTP connections')
    try:
        is_local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_local = host.lower() == 'localhost'
    if not is_local or parsed.path.rstrip('/') != '/v1' or parsed.query or parsed.fragment:
        raise ModelManagementError('Model management requires a local OpenAI-compatible /v1 connection')
    return f'http://{host if ":" not in host else "[" + host + "]"}:{parsed.port or 80}/api/v1'


def headers(provider: Provider) -> dict:
    result = {'Content-Type': 'application/json'}
    if provider.api_key_env:
        value = os.getenv(provider.api_key_env)
        if not value:
            raise ModelManagementError(f'Credential environment variable {provider.api_key_env} is unset')
        result['Authorization'] = f'Bearer {value}'
    return result


async def native_request(provider: Provider, method: str, path: str, data: dict | None = None):
    base = native_url(provider)
    timeout = httpx.Timeout(180.0, connect=5.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            result = await client.request(method, base + path, json=data, headers=headers(provider))
            result.raise_for_status()
            return result.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelManagementError(f'LM Studio native API failed: {str(exc)[:300]}') from exc


async def list_models(provider: Provider):
    body = await native_request(provider, 'GET', '/models')
    if not isinstance(body, dict) or not isinstance(body.get('models'), list):
        raise ModelManagementError('Unexpected LM Studio model-list response')
    models = []
    for model in body['models']:
        if not isinstance(model, dict) or model.get('type') != 'llm':
            continue
        instances = model.get('loaded_instances') or []
        models.append({
            'key': model.get('key'),
            'display_name': model.get('display_name') or model.get('key'),
            'max_context_length': model.get('max_context_length'),
            'reasoning': (model.get('capabilities') or {}).get('reasoning'),
            'loaded_instances': [
                {'id': instance['id'], 'context_length': instance.get('config', {}).get('context_length')}
                for instance in instances if isinstance(instance, dict) and isinstance(instance.get('id'), str)
            ],
        })
    return models


async def reload_model(provider: Provider, model_key: str, context_length: int, expected_instance: str | None):
    models = await list_models(provider)
    selected = next((m for m in models if m['key'] == model_key), None)
    if selected is None:
        raise ModelManagementError('Model not found in LM Studio')
    max_context = selected.get('max_context_length')
    if isinstance(max_context, int) and context_length > max_context:
        raise ModelManagementError(f'Requested context exceeds model maximum ({max_context})')
    if context_length < 1024 or context_length > 1048576:
        raise ModelManagementError('Context length must be between 1,024 and 1,048,576')
    loaded = selected['loaded_instances']
    if len(loaded) > 1:
        raise ModelManagementError('Multiple instances loaded; manage them directly in LM Studio')
    current = loaded[0] if loaded else None
    if (current['id'] if current else None) != expected_instance:
        raise ModelManagementError('Loaded model changed since inspection; refresh model information')
    if current and current['context_length'] == context_length:
        return {'status': 'unchanged', 'instance_id': current['id'], 'context_length': context_length}
    if current:
        await native_request(provider, 'POST', '/models/unload', {'instance_id': current['id']})
    # Failure here deliberately surfaces an error. We do NOT claim rollback: the
    # model may remain unloaded and the user can reload it from LM Studio.
    loaded_result = await native_request(provider, 'POST', '/models/load', {
        'model': model_key, 'context_length': context_length, 'echo_load_config': True,
    })
    actual = (loaded_result.get('load_config') or {}).get('context_length', context_length)
    return {'status': 'loaded', 'instance_id': loaded_result.get('instance_id'), 'context_length': actual}
