"""Provider-specific request preparation, without changing the tool protocol.

OpenAI-compatible Chat Completions remains the common interface. Only LM Studio
uses its native endpoint for *tool-free* explicit reasoning. Ollama supports
reasoning + tools on the compatible endpoint; reason settings are checked against
its native model metadata where available.
"""
from dataclasses import dataclass
import ipaddress
from urllib.parse import urlsplit

import httpx

from .db import Provider


class ProviderCompatibilityError(ValueError):
    pass


@dataclass
class GenerationRoute:
    native_lm_studio: bool = False
    notice: dict | None = None


def info_notice(mode: str, message: str) -> dict:
    return {
        'code': 'reasoning_provider_fallback',
        'message': message,
        'requested_reasoning_mode': mode,
        'effective_reasoning_mode': 'default',
    }


def ollama_native_url(provider: Provider) -> str:
    """Limit native model inspection to a verified loopback Ollama service."""
    parsed = urlsplit(provider.base_url)
    if provider.kind != 'ollama' or parsed.scheme != 'http' or parsed.path.rstrip('/') != '/v1' or parsed.query or parsed.fragment:
        raise ProviderCompatibilityError('Ollama model inspection requires a local Ollama /v1 endpoint')
    host = parsed.hostname
    try:
        loopback = bool(host and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        loopback = host == 'localhost'
    if not loopback or parsed.username or parsed.password:
        raise ProviderCompatibilityError('Ollama model inspection requires a loopback connection')
    display_host = '[' + host + ']' if ':' in host else host
    return f'http://{display_host}:{parsed.port or 80}'


async def ollama_thinking(provider: Provider, model: str) -> dict:
    """Return the model's actual supported thinking values when available."""
    from .provider import provider_headers
    base = ollama_native_url(provider)
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=10.0) as client:
            response = await client.post(base + '/api/show', json={'model': model}, headers=provider_headers(provider))
            response.raise_for_status()
            body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ProviderCompatibilityError(f'Cannot inspect Ollama thinking capabilities: {str(exc)[:180]}') from exc
    if not isinstance(body, dict):
        raise ProviderCompatibilityError('Invalid Ollama model metadata')
    thinking = body.get('thinking')
    if not isinstance(thinking, dict):
        return {'options': [], 'default': None, 'reported': False}
    raw = thinking.get('values') or []
    options = []
    for value in raw:
        if value is True: options.append('on')
        elif value is False: options.append('off')
        elif isinstance(value, str) and value in {'low', 'medium', 'high'}: options.append(value)
    default = thinking.get('default')
    if default is True: default = 'on'
    elif default is False: default = 'off'
    return {'options': sorted(set(options)), 'default': default if default in (*options, None) else None, 'reported': True}


async def prepare_generation(provider: Provider, payload: dict, reasoning_mode: str,
                             tools_enabled: bool) -> GenerationRoute:
    """Normalize generation fields, returning an explicit route and any warning.

    The supplied payload is mutated *only* for fields belonging to inference;
    history, retrieved context, and tool schemas remain managed by the caller.
    """
    kind = provider.kind or 'generic'
    if kind == 'openai' and 'max_tokens' in payload:
        payload['max_completion_tokens'] = payload.pop('max_tokens')

    if reasoning_mode == 'default':
        return GenerationRoute()

    if kind == 'lm_studio':
        if tools_enabled:
            return GenerationRoute(notice=info_notice(reasoning_mode,
                f'LM Studio reasoning preference {reasoning_mode!r} was not applied to this tool-enabled turn. '
                'The compatible tool API uses provider-default reasoning; your preference remains saved.'))
        return GenerationRoute(native_lm_studio=True)

    if kind == 'ollama':
        try:
            caps = await ollama_thinking(provider, payload['model'])
        except ProviderCompatibilityError as exc:
            # If Ollama is a remote compatible endpoint, don't make a false
            # promise that an explicit setting was honored.
            return GenerationRoute(notice=info_notice(reasoning_mode,
                f'Ollama reasoning control was not applied because model capabilities could not be verified: {exc}.'))
        options = caps['options']
        if reasoning_mode not in options:
            # The UI can offer only known values, but settings may survive a
            # model switch. Preserve chat rather than quietly changing behavior.
            return GenerationRoute(notice=info_notice(reasoning_mode,
                f'The selected Ollama model does not advertise reasoning mode {reasoning_mode!r}. '
                'Provider-default reasoning is used for this turn.'))
        if reasoning_mode == 'off':
            payload['reasoning_effort'] = 'none'
        elif reasoning_mode == 'on':
            # Boolean-thinking models use the high compatibility effort to
            # request true. Named-level models expose their precise level.
            payload['reasoning_effort'] = 'high'
        else:
            payload['reasoning_effort'] = reasoning_mode
        return GenerationRoute()

    if kind == 'openai':
        # OpenAI Chat Completions uses effort names. A model may reject an
        # unsupported value; let that upstream error remain explicit.
        payload['reasoning_effort'] = {'off':'none', 'on':'high'}.get(reasoning_mode, reasoning_mode)
        return GenerationRoute()

    return GenerationRoute(notice=info_notice(reasoning_mode,
        'This generic OpenAI-compatible endpoint has no declared reasoning-control protocol. '
        'Provider-default reasoning is used for this turn.'))
