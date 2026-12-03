"""Small adapter for OpenAI-compatible /v1/chat/completions streaming."""
import json
import os
from collections.abc import AsyncIterator
import httpx
from .db import Provider

class UpstreamError(Exception):
    pass


def provider_headers(provider: Provider) -> dict[str, str]:
    headers = {'Content-Type': 'application/json'}
    if provider.api_key_env:
        key = os.environ.get(provider.api_key_env)
        if not key:
            raise UpstreamError(f'Environment variable {provider.api_key_env} is not set')
        headers['Authorization'] = f'Bearer {key}'
    return headers


async def discover_models(provider: Provider) -> list[str]:
    async with httpx.AsyncClient(timeout=12.0) as client:
        response = await client.get(f'{provider.base_url.rstrip("/")}/models', headers=provider_headers(provider))
        response.raise_for_status()
        data = response.json()
        return [item['id'] for item in data.get('data', []) if isinstance(item, dict) and isinstance(item.get('id'), str)]


async def stream_tool_completion(provider: Provider, payload: dict) -> AsyncIterator[dict]:
    """OpenAI-compatible streaming, including fragmented tool-call arguments.

    Emit text deltas and complete tool-call batches. The caller is responsible for
    validation, execution, and feeding tool results into the next model request.
    """
    calls: dict[int, dict] = {}
    # Known compatible servers support a final token-usage event. Generic
    # endpoints may reject this extension, so leave their requests untouched.
    request_payload = dict(payload)
    if provider.kind in ('lm_studio', 'ollama', 'openai'):
        request_payload['stream_options'] = {'include_usage': True}
    timeout = httpx.Timeout(connect=10, read=300.0, write=30, pool=10)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream('POST', f'{provider.base_url.rstrip("/")}/chat/completions',
                                 headers=provider_headers(provider), json=request_payload) as response:
            if response.status_code >= 400:
                details = (await response.aread()).decode('utf-8', 'replace')[:400]
                raise UpstreamError(f'Provider HTTP {response.status_code}: {details}')
            saw_done = False
            async for line in response.aiter_lines():
                if not line.startswith('data:'):
                    continue
                raw = line[5:].strip()
                if raw == '[DONE]':
                    saw_done = True
                    break
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise UpstreamError('Invalid provider streaming response') from exc
                if 'error' in obj:
                    raise UpstreamError(str(obj['error'])[:400])
                usage = obj.get('usage')
                if isinstance(usage, dict):
                    prompt = usage.get('prompt_tokens')
                    completion = usage.get('completion_tokens')
                    if type(prompt) is int and prompt >= 0:
                        yield {'kind':'usage', 'input_tokens':prompt,
                               'output_tokens':completion if type(completion) is int and completion >= 0 else None,
                               'origin':'provider'}
                choices = obj.get('choices') or []
                if not choices:
                    continue
                delta = choices[0].get('delta') or {}
                content = delta.get('content')
                reasoning = delta.get('reasoning') or delta.get('reasoning_content') or delta.get('thinking')
                if isinstance(reasoning, str) and reasoning:
                    yield {'kind': 'reasoning', 'text': reasoning}
                if isinstance(content, str) and content:
                    yield {'kind': 'text', 'text': content}
                for item in delta.get('tool_calls') or []:
                    idx = item.get('index', 0)
                    if not isinstance(idx, int) or idx < 0 or idx >= 8:
                        raise UpstreamError('Invalid tool call index')
                    entry = calls.setdefault(idx, {'id':'', 'type':'function', 'function':{'name':'', 'arguments':''}})
                    if item.get('id'):
                        entry['id'] += item['id']
                    function = item.get('function') or {}
                    entry['function']['name'] += function.get('name') or ''
                    entry['function']['arguments'] += function.get('arguments') or ''
                    if len(entry['function']['arguments']) > 12000:
                        raise UpstreamError('Tool arguments exceed size limit')
            if not saw_done:
                raise UpstreamError('Provider stream ended before completion')
    if calls:
        ordered = [calls[i] for i in sorted(calls)]
        if any(not c['id'] or not c['function']['name'] for c in ordered):
            raise UpstreamError('Incomplete provider tool call')
        yield {'kind': 'tool_calls', 'calls': ordered}


async def stream_reasoning_completion(provider: Provider, payload: dict) -> AsyncIterator[dict]:
    """Compatible chat stream, capturing separate reasoning deltas where supplied."""
    async for part in stream_tool_completion(provider, payload):
        if part['kind'] == 'tool_calls':
            raise UpstreamError('Provider requested tools when none were enabled')
        yield part


async def stream_lm_studio_reasoning(provider: Provider, payload: dict, mode: str) -> AsyncIterator[dict]:
    """Native LM Studio stream for per-request reasoning mode (no developer tools).

    Uses full, stateless history (store=False); model/provider capability validated
    by the caller. No changes to global loaded model settings.
    """
    from .model_management import native_url, headers
    native = native_url(provider)
    # Native /api/v1/chat accepts a sequence of text/image *input items*, not
    # role-tagged OpenAI chat messages. Preserve earlier turns as a labeled
    # transcript; this adapter is opt-in and does not mutate stored history.
    transcript = []
    system = []
    image_inputs = []
    for message in payload['messages']:
        role = message['role']
        content = message['content']
        if role == 'system':
            if isinstance(content, str):
                system.append(content)
            continue
        if role not in ('user', 'assistant'):
            raise UpstreamError('Native reasoning route does not support tool messages')
        text_parts = []
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if item.get('type') == 'text':
                    text_parts.append(item['text'])
                elif item.get('type') == 'image_url':
                    image_inputs.append({'type':'image', 'data_url':item['image_url']['url']})
                else:
                    raise UpstreamError('Unsupported multimodal input')
        else:
            raise UpstreamError('Unsupported message content')
        transcript.append(f'{role.upper()}:\n' + '\n'.join(text_parts))
    request = {'model':payload['model'], 'input':[
        {'type':'text','content':'\n\n'.join(transcript)+'\n\nASSISTANT:'},
        *image_inputs], 'reasoning':mode, 'stream':True, 'store':False}
    if system:
        request['system_prompt'] = '\n\n'.join(system)
    if 'temperature' in payload:
        request['temperature'] = payload['temperature']
    if 'max_tokens' in payload:
        request['max_output_tokens'] = payload['max_tokens']
    timeout = httpx.Timeout(connect=10, read=300.0, write=30, pool=10)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        async with client.stream('POST', native + '/chat', headers=headers(provider), json=request) as response:
            if response.status_code >= 400:
                details=(await response.aread()).decode('utf-8','replace')[:400]
                raise UpstreamError(f'LM Studio reasoning HTTP {response.status_code}: {details}')
            finished = False
            async for line in response.aiter_lines():
                if not line.startswith('data:'):
                    continue
                raw=line[5:].strip()
                if not raw or raw == '[DONE]':
                    continue
                try:
                    obj=json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise UpstreamError('Invalid native reasoning event') from exc
                kind=obj.get('type')
                if kind == 'reasoning.delta' and isinstance(obj.get('content'),str):
                    yield {'kind':'reasoning','text':obj['content']}
                elif kind == 'message.delta' and isinstance(obj.get('content'),str):
                    yield {'kind':'text','text':obj['content']}
                elif kind == 'error' or kind == 'chat.error':
                    raise UpstreamError(str(obj.get('error') or obj)[:400])
                elif kind == 'chat.end':
                    stats = (obj.get('result') or {}).get('stats') or {}
                    if isinstance(stats, dict):
                        input_tokens = stats.get('input_tokens')
                        output_tokens = stats.get('total_output_tokens')
                        if type(input_tokens) is int and input_tokens >= 0:
                            yield {'kind':'usage','input_tokens':input_tokens,
                                   'output_tokens':output_tokens if type(output_tokens) is int and output_tokens >= 0 else None,
                                   'origin':'provider'}
                    finished = True
            if not finished:
                raise UpstreamError('Native reasoning stream ended before chat.end')


def ollama_chat_payload(payload: dict, context_length: int) -> dict:
    """Translate compatible history to native Ollama chat without executing code."""
    messages = []
    call_names = {}
    for msg in payload['messages']:
        result = {'role': msg['role'], 'content': msg.get('content') or ''}
        if isinstance(result['content'], list):
            parts = result['content']
            result['content'] = '\n'.join(p['text'] for p in parts if p['type'] == 'text')
            images = []
            for part in parts:
                if part['type'] == 'image_url':
                    url = part['image_url']['url']
                    if not url.startswith('data:image/') or ';base64,' not in url:
                        raise UpstreamError('Native Ollama requires base64 image data')
                    images.append(url.split(';base64,', 1)[1])
                elif part['type'] != 'text':
                    raise UpstreamError('Unsupported image message part')
            if images:
                result['images'] = images
        if msg.get('thinking'):
            result['thinking'] = msg['thinking']
        if msg.get('tool_calls'):
            result['tool_calls'] = []
            for call in msg['tool_calls']:
                function = call['function']
                call_names[call['id']] = function['name']
                args = json.loads(function['arguments'])
                result['tool_calls'].append({'type':'function', 'function': {'index':len(result['tool_calls']), 'name':function['name'], 'arguments':args}})
        if msg['role'] == 'tool':
            result['tool_name'] = call_names[msg['tool_call_id']]
        messages.append(result)
    request = {'model':payload['model'], 'messages':messages, 'stream':True,
               'options':{'num_ctx':context_length}}
    if 'temperature' in payload:
        request['options']['temperature'] = payload['temperature']
    if 'max_tokens' in payload:
        request['options']['num_predict'] = payload['max_tokens']
    if 'tools' in payload:
        request['tools'] = payload['tools']
    if '_ollama_think' in payload:
        request['think'] = payload['_ollama_think']
    return request


async def stream_ollama_native(provider: Provider, payload: dict, context_length: int) -> AsyncIterator[dict]:
    from .provider_compat import ollama_native_url
    import uuid
    request = ollama_chat_payload(payload, context_length)
    calls = []
    done = False
    timeout = httpx.Timeout(connect=10, read=300.0, write=30, pool=10)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        async with client.stream('POST', ollama_native_url(provider)+'/api/chat', headers=provider_headers(provider), json=request) as response:
            if response.status_code >= 400:
                raise UpstreamError(f'Ollama HTTP {response.status_code}: {(await response.aread()).decode("utf-8", "replace")[:400]}')
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError as exc:
                    raise UpstreamError('Invalid Ollama streaming response') from exc
                if obj.get('error'):
                    raise UpstreamError(str(obj['error'])[:400])
                message = obj.get('message') or {}
                for field, kind in [('thinking','reasoning'), ('content','text')]:
                    if isinstance(message.get(field), str) and message[field]:
                        yield {'kind':kind, 'text':message[field]}
                for call in message.get('tool_calls') or []:
                    function = call.get('function') or {}
                    name, args = function.get('name'), function.get('arguments')
                    if not isinstance(name, str) or not isinstance(args, dict):
                        raise UpstreamError('Invalid Ollama tool call')
                    serialized = json.dumps(args, ensure_ascii=False)
                    if len(calls) >= 8 or len(serialized) > 12000:
                        raise UpstreamError('Ollama tool call limit exceeded')
                    calls.append({'id':uuid.uuid4().hex,'type':'function','function':{'name':name,'arguments':serialized}})
                if obj.get('done') is True:
                    done = True
                    count = obj.get('prompt_eval_count')
                    if type(count) is int and count >= 0:
                        output = obj.get('eval_count')
                        yield {'kind':'usage','input_tokens':count,'output_tokens':output if type(output) is int and output >= 0 else None,'origin':'provider'}
                    break
    if not done:
        raise UpstreamError('Ollama stream ended before completion')
    if calls:
        yield {'kind':'tool_calls','calls':calls}
