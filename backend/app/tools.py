"""Small trusted-Python tool registry for local developer extensions.

Only registered and conversation-enabled tools may execute. This is *not* a sandbox:
installed Python functions run with the backend's OS privileges.
"""
from __future__ import annotations

import ast
import json
import inspect
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, get_type_hints
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ConfigDict, ValidationError, create_model
from sqlalchemy import select

from .db import Conversation, ConversationDocument, SessionLocal
from . import codebase_connector as codebase


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    model: type
    handler: Callable[..., Any]


_registry: dict[str, ToolDefinition] = {}


def tool(*, name: str, description: str):
    """Register a trusted, synchronous Python function with typed parameters.

    Parameter types and defaults are derived through Pydantic. Do not register
    arbitrary third-party Python code: registration does not provide isolation.
    """
    def decorate(fn):
        if not name.isidentifier() or not description.strip():
            raise ValueError('Tools require a valid identifier and description')
        if name in _registry:
            raise ValueError(f'Duplicate tool: {name}')
        if inspect.iscoroutinefunction(fn):
            raise TypeError('Only synchronous tools are supported in this version')
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)
        fields = {}
        for param in sig.parameters.values():
            if param.name == '_conversation_id':
                continue
            if param.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                raise TypeError('Tool parameters must be keyword arguments')
            if param.name not in hints:
                raise TypeError(f'Missing type annotation for {param.name}')
            fields[param.name] = (hints[param.name], ... if param.default is inspect.Parameter.empty else param.default)
        schema_model = create_model(f'Tool_{name}', __config__=ConfigDict(extra='forbid'), **fields)
        _registry[name] = ToolDefinition(name, description, schema_model, fn)
        return fn
    return decorate


def definitions():
    return [{'name': t.name, 'description': t.description, **({'available': codebase.availability()[0], 'availability_note': codebase.availability()[1], 'install_url': codebase.URL, 'integration': 'codebase_indexer'} if t.name in codebase.NAMES else {})} for t in _registry.values()]


def schemas(names: list[str]):
    return [
        {'type': 'function', 'function': {
            'name': name, 'description': _registry[name].description,
            'parameters': _registry[name].model.model_json_schema(),
        }}
        for name in names if name in _registry and (name not in codebase.NAMES or codebase.availability()[0])
    ]


def validate_enabled(names: list[str]) -> list[str]:
    if len(names) > 8 or len(names) != len(set(names)) or any(n not in _registry for n in names):
        raise ToolError('Unknown, duplicate, or too many enabled tools')
    return names


def execute(name: str, arguments: str, enabled: list[str], *, conversation_id: int):
    if name not in enabled or name not in _registry or (name in codebase.NAMES and not codebase.availability()[0]):
        raise ToolError('Tool is not enabled for this conversation')
    if name in codebase.NAMES:
        with SessionLocal() as db:
            c = db.get(Conversation, conversation_id)
            if not c or name not in json.loads(c.enabled_tools_json or '[]') or not c.repository_root:
                raise ToolError('Codebase tool is no longer authorized')
    if len(arguments) > 12_000:
        raise ToolError('Tool arguments are too large')
    try:
        parsed = json.loads(arguments)
        if not isinstance(parsed, dict):
            raise ToolError('Tool arguments must be a JSON object')
        t = _registry[name]
        validated = t.model.model_validate(parsed)
        result = t.handler(**validated.model_dump(), _conversation_id=conversation_id) if '_conversation_id' in inspect.signature(t.handler).parameters else t.handler(**validated.model_dump())
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, default=str)
        if len(encoded) > 12_000:
            raise ToolError('Tool result exceeds the size limit')
        return result
    except (ValueError, ValidationError, TypeError) as exc:
        raise ToolError(f'Invalid tool arguments: {str(exc)[:240]}') from exc


# Only a conservative set of arithmetic operators. No names, calls, attributes,
# comprehensions, indexing, imports, or arbitrary Python execution.
OPERATORS = {ast.Add: lambda a,b:a+b, ast.Sub:lambda a,b:a-b,
             ast.Mult:lambda a,b:a*b, ast.Div:lambda a,b:a/b,
             ast.FloorDiv:lambda a,b:a//b, ast.Mod:lambda a,b:a%b,
             ast.Pow:lambda a,b:a**b}


def calculate_expression(expression: str) -> float:
    if len(expression) > 160:
        raise ValueError('Expression is too long')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 45:
        raise ValueError('Expression is too complex')
    def evaluate(node):
        if isinstance(node, ast.Expression): return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1e12: raise ValueError('Operand is too large')
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = evaluate(node.operand)
            return x if isinstance(node.op, ast.UAdd) else -x
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            a = evaluate(node.left); b = evaluate(node.right)
            if isinstance(node.op, ast.Pow):
                # Bound work as well as result size, without rejecting ordinary
                # powers such as 5**15 merely because the exponent exceeds 12.
                if abs(b) > 1024:
                    raise ValueError('Exponent is too large')
                if b > 0 and abs(a) > 1 and b * math.log10(abs(a)) > math.log10(1e15) + 1e-10:
                    raise ValueError('Result is outside supported range')
            try:
                result = OPERATORS[type(node.op)](a,b)
                if not isinstance(result, (int,float)) or not math.isfinite(result) or abs(result) > 1e15:
                    raise ValueError('Result is outside supported range')
            except (OverflowError, ZeroDivisionError):
                raise ValueError('Result is outside supported range') from None
            return result
        raise ValueError('Unsupported arithmetic expression')
    return float(evaluate(tree))


@tool(name='calculator', description='Calculate a basic arithmetic expression (floating-point result). Supports +, -, *, /, //, %, ** and parentheses; no variables or functions.')
def calculator(expression: str) -> dict:
    return {'expression': expression, 'result': calculate_expression(expression)}


@tool(name='local_datetime', description='Get the current local date and time for a named IANA timezone, e.g. Europe/Lisbon or Asia/Tokyo.')
def local_datetime(timezone: str = 'Europe/Lisbon') -> dict:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        raise ToolError('Unknown timezone')
    return {'timezone': timezone, 'local_time': now.isoformat(timespec='seconds')}


@tool(name='find_in_documents', description='Search attached conversation TXT/Markdown files for a literal word or phrase and return matching excerpts. Useful even if files are not vector-indexed.')
def find_in_documents(query: str, limit: int = 5, _conversation_id: int = 0) -> dict:
    if not query.strip() or len(query) > 160:
        raise ToolError('Query must be 1–160 characters')
    if not 1 <= limit <= 10:
        raise ToolError('Limit must be between 1 and 10')
    matches = []
    needle = query.casefold().strip()
    with SessionLocal() as db:
        docs = db.scalars(select(ConversationDocument).where(ConversationDocument.conversation_id == _conversation_id)).all()
        for doc in docs:
            for line_no, line in enumerate(doc.content.splitlines(), 1):
                if needle in line.casefold():
                    matches.append({'filename': doc.filename, 'line': line_no, 'excerpt': line[:350]})
                    if len(matches) == limit:
                        return {'query': query, 'matches': matches}
    return {'query': query, 'matches': matches}




def repository_data(conversation_id, *, refresh=False):
    with SessionLocal() as db:
        c = db.get(Conversation, conversation_id)
        if not c or not c.repository_root:
            raise ToolError('Authorize a repository in conversation settings first')
        if not any(n in codebase.NAMES for n in json.loads(c.enabled_tools_json or '[]')):
            raise ToolError('Codebase integration is no longer enabled for this conversation')
        root = c.repository_root
        data = json.loads(c.repository_index_json) if c.repository_index_json else None
        if refresh or not data or 'fingerprints' not in data:
            data = codebase.build(root)
            c.repository_index_json = json.dumps(data, ensure_ascii=False)
            db.commit()
        return root, data


@tool(name='index_repository', description='Refresh the structural index of the user-authorized Python repository. Other codebase tools automatically index on first use.')
def index_repository(_conversation_id: int = 0) -> dict:
    _, data = repository_data(_conversation_id, refresh=True)
    return {'project':data['project'], 'modules':len(data['modules']), 'symbols':sum(1 for _ in codebase.symbols(data)), 'errors':len(data['errors']), 'skipped_large_files':data['skipped_large_files']}


@tool(name='get_project_tree', description='List indexed Python module paths and structural summaries. Optional directory prefix and offset for pagination.')
def get_project_tree(directory: str = '', offset: int = 0, _conversation_id: int = 0) -> dict:
    if offset < 0 or len(directory)>300: raise ToolError('Invalid directory or offset')
    _, data = repository_data(_conversation_id)
    prefix = directory.strip('/').replace('\\','/')
    modules = [dict(path=m['path'], summary=(m['summary'] or '')[:180], classes=len(m['classes']), functions=len(m['functions'])) for m in data['modules'] if not prefix or m['path'].startswith(prefix+'/')]
    results = codebase.bounded(modules[offset:], 30)
    return {'total':len(modules),'modules':results,'next_offset':offset+len(results) if offset+len(results)<len(modules) and results else None}


@tool(name='search_symbols', description='Search indexed Python symbol names, paths, signatures and docstring summaries by literal text. Returns source locations; use inspect_source for code.')
def search_symbols(query: str, kind: str = '', offset: int = 0, _conversation_id: int = 0) -> dict:
    if not query.strip() or len(query)>200 or offset<0: raise ToolError('Invalid query or offset')
    _, data = repository_data(_conversation_id)
    needle=query.casefold().strip()
    matches=[]
    for item in codebase.symbols(data):
        if kind and item['kind'] != kind: continue
        if any(needle in str(item.get(k) or '').casefold() for k in ('qualified_name','path','signature','summary')):
            matches.append({k:(v[:500] if isinstance(v,str) else v) for k,v in item.items() if k in ('path','qualified_name','kind','signature','summary','line','end_line')})
    results=codebase.bounded(matches[offset:])
    return {'total':len(matches),'matches':results,'next_offset':offset+len(results) if offset+len(results)<len(matches) and results else None}


@tool(name='inspect_source', description='Read a bounded line range from an indexed Python file in the authorized repository. Use project-relative paths from the index. At most 100 lines.')
def inspect_source(path: str, start_line: int = 1, end_line: int = 60, _conversation_id: int = 0) -> dict:
    import tokenize
    if start_line<1 or end_line<start_line or end_line-start_line>=100: raise ToolError('Request 1–100 lines')
    root, data=repository_data(_conversation_id)
    if path not in data['paths']: raise ToolError('File is not in the authorized index')
    root=Path(root); target=root/path
    if root.resolve(strict=True)!=root or not codebase.plain_path(root,target) or not target.is_file() or target.stat().st_size>codebase.MAX_BYTES:
        raise ToolError('File is no longer safe to inspect; refresh the index')
    expected = data['fingerprints'].get(path)
    if codebase.fingerprint(target) != expected:
        raise ToolError('File changed since indexing; call index_repository to refresh')
    with tokenize.open(target) as f: lines=f.read().splitlines()
    if not codebase.plain_path(root, target) or codebase.fingerprint(target) != expected:
        raise ToolError('File changed during inspection; refresh the index')
    excerpt=[]
    for i in range(start_line-1,min(end_line,len(lines))):
        item={'line':i+1,'text':lines[i]}
        if len(json.dumps(excerpt+[item],ensure_ascii=False))>8500:
            if not excerpt: raise ToolError('Source line is too long to return')
            break
        excerpt.append(item)
    return {'path':path,'lines':excerpt,'next_line':excerpt[-1]['line']+1 if excerpt and excerpt[-1]['line']<min(end_line,len(lines)) else None}
