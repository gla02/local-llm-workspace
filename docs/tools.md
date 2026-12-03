# Extending the tool registry

Tools are trusted, synchronous Python functions registered in `backend/app/tools.py`. They run in a worker thread in the backend process, with its permissions. They are **not sandboxed**. Do not register unreviewed code or expose arbitrary shell commands or unrestricted file operations.

## Add a tool

Add a function in `app/tools.py`, or import a module containing a registration from that module. For example:

```python
@tool(name='format_quantity', description='Format a numeric quantity with a unit.')
def format_quantity(value: float, unit: str = 'kg') -> dict:
    return {'formatted': f'{value:g} {unit}'}
```

Restart the backend. The tool appears in Settings → Enabled tools. Enable it for the conversation and choose a tool-capable model. The model decides whether to call it. Tool descriptions should be accurate and specific; return compact JSON-compatible results.

The decorator builds a Pydantic schema from typed keyword-compatible parameters and defaults, rejecting duplicate names, missing annotations and asynchronous handlers. Extra argument fields are forbidden. Execution checks conversation enablement, a 12,000-character argument limit, JSON object shape and the tool-specific schema. Serialized tool results are also limited to 12,000 characters. Validation errors are returned through the tool loop. A parameter named `_conversation_id`, if present, is injected by the backend and is not exposed as a model parameter.

## Execution policy

Ordinary tool-enabled turns permit up to three model requests, with the last reserved for answering (at most two tool-call rounds). Codebase Indexer increases this to eight requests (at most seven tool-call rounds). A budget constraint may trigger the final-answer request sooner. A model requesting another tool after tool schemas have been removed cannot execute it. Tool calls and results are visible in the conversation, but a model may still claim actions it did not take.

Handlers must return in reasonable time. Canceling a stream cannot forcibly terminate a Python worker thread; the conversation mutation guard remains held until cleanup. Keep side effects explicit, avoid network calls without user consent, and independently enforce any resource authorization.

## Included tools

- `calculator`: bounded arithmetic expression evaluator, returning floating-point results; no arbitrary Python execution.
- `local_datetime`: local date/time for a named IANA timezone.
- `find_in_documents`: literal text search in conversation documents, including unindexed ones.
- Optional Codebase Indexer tools: see [integration guide](codebase-indexer.md).

When adding a tool, test its normal output, invalid arguments, disabled-state rejection and bounded output. Prefer small focused handlers over broad tool capabilities.
