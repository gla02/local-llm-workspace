# Architecture

The application separates the browser interface, persisted conversation state, inference, retrieval and optional developer tools. Models are supplied by external runtimes, not bundled in the workspace.

```mermaid
flowchart TD
  UI[React and TypeScript browser] --> Proxy[Vite same-origin API proxy]
  Proxy --> API[FastAPI local API and mutation guard]
  API --> DB[(SQLite conversation and index metadata)]
  API --> IMG[Local image files]
  API --> Gen[Generation orchestration]
  Gen --> Provider[Provider adapters]
  Provider --> LLM[Local or remote inference endpoint]
  Gen --> RAG[Document retrieval]
  RAG --> Embed[Independent embedding endpoint]
  RAG --> DB
  Gen --> Tools[Typed Python tool registry]
  Tools --> Repo[Optional Codebase Indexer adapter]
  Repo --> Files[Authorized Python repository]
```

## Source layout

| Module | Responsibility |
| --- | --- |
| `backend/app/main.py` | API routes, generation orchestration, context fitting, document and image handling |
| `backend/app/db.py` | SQLAlchemy models, SQLite initialization and additive schema upgrades |
| `backend/app/local_security.py` | Loopback/host/origin checks and single-process mutation coordination |
| `backend/app/provider.py` | Compatible streaming and native LM Studio/Ollama generation adapters |
| `backend/app/provider_compat.py` | Provider-specific capability checks and reasoning request normalization |
| `backend/app/model_management.py`, `ollama_management.py` | Local runtime model/context inspection and configuration |
| `backend/app/retrieval.py` | Line-aware chunking, embedding requests, cosine ranking and source formatting |
| `backend/app/tools.py` | Typed tool schemas, authorization, validation and execution |
| `backend/app/codebase_connector.py` | Optional package detection, bounded scanning and source metadata |
| `frontend/src/main.tsx` | Conversation interface, configuration, streaming state and evidence panels |
| `frontend/src/api.ts` | API client, uploads and SSE parsing |

## Generation lifecycle

The backend persists the user turn, builds role-tagged history (except the native LM Studio reasoning path), includes direct documents and optionally retrieves searchable passages, then constructs a provider request. Streaming text, provider-supplied reasoning and tool events are passed to the browser. The backend validates requested tools against the enabled registry, executes trusted synchronous handlers in a worker thread, appends structured results and repeats within a bounded loop. A final request is reserved without new tool definitions. Successful and interrupted responses are persisted according to the stream lifecycle; a failed regeneration preserves the previous answer. A per-conversation mutation guard protects the lifecycle, including cancellation cleanup.

## Context: two independent controls

The loaded runtime window is the inference engine's configuration. Local runtime inspection and saved allocations are supported where the provider allows it. The application request budget estimates message content, images, tool schemas, arguments and results before each request; it reserves explicit maximum output tokens or 1,024 tokens if unset. This default reserve does not impose a provider output cap. Old complete history turns are trimmed first, then least relevant retrieved passages. Explicit system/direct context, the newest user message and the current tool-call sequence are protected. If required content cannot fit, generation fails explicitly. No stored history is deleted by context trimming. Actual tokenizer counts and provider-specific wrappers may differ from the estimate. The header shows the last request's usage and runtime allocation, when known, and omission counts; it is not a trace of every round.

## Document retrieval

Direct context is bounded to 24,000 characters across documents. Searchable documents are split into line-attributed overlapping passages, embedded through an independent provider and stored in SQLite. The retrieval query is embedded and compared using cosine similarity; the top four passages are supplied with source identifiers. Responses may cite those identifiers. Source records preserve excerpts and line ranges even if later tool rounds omit evidence. Automatic retrieval is on/off, not a relevance threshold or agentic search. Literal search is separately available as a tool. Embedding indices, batch sizes and dimensions are checked before replacing an index.

## Why these choices?

- SQLite and a small explicit orchestration loop keep the source inspectable and avoid a mandatory vector database or LLM framework.
- Provider-independent persistence means a runtime context change or provider switch does not inherently delete history.
- The optional Codebase Indexer dependency demonstrates an integration boundary rather than embedding another project's source or requiring it for ordinary chat.
- Explicit tool enablement and visible arguments/results make model-directed operations observable. They do not prove the correctness of model reasoning.
- Local-only deployment avoids pretending to provide multi-tenant authentication or isolation. See the security guide for the actual boundary.

The main API and UI modules deliberately remain consolidated for v0.1. Future structural refactoring, richer retrieval and additional adapters are possible but not required for this release.
