# Local LLM Workspace

**Local by default. Extensible by design.**

A local-first workspace for interacting with large language models through configurable inference providers, persistent multimodal chat, document retrieval, context management and developer-defined Python tools.

This is a single-user, developer-oriented open-source application built with FastAPI, React, TypeScript and SQLite. It is intended as a usable and inspectable foundation for local LLM workflows, rather than a hosted service or a feature-complete replacement for commercial chat platforms.

![Local LLM Workspace chat with reasoning and formatted model output](docs/screenshots/chat.png)

## Features

- Persistent conversations with streaming, cancellation, message editing and regeneration.
- Configurable LM Studio, Ollama, OpenAI and generic OpenAI-compatible connections; model discovery and manual model IDs.
- Image attachments by upload, paste or drag-and-drop; Markdown, code blocks and LaTeX rendering.
- Provider-dependent reasoning display and controls, saved local runtime context allocation, approximate request budgets and recent request usage reporting.
- Conversation-scoped TXT/Markdown documents: always-included context or searchable passages using an independently configured embedding endpoint, with clickable citations.
- Typed Python tool registration, conversation-scoped enablement, bounded iterative tool execution and visible tool results.
- Optional [Codebase Indexer](https://github.com/gla02/codebase-indexer) integration for read-only exploration of an explicitly authorized Python repository.
- Loopback-only API protections, conversation mutation guards and confirmation of remote endpoint changes.

## Quick start

### Requirements

- Python 3.12 or newer (3.12 and 3.13 are targeted by CI).
- Node.js 22.12+ (use a maintained Node 22 release) and npm.
- A running inference provider with an available chat model. For local inference, install LM Studio or Ollama independently. An embedding model is optional and only needed for semantic document retrieval.
- Git if cloning the repository or installing the optional integration from GitHub.

Clone or extract this repository. Open two terminals in its root. The following commands assume Windows PowerShell; on macOS/Linux replace the activation command with `source .venv/bin/activate` and use `python3` to create the environment if needed.

**Terminal 1 — backend**

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

If PowerShell blocks activation, use the interpreter directly (`.\.venv\Scripts\python.exe` in place of `python`) or allow locally created scripts for the current terminal only:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

The process-scoped setting expires when the terminal closes.

**Terminal 2 — frontend**

```sh
cd frontend
npm ci
npm run dev
```

Open <http://127.0.0.1:5173>. The default connection is LM Studio at `http://127.0.0.1:1234/v1`. Start the corresponding server or add your own connection under **Manage connections**. Choose a provider and model in conversation **Settings**, then send a message.

For a production frontend build served locally:

```sh
npm run build
npm run preview
```

Open <http://127.0.0.1:4173>; keep the backend running. These ports are intentionally fixed by the local API security policy. Do not bind the servers to a public interface.

## Using the workspace

| Task | Where to configure it |
| --- | --- |
| Provider and API key environment-variable name | Manage connections |
| Model, system instructions, temperature, output limit | Conversation Settings |
| Request budget, reasoning and local runtime context | Conversation Settings |
| Documents and embedding endpoint | Context |
| Python tools and optional repository access | Conversation Settings → Enabled tools |

Provider and model capabilities differ. A blank generation setting leaves the provider default in effect. The request budget is an approximate per-request input-plus-output reservation, not the model's actual loaded context window. It may trim old turns and retrieved passages without deleting conversation history. The context indicator reports the most recent request, not the sum of all tool rounds.

For searchable documents, configure an OpenAI-compatible `/embeddings` endpoint and embedding model, upload a TXT or Markdown file in Searchable mode and click **Index searchable files**. Automatic retrieval can be switched off independently of the literal document-search tool.

## Optional repository exploration

Codebase Indexer is not bundled or required. Install it in the backend environment only if you want to explore Python repositories:

```sh
python -m pip install "git+https://github.com/gla02/codebase-indexer.git@954bda15efe4c0028a673025a538eb37cbd009e0"
```

Restart the backend, open conversation Settings, authorize a directory and enable Codebase Indexer. See [the integration guide](docs/codebase-indexer.md) for its capabilities and limits.

## Screenshots

### Provider and conversation settings

Model selection, local context allocation, reasoning controls and optional tools.

![Conversation settings with Ollama](docs/screenshots/settings.png)

### Repository exploration

Codebase Indexer symbol search with visible tool arguments and results.

![Codebase Indexer tool trace](docs/screenshots/tools-codebase-indexer.png)

### Document retrieval

An answer about the workspace using its README as searchable context, with citations and retrieved passages.

![Document retrieval and citations](docs/screenshots/rag-citations.png)

## Architecture and development

- [Architecture and design decisions](docs/architecture.md)
- [Provider compatibility and setup](docs/providers.md)
- [Developer tool extension guide](docs/tools.md)
- [Codebase Indexer integration](docs/codebase-indexer.md)
- [Local security, data storage and upgrades](docs/security.md)
- [Release validation](docs/release-validation.md)

Backend tests: from `backend/`, run `python -m pytest -q`. The real-package Codebase Indexer test skips if the compatible package is absent. Frontend tests: from `frontend/`, run `npm test` and `npm run build`.

## Scope and limitations

LM Studio and Ollama have been exercised with live local models during development. OpenAI and generic compatible adapters are implemented, but hosted compatibility is not comprehensively live-tested. Tool use, reasoning controls, image interpretation and grounding depend on the selected model and endpoint; a model can hallucinate even when no tool call occurred. Repository access is not an operating-system sandbox. Request token estimates are approximate, semantic retrieval is deliberately simple, and abandoned pending image uploads may remain on disk. There is no multi-user authentication, remote hosting support, autonomous execution, or built-in model distribution.

Local inference is the default, not a guarantee of network isolation. Remote inference or embedding services may receive your data; a loopback proxy could also forward requests. Review the [security and storage guide](docs/security.md) before connecting external services.

## License

MIT — see [LICENSE](LICENSE). Third-party dependencies and optional integrations retain their respective licenses.
