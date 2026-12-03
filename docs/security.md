# Security, data and upgrades

## Supported deployment

Run one backend worker on loopback with `--no-proxy-headers` and the supplied frontend proxy. The application is intended for a trusted local user. It is not authenticated, is not designed for multi-user or network deployment, and does not isolate trusted Python handlers from the OS. Do not expose it to a LAN or the internet.

The API checks loopback peers, permitted hosts, matching browser Origin and Fetch Metadata when supplied. API mutations require `X-Local-LLM-Chat: 1` (including direct scripts and uploads); this legacy header name is retained for compatibility. No cross-origin access is granted. Supported HTTP loopback ports are 8000 (backend), 5173 (development frontend), and 4173 (preview). The frontend proxy preserves Host and Origin. Local processes remain trusted. The guard is in-process; different conversations may generate independently, but conflicting mutations on the same conversation and global configuration changes are rejected with HTTP 409. Retry after the competing operation finishes.

The UI requests confirmation for remote inference changes and remote embedding configuration. The backend enforces acknowledgment for conversation switches and changed remote destinations where applicable. Existing remote configurations are retained; changing a provider does not erase existing history. Explicit local URLs are classified conservatively, but a local endpoint may forward data. Remote providers may receive history, images, direct documents, retrieved excerpts and tool outputs; remote embeddings may receive document passages and queries. Do not send sensitive content to a provider you do not trust.

Markdown images are replaced by placeholders, with an additional image-source content security policy. Actual local attachments still display. Links may be opened externally by the user. This is not a network-isolation guarantee.

## Data storage

| Item | Location |
| --- | --- |
| Default SQLite database | `~/.llm-chat-starter/chat.db` |
| Default images | `~/.llm-chat-starter/images/` (or sibling of an overridden database) |
| Database override | `LLM_CHAT_DB` environment variable |
| Image directory override | `LLM_CHAT_IMAGE_DIR` environment variable |
| Provider and embedding secrets | Named environment variables in the backend process |

The legacy `.llm-chat-starter` name is intentional: changing the application name does not change existing storage. SQLite contains conversation history, settings, retrieved source excerpts, tool records, document contents and indexes. Data is not encrypted by the application. Explicit image removal and conversation deletion clean up associated attachments; abandoned pending image uploads can remain on disk. Back up the database and image directory together while both servers are stopped.

## Upgrading from a development build

Stop FastAPI and Vite. Back up your data directory. Extract the complete release candidate to a new source directory, leaving the old source and existing virtual environments intact. Install the backend and frontend dependencies in new environments, optionally reinstall Codebase Indexer, then restart using the same storage environment variables if you want to access your existing history. The default path is unchanged. No new schema migration is required relative to Hardening B. Older databases receive additive schema updates; the startup foreign-key check reports existing inconsistent rows rather than deleting records. If you see a violation, stop and investigate a backup.

For a fresh test with isolated storage, set both environment variables to disposable paths before starting the backend. The frontend configuration is independent of these variables. Never copy a blank database over your existing database.
