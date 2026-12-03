# Provider compatibility

The shared protocol is OpenAI-compatible Chat Completions streaming (`/models`, `/chat/completions` relative to the configured base URL). Select the provider type explicitly; provider-specific behavior is not guessed from a name.

| Provider type | Example base URL | Notes |
| --- | --- | --- |
| LM Studio | `http://127.0.0.1:1234/v1` | Start the local server and load or make a model available. Native local model inspection and context reload are supported. |
| Ollama | `http://127.0.0.1:11434/v1` | Start Ollama and pull a compatible model. Native local context and thinking inspection are supported. |
| OpenAI API | `https://api.openai.com/v1` | Set an API-key environment-variable name. Uses `max_completion_tokens` and applicable reasoning-effort fields. Adapter implemented; hosted live verification is limited. |
| Generic compatible | Your endpoint's `/v1` URL | Uses common chat fields without provider-specific reasoning assumptions. Compatibility varies. |

## Credentials and remote endpoints

The connection stores an environment-variable name, not the actual API key. Set the value in the environment of the backend process before starting it, for example `$env:MY_API_KEY = 'your-key'` in PowerShell. Do not commit credentials. Switching to a remote destination requires acknowledgment in the UI for applicable changes. Model discovery contacts the configured endpoint; generation may transmit conversation content. The separate embedding connection may also be remote. See [security](security.md).

## Reasoning and local context

Provider default is the recommended general-purpose route. Reasoning text is displayed only if returned separately by the endpoint. Explicit controls are model-dependent and unsupported choices can produce a visible fallback or upstream error.

- **LM Studio:** explicit native reasoning without tools uses `/api/v1/chat`. History is provided as a labeled transcript rather than the original role-tagged messages, and historical images are collected separately; this can weaken message/image associations. With tools enabled, explicit native reasoning falls back to the compatible tool API with provider-default reasoning and a notice; the saved preference is preserved.
- **Ollama:** compatible requests use verified supported thinking options when possible. When a saved context allocation is configured, chat uses the native `/api/chat` route with `num_ctx` across rounds. Unsupported thinking choices use a visible fallback.
- **OpenAI/generic:** exact reasoning and tool/image support depends on the selected model and endpoint. Opaque reasoning counts are not reconstructed as text.

For local LM Studio and Ollama endpoints, inspect the loaded model/window in Settings, then apply and save an allocation. The preference is scoped to the connection and model. The application attempts to restore LM Studio's allocation before generation if necessary; reloading can affect other clients using that runtime. Ollama requests carry the saved allocation. Use **Use server defaults** to remove the preference. Runtime configuration is not the application request budget and does not increase a model's architectural maximum.

## Embeddings

In Context, specify an OpenAI-compatible embedding endpoint (base URL including `/v1`), model ID and optional key environment-variable name. Load or pull an embedding-capable model in the chosen runtime. Its vector dimensions must be consistent. Index searchable documents again after changing the embedding configuration. No embedding service is required for ordinary chat, direct documents or literal document search.

## Validation status

The project has been exercised during development with LM Studio and Ollama, including Gemma models, images, reasoning, tools and document retrieval. Automated tests mock provider streams and management operations. These are not exhaustive compatibility tests for every runtime version or hosted model; the user must select models that support the desired capabilities.
