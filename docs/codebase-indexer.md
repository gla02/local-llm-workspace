# Optional Codebase Indexer integration

The [Codebase Indexer](https://github.com/gla02/codebase-indexer) package remains independently maintained. The workspace includes a connector, not the package itself. Ordinary chat does not depend on it. The integration checks package version 0.1.0 and schema 1.0.

In the activated backend environment install the inspected revision:

```sh
python -m pip install "git+https://github.com/gla02/codebase-indexer.git@954bda15efe4c0028a673025a538eb37cbd009e0"
```

Alternatively clone the upstream repository at that revision and install from its root using `python -m pip install -e .` in the same environment. Restart the backend. In conversation Settings enter an absolute path for a specific Python project, authorize the directory, then enable Codebase Indexer. Without a compatible installation the integration is visible but disabled.

| Tool | Purpose |
| --- | --- |
| `index_repository` | Refresh the structural index |
| `get_project_tree` | List indexed module paths and summaries, with pagination |
| `search_symbols` | Literal case-insensitive search over qualified names, paths, signatures and summaries |
| `inspect_source` | Read a bounded range of lines from an indexed Python file |

The other operations automatically index on first use. The connector uses the installed scanner rules and AST parser without invoking the file-writing CLI or executing project code. Index metadata is cached in conversation-scoped SQLite state. Source inspection checks file metadata against the indexed snapshot and requests a refresh if a file changed. Added or removed files require explicit reindexing. These are ordinary filesystem metadata checks, not cryptographic content identity.

Limits include 1,000 indexed Python files, 256 KiB per file, 16 MiB aggregate and 20,000 directory entries; source inspection is limited to 100 lines and bounded tool-result size. Default exclusions and the project-root `.gitignore` are respected; nested `.gitignore` is not supported. Symlinks and Windows reparse points are excluded, with containment checks before reads. This is constrained read-only access, not an OS-level sandbox or defense against hostile local processes. Authorize trusted project directories only.

Changing/revoking the directory disables the integration and clears its cached index. It does not erase historical messages or tool outputs. Remote inference can receive source excerpts; choose the provider deliberately. No semantic code search, Git operations, code execution or modification is included.

Example prompt: “Use the repository tools to locate tool argument validation, inspect the implementation and explain it with relative file paths and line numbers.” Observe the actual tool trace rather than relying solely on the model's claims.

Run `python -m pytest -q` from `backend/`. A real-package smoke test runs when the compatible dependency is present; other connector tests use controlled fixtures.
