"""Optional, bounded, read-only structural exploration of an authorized root.

Use the indexer's scanner and parser, not its file-writing CLI. Only ordinary
Python files inside the authorized root are parsed. No project code is imported.
"""
from pathlib import Path
import stat

NAMES = ('index_repository', 'get_project_tree', 'search_symbols', 'inspect_source')
URL = 'https://github.com/gla02/codebase-indexer'
MAX_FILES = 1000
MAX_BYTES = 256 * 1024
MAX_TOTAL = 16 * 1024 * 1024


def availability():
    try:
        import codebase_indexer as pkg
        from codebase_indexer.scanner import should_exclude_path, load_gitignore
        from codebase_indexer.parser import analyze_file
        if pkg.__version__ != '0.1.0' or pkg.SCHEMA_VERSION != '1.0':
            return False, 'Requires Codebase Indexer 0.1.0 (schema 1.0).'
        return True, 'Installed · 0.1.0'
    except Exception:
        return False, 'Install compatible Codebase Indexer 0.1.0 separately in the backend environment.'


def authorize(value):
    if not value or not value.strip():
        return None
    p = Path(value).expanduser()
    if not p.is_absolute():
        raise ValueError('Repository must be an absolute directory path')
    p = p.resolve(strict=True)
    if not p.is_dir() or p == p.parent or p == Path.home().resolve():
        raise ValueError('Select a specific project directory, not a drive root or home directory')
    return str(p)


def plain_path(root, candidate):
    try:
        rel = candidate.relative_to(root)
        if not rel.parts:
            return False
        current = root
        for part in rel.parts:
            current = current / part
            st = current.lstat()
            if stat.S_ISLNK(st.st_mode) or getattr(st, 'st_file_attributes', 0) & 0x400:
                return False
        return candidate.resolve(strict=True).is_relative_to(root)
    except (OSError, ValueError, RuntimeError):
        return False


def fingerprint(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def build(root):
    from codebase_indexer import ProjectIndex, ProjectInfo
    from codebase_indexer import scanner, parser
    import os
    root = Path(root)
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError('Authorized directory changed; authorize it again')
    ignore = root / '.gitignore'
    gitignore = scanner.load_gitignore(root) if plain_path(root, ignore) and ignore.is_file() and ignore.stat().st_size <= MAX_BYTES else None
    index = ProjectIndex(project=ProjectInfo(name=root.name))
    paths = []
    fingerprints = {}
    total = 0
    skipped = 0
    visited = 0
    def allowed(p):
        return plain_path(root, p) and not scanner.should_exclude_path(p, root, exclude_dirs=scanner.DEFAULT_EXCLUDE_DIRS | {'codebase-index'}, exclude_file_patterns=scanner.DEFAULT_EXCLUDE_FILE_PATTERNS, exclude_extensions=scanner.DEFAULT_EXCLUDE_EXTENSIONS, custom_excludes=[], include_hidden=False, output_dir=root, output_files=set(), gitignore=gitignore)
    for current, dirs, files in os.walk(root, followlinks=False):
        visited += len(dirs) + len(files)
        if visited > 20000:
            raise ValueError('Project scan exceeds 20,000 directory entries; authorize a smaller subtree')
        dirs[:] = sorted(d for d in dirs if allowed(Path(current)/d))
        for name in sorted(files):
            p = Path(current)/name
            if p.suffix.lower() != '.py' or not allowed(p) or not p.is_file():
                continue
            size = p.stat().st_size
            if size > MAX_BYTES:
                skipped += 1
                continue
            if len(paths) >= MAX_FILES or total + size > MAX_TOTAL:
                raise ValueError('Project exceeds indexing limits; authorize a smaller subtree')
            paths.append(p.relative_to(root).as_posix())
            total += size
            before = fingerprint(p)
            module, error = parser.analyze_file(p, root)
            if not plain_path(root, p) or fingerprint(p) != before:
                raise ValueError('Repository changed during indexing; retry')
            fingerprints[p.relative_to(root).as_posix()] = before
            if module is not None: index.modules.append(module)
            if error is not None: index.errors.append(error)
    data = index.to_dict()
    data['paths'] = sorted(paths)
    data['fingerprints'] = fingerprints
    data['skipped_large_files'] = skipped
    return data


def symbols(data):
    for m in data['modules']:
        for f in m['functions']:
            yield {**f, 'path':m['path'], 'qualified_name':f['name']}
        for c in m['classes']:
            yield {**{k:v for k,v in c.items() if k != 'methods'}, 'path':m['path'], 'qualified_name':c['name'], 'kind':'class'}
            for f in c['methods']:
                yield {**f, 'path':m['path'], 'qualified_name':c['name']+'.'+f['name']}


def bounded(items, limit=20):
    import json
    result = []
    for item in items:
        if len(result) >= limit or len(json.dumps(result+[item], ensure_ascii=False)) > 9000:
            break
        result.append(item)
    return result
