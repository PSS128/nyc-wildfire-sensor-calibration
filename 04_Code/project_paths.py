"""Resolve research artifacts through the explicit workspace migration catalog.

Scientific pipelines retain their original logical artifact identifiers. This
module maps them to the documented source/prepared/result/code layout. Paths
serialized by active scripts are relative to PROJECT_ROOT, making the project
portable. The catalog never refreshes checksums or changes measurement values.
"""
from pathlib import Path
import hashlib
import json
import os
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = Path(__file__).with_name('project_catalog.json')
CATALOG = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
FILES = CATALOG['files']
DIRECTORIES = CATALOG['directories']
_OLD_DIRS = sorted(DIRECTORIES.items(), key=lambda item: -len(item[0]))
_NEW_DIRS = sorted(DIRECTORIES.items(), key=lambda item: -len(item[1]))
_TOPS = {'01_Source_Data', '02_Prepared_Datasets', '03_Results', '04_Code', '05_Report', '06_Archive'}


def _relative(path):
    return Path(os.path.normpath(path)).relative_to(PROJECT_ROOT).as_posix()


def _logical(path):
    relative = _relative(path)
    for old, new in _NEW_DIRS:
        if relative == new or relative.startswith(new + '/'):
            return old + relative[len(new):]
    return relative


def project_path(base, *parts):
    """Join a logical pipeline path or canonical workspace-relative path."""
    logical = _logical(base)
    for part in parts:
        part = str(part).replace('\\', '/')
        if part.split('/')[0] in _TOPS:
            logical = part
        elif Path(part).is_absolute():
            logical = _logical(part)
        else:
            logical = (Path(logical) / part).as_posix()
    logical = os.path.normpath(logical).replace('\\', '/')
    if logical in FILES:
        return PROJECT_ROOT / FILES[logical]
    for old, new in _OLD_DIRS:
        if logical == old or logical.startswith(old + '/'):
            return PROJECT_ROOT / (new + logical[len(old):])
    return PROJECT_ROOT / logical


def relative_key(path):
    return Path(path).relative_to(PROJECT_ROOT).as_posix()


def manifest_hashes(manifest, base):
    """Accept canonical manifest keys and original logical artifact keys."""
    values = {item['file'].replace('\\', '/'): item['sha256'] for item in manifest['outputs']}
    logical_base = _logical(base)
    for old, new in FILES.items():
        if new in values and old.startswith(logical_base + '/'):
            values[old[len(logical_base) + 1:]] = values[new]
    return values


def rewrite_document_links(text, destination):
    """Update existing local Markdown links after a move; keep external URLs."""
    current = relative_key(destination)
    original = next((old for old, new in FILES.items() if new == current), None)
    if original is None:
        return text
    original_parent = Path(original).parent

    def resolve_link(raw):
        raw = raw.strip('<>')
        if re.match(r'^[a-zA-Z]+://|^#', raw): return raw
        if raw.split('/')[0] in _TOPS:
            return Path(os.path.relpath(PROJECT_ROOT / raw, Path(destination).parent)).as_posix()
        # Existing documents occasionally linked to absolute Windows paths.
        candidate = Path(raw) if Path(raw).is_absolute() else PROJECT_ROOT / original_parent / raw
        try: old = _relative(candidate)
        except ValueError: return raw
        if old in FILES:
            return Path(os.path.relpath(PROJECT_ROOT / FILES[old], Path(destination).parent)).as_posix()
        if old in DIRECTORIES:
            return Path(os.path.relpath(PROJECT_ROOT / DIRECTORIES[old], Path(destination).parent)).as_posix()
        return raw

    return re.sub(r'\]\(([^\n)]*)\)', lambda m: '](' + resolve_link(m[1]) + ')', text)
