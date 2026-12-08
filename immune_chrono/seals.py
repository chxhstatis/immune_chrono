"""Read-only SHA-256 audit on Darwin/Linux; bind all member opens to directory FDs."""
import fnmatch
import hashlib
import os
import re
import stat
from pathlib import PureWindowsPath

_PATTERN = 'WP*_SHA256SUMS.txt'
_LINE = re.compile(r'([0-9a-fA-F]{64}) [ *](.+)')
_DIR = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _parts(path):
    if path.startswith('./'):
        path = path[2:]
    pieces = path.split('/')
    if (any(p in ('', '.', '..') for p in pieces) or '\\' in path or PureWindowsPath(path).drive
            or any(ord(c) < 32 or ord(c) == 127 for c in path)):
        raise ValueError(f'unsafe seal path: {path!r}')
    return pieces


def _descend(fd, parts):
    """Consume fd. Always close previous dir FD even when a child open fails."""
    for p in parts:
        try:
            child = os.open(p, _DIR, dir_fd=fd)
        finally:
            os.close(fd)
        fd = child
    return fd


def _root_fd(root):
    text = os.fsdecode(root)
    if not text or '..' in text.split('/'):
        raise ValueError('root must name a concrete directory without traversal')
    return _descend(os.open('/' if os.path.isabs(text) else '.', _DIR),
                    [p for p in text.split('/') if p not in ('', '.')])


def _open_member(parent_fd, parts):
    fd = _descend(os.dup(parent_fd), parts[:-1])
    try:
        file_fd = os.open(parts[-1], _FILE, dir_fd=fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(os.fstat(file_fd).st_mode):
        os.close(file_fd)
        raise ValueError(f'not a regular file: {parts!r}')
    return os.fdopen(file_fd, 'rb')


def _stamp(f):
    s = os.fstat(f.fileno()); return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _one(fd, name, label):
    manifest_hash = hashlib.sha256(); seen = set(); total = 0
    with _open_member(fd, [name]) as manifest:
        stamp = _stamp(manifest)
        for lineno, raw in enumerate(manifest, 1):
            manifest_hash.update(raw)
            line = raw.decode('utf-8').removesuffix('\n').removesuffix('\r'); m = _LINE.fullmatch(line)
            if not m:
                raise ValueError(f'{label}:{lineno}: malformed SHA-256 line')
            parts = _parts(m[2]); key = '/'.join(parts)
            if key in seen or key == name:
                raise ValueError(f'{label}:{lineno}: duplicate or self entry {key!r}')
            seen.add(key); h = hashlib.sha256()
            with _open_member(fd, parts) as f:
                before = _stamp(f)
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
                if before != _stamp(f):
                    raise ValueError(f'{label}:{lineno}: member changed while being read')
            if h.hexdigest() != m[1].lower():
                raise ValueError(f'{label}:{lineno}: SHA-256 mismatch for {key!r}')
            total += before[2]
        if not seen or stamp != _stamp(manifest):
            raise ValueError(f'{label}: empty or concurrently modified manifest')
    return dict(path=label, sha256=manifest_hash.hexdigest(), entries=len(seen), bytes_verified=total)


def verify_seals(root, expected=()):
    """Verify all matching manifests in the real directory tree, never following links.

    Optional expected paths additionally detect an absent known manifest. Unrelated
    directory symlinks are not part of discovery. A matching symlink or directory,
    symlinked member/ancestor, zero manifests or zero entries is a hard failure.
    """
    required = {'/'.join(_parts(p)) for p in expected}; checked = []; rootfd = _root_fd(root)
    def fail(e):
        raise e
    try:
        for parent, dirs, files, fd in os.fwalk('.', follow_symlinks=False, dir_fd=rootfd, onerror=fail):
            dirs.sort()
            for name in sorted(n for n in dirs + files if fnmatch.fnmatchcase(n, _PATTERN)):
                label = os.path.relpath(os.path.join(parent, name), '.')
                checked.append(_one(fd, name, label)); required.discard(label)
        if not checked:
            raise ValueError('no WP*_SHA256SUMS.txt manifests found')
        if required:
            raise ValueError(f'missing expected manifests: {sorted(required)}')
    finally:
        os.close(rootfd)
    return dict(passed=True, manifests=checked, manifest_count=len(checked),
                entries=sum(m['entries'] for m in checked))
