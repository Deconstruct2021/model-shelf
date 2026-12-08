"""Index model files under one or more directories."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field

from .db import Catalogue
from .detect import detect_type
from .errors import ModelShelfError
from .hashing import sha256_file
from .paths import is_model_filename, normal_path, path_is_under


@dataclass
class ScanStats:
    indexed: int = 0
    hashed: int = 0
    reused: int = 0
    removed: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory=list)

    def render(self, database: str) -> str:
        lines = [
            f"indexed={self.indexed}",
            f"hashed={self.hashed}",
            f"reused={self.reused}",
            f"removed={self.removed}",
            f"skipped={self.skipped}",
            f"database={database}",
        ]
        return "\n".join(lines) + "\n"


def scan(catalogue: Catalogue, roots: list[str]) -> ScanStats:
    """Walk roots and upsert model files.

    A regular file keeps its stored hash when size and mtime are unchanged.
    That makes a repeat scan fast, and it is wrong if something edits the
    bytes without changing size or mtime. Symlinks are hashed every time.
    Files that disappeared from a scanned root are removed from the catalogue.
    """
    if not roots:
        raise ModelShelfError("scan needs at least one directory")
    checked: list[str] = []
    for root in roots:
        if not os.path.isdir(root):
            raise ModelShelfError(f"not a directory: {root}")
        checked.append(normal_path(root))

    stats = ScanStats()
    seen: set[str] = set()
    with catalogue.transaction():
        for root in checked:
            _walk_root(catalogue, root, seen, stats)
        seen_keys = seen
        if os.name == "nt":
            seen_keys = {os.path.normcase(item) for item in seen}
        for stored in catalogue.all_paths():
            key = os.path.normcase(stored) if os.name == "nt" else stored
            if key in seen_keys:
                continue
            if not any(path_is_under(stored, root) for root in checked):
                continue
            # A file that is still on disk was unreadable this pass. Keep the row.
            if os.path.lexists(stored) and is_model_filename(os.path.basename(stored)):
                continue
            catalogue.delete_path(stored)
            stats.removed += 1
    return stats


def _walk_root(catalogue: Catalogue, root: str, seen: set[str], stats: ScanStats) -> None:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            name
            for name in dirnames
            if not os.path.islink(os.path.join(dirpath, name))
        ]
        for name in filenames:
            if not is_model_filename(name):
                continue
            full = os.path.join(dirpath, name)
            _index_file(catalogue, full, seen, stats)


def _index_file(catalogue: Catalogue, path: str, seen: set[str], stats: ScanStats) -> None:
    stored = normal_path(path)
    try:
        info = os.lstat(path)
    except OSError as exc:
        stats.skipped += 1
        stats.warnings.append(f"skipped {path}: {exc.strerror or exc}")
        if os.path.lexists(path):
            seen.add(stored)
        return
    is_link = stat.S_ISLNK(info.st_mode)
    if is_link:
        try:
            followed = os.stat(path)
        except OSError as exc:
            stats.skipped += 1
            stats.warnings.append(f"skipped {path}: {exc.strerror or exc}")
            if os.path.lexists(path):
                seen.add(stored)
            return
        if not stat.S_ISREG(followed.st_mode):
            return
        size = followed.st_size
        mtime_ns = info.st_mtime_ns
    elif stat.S_ISREG(info.st_mode):
        size = info.st_size
        mtime_ns = info.st_mtime_ns
    else:
        return

    try:
        existing = catalogue.get(stored)
        if (
            not is_link
            and existing is not None
            and int(existing["size"]) == size
            and int(existing["mtime_ns"]) == mtime_ns
        ):
            catalogue.touch(stored)
            stats.reused += 1
        else:
            digest = sha256_file(path)
            model_type = detect_type(path)
            catalogue.upsert_file(
                path=stored,
                size=size,
                mtime_ns=mtime_ns,
                sha256=digest,
                model_type=model_type,
                is_symlink=is_link,
            )
            stats.hashed += 1
    except OSError as exc:
        stats.skipped += 1
        stats.warnings.append(f"skipped {path}: {exc.strerror or exc}")
        if os.path.lexists(path):
            seen.add(stored)
        return
    seen.add(stored)
    stats.indexed += 1
