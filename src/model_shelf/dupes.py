"""List catalogue paths that share a hash, and the space a second copy uses."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field

from .db import Catalogue


@dataclass
class LiveFile:
    path: str
    size: int
    device: int
    inode: int
    is_symlink: bool


@dataclass
class DupeGroup:
    sha256: str
    size: int
    files: list[LiveFile]
    recoverable_bytes: int
    missing: list[str] = field(default_factory=list)


def inspect_path(path: str) -> LiveFile | None:
    """Stat a catalogue path. Missing or special files are ignored."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode):
        try:
            followed = os.stat(path)
        except OSError:
            return None
        if not stat.S_ISREG(followed.st_mode):
            return None
        return LiveFile(
            path=path,
            size=followed.st_size,
            device=info.st_dev,
            inode=info.st_ino,
            is_symlink=True,
        )
    if not stat.S_ISREG(info.st_mode):
        return None
    return LiveFile(
        path=path,
        size=info.st_size,
        device=info.st_dev,
        inode=info.st_ino,
        is_symlink=False,
    )


def duplicate_groups(catalogue: Catalogue) -> list[DupeGroup]:
    """Hash groups that still have two or more paths on disk.

    Recoverable bytes count extra regular-file inodes only. Hard links that
    already share an inode, and symbolic links, are not treated as full copies.
    """
    groups: list[DupeGroup] = []
    for digest, rows in catalogue.hash_groups():
        files: list[LiveFile] = []
        missing: list[str] = []
        for row in rows:
            live = inspect_path(row["path"])
            if live is None:
                missing.append(row["path"])
            else:
                files.append(live)
        if len(files) < 2:
            continue
        inodes = {(item.device, item.inode) for item in files if not item.is_symlink}
        size = max((item.size for item in files if not item.is_symlink), default=files[0].size)
        extra = max(len(inodes) - 1, 0)
        groups.append(
            DupeGroup(
                sha256=digest,
                size=size,
                files=files,
                recoverable_bytes=size * extra,
                missing=missing,
            )
        )
    return groups


def total_recoverable(groups: list[DupeGroup]) -> int:
    return sum(group.recoverable_bytes for group in groups)


def format_dupes(groups: list[DupeGroup]) -> str:
    if not groups:
        return "no duplicate files\ntotal_recoverable_bytes=0\n"
    lines: list[str] = []
    for group in groups:
        lines.append(
            "duplicate  {sha}  size={size}  files={count}  recoverable_bytes={save}".format(
                sha=group.sha256,
                size=group.size,
                count=len(group.files),
                save=group.recoverable_bytes,
            )
        )
        for item in group.files:
            kind = "symlink" if item.is_symlink else "file"
            lines.append(f"  {kind}  {item.path}")
        for path in group.missing:
            lines.append(f"  missing  {path}")
    lines.append(f"total_recoverable_bytes={total_recoverable(groups)}")
    return "\n".join(lines) + "\n"
