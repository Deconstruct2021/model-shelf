"""Replace extra copies with hard links or symlinks, and undo that.

Safety rules, in order:

1. Dry-run is the default. Files change only when the caller passes apply.
2. The last remaining copy is never removed. One regular file is kept.
3. On apply, both paths are hashed again and must match the catalogue.
4. The replacement is created under a temporary name, hashed, then renamed
   over the duplicate. The keeper is not deleted.
5. Hard links are only made on the same volume. Each volume keeps its own copy.
6. Every successful replacement is appended to an undo log before the next one.
7. Undo copies the bytes out to a new file. It does not delete the keeper.

A hard link is a second directory entry for the same bytes. Editing one name
in place edits every name. Deleting one name leaves the bytes in place until
the last name is deleted. A symlink is only a pointer: if the target moves,
the link breaks, and the link does not keep the target alive.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .db import Catalogue
from .dupes import LiveFile, duplicate_groups, inspect_path
from .errors import ModelShelfError
from .hashing import sha256_file

UNDO_VERSION = 1

WINDOWS_SYMLINK_NOTE = (
    "On Windows, creating a symlink usually requires Administrator rights "
    "or Developer Mode (Windows Settings, For developers, Developer Mode). "
    "Hard links do not need that privilege when both files are on the same "
    "volume. Prefer --link hard on Windows."
)


def device_id(path: str) -> int:
    """Volume id for a path. Tests replace this to simulate two volumes."""
    return os.stat(path).st_dev


def default_undo_log(database_path: str) -> str:
    root, _ext = os.path.splitext(database_path)
    return root + "-undo.jsonl"


@dataclass
class Action:
    op: str
    path: str
    link: str = ""
    target: str = ""
    nbytes: int = 0
    reason: str = ""


@dataclass
class DedupeResult:
    dry_run: bool
    mode: str
    actions: list[Action] = field(default_factory=list)
    recoverable_bytes: int = 0
    undo_log: str = ""
    warnings: list[str] = field(default_factory=list)
    failures: int = 0

    def render(self) -> str:
        changed = any(action.op in {"link", "restore"} for action in self.actions)
        if self.mode == "undo":
            if self.dry_run:
                header = (
                    "dry-run: no files changed. Pass --apply to restore independent "
                    "copies when the hash still matches."
                )
            elif changed:
                header = "apply: restored independent copies where the hash still matched."
            else:
                header = "apply: no files were changed."
        elif self.dry_run:
            header = (
                "dry-run: no files changed. Pass --apply to replace extra copies. "
                "--apply checks both hashes again before it changes a file."
            )
        elif changed:
            header = "apply: extra copies were replaced where it was safe."
        else:
            header = "apply: no files were changed."
        lines = [header, f"link={self.mode if self.mode != 'undo' else 'undo'}"]
        for action in self.actions:
            if action.op == "keep":
                lines.append(f"keep  {action.path}")
            elif action.op == "link":
                lines.append(
                    f"link  {action.link}  {action.path}  ->  {action.target}  {action.nbytes}"
                )
            elif action.op == "skip":
                lines.append(f"skip  {action.path}  {action.reason}")
            elif action.op == "restore":
                lines.append(f"restore  {action.path}")
        if self.undo_log:
            lines.append(f"undo_log={self.undo_log}")
        if self.mode == "undo":
            restored = sum(1 for action in self.actions if action.op == "restore")
            lines.append(f"restored={restored}")
        elif self.dry_run:
            lines.append(f"recoverable_bytes={self.recoverable_bytes}")
        else:
            lines.append(f"linked_bytes={self.recoverable_bytes}")
        lines.append(f"failures={self.failures}")
        return "\n".join(lines) + "\n"


def dedupe(
    catalogue: Catalogue,
    *,
    link: str,
    apply: bool,
    undo_log: str,
) -> DedupeResult:
    """Plan or apply link replacements for duplicate regular files."""
    if link not in {"hard", "sym"}:
        raise ModelShelfError("link must be hard or sym")
    result = DedupeResult(dry_run=not apply, mode=link)
    if link == "sym" and sys.platform == "win32":
        result.warnings.append(WINDOWS_SYMLINK_NOTE)
    if apply:
        _ensure_log_dir(undo_log)

    seen_keepers: set[str] = set()
    for digest, _rows in catalogue.hash_groups():
        live = [item for item in (inspect_path(row["path"]) for row in _rows) if item is not None]
        regular = [item for item in live if not item.is_symlink]
        if link == "hard":
            clusters: dict[int, list[LiveFile]] = {}
            for item in regular:
                try:
                    dev = device_id(item.path)
                except OSError as exc:
                    result.actions.append(
                        Action("skip", item.path, reason=exc.strerror or str(exc))
                    )
                    result.failures += 1
                    continue
                clusters.setdefault(dev, []).append(item)
            groups = [items for items in clusters.values() if _one_path_per_inode(items)]
            if len(groups) > 1 and not any(
                note.startswith("hard links stay on one volume") for note in result.warnings
            ):
                result.warnings.append(
                    "hard links stay on one volume, so each volume keeps its own copy"
                )
            for group in groups:
                unique = _one_path_per_inode(group)
                if len(groups) > 1 and len(unique) < 2:
                    result.actions.append(
                        Action(
                            "skip",
                            unique[0].path,
                            reason="different volume; left in place",
                        )
                    )
                    continue
                _dedupe_cluster(
                    group,
                    digest=digest,
                    link="hard",
                    apply=apply,
                    undo_log=undo_log if apply else "",
                    result=result,
                    seen_keepers=seen_keepers,
                )
        else:
            _dedupe_cluster(
                regular,
                digest=digest,
                link="sym",
                apply=apply,
                undo_log=undo_log if apply else "",
                result=result,
                seen_keepers=seen_keepers,
            )
    if apply and result.undo_log == "" and any(action.op == "link" for action in result.actions):
        result.undo_log = undo_log
    return result


def _dedupe_cluster(
    files: list[LiveFile],
    *,
    digest: str,
    link: str,
    apply: bool,
    undo_log: str,
    result: DedupeResult,
    seen_keepers: set[str],
) -> None:
    unique = _one_path_per_inode(files)
    if len(unique) < 2:
        return
    ordered = sorted(unique, key=lambda item: os.path.normcase(item.path))
    if not apply:
        keeper = ordered[0]
        if keeper.path not in seen_keepers:
            result.actions.append(Action("keep", keeper.path))
            seen_keepers.add(keeper.path)
        for extra in ordered[1:]:
            result.actions.append(
                Action(
                    "link",
                    extra.path,
                    link=link,
                    target=keeper.path,
                    nbytes=extra.size,
                )
            )
            result.recoverable_bytes += extra.size
        return

    keeper: LiveFile | None = None
    pending: list[LiveFile] = []
    for item in ordered:
        try:
            current = sha256_file(item.path)
        except OSError as exc:
            result.actions.append(Action("skip", item.path, reason=exc.strerror or str(exc)))
            result.failures += 1
            continue
        if current != digest:
            result.actions.append(
                Action("skip", item.path, reason="hash does not match the catalogue; left untouched")
            )
            result.failures += 1
            continue
        if keeper is None:
            keeper = item
            if keeper.path not in seen_keepers:
                result.actions.append(Action("keep", keeper.path))
                seen_keepers.add(keeper.path)
        else:
            pending.append(item)
    if keeper is None or not pending:
        return
    for extra in pending:
        try:
            _replace_with_link(keeper.path, extra.path, link=link, expected_hash=digest)
        except ModelShelfError as exc:
            result.actions.append(Action("skip", extra.path, reason=str(exc)))
            result.failures += 1
            continue
        except OSError as exc:
            reason = exc.strerror or str(exc)
            if link == "sym":
                reason = f"{reason}. {WINDOWS_SYMLINK_NOTE}"
            result.actions.append(Action("skip", extra.path, reason=reason))
            result.failures += 1
            continue
        _append_undo(
            undo_log,
            {
                "version": UNDO_VERSION,
                "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "action": "replace",
                "path": extra.path,
                "link": link,
                "target": keeper.path,
                "sha256": digest,
                "size": extra.size,
            },
        )
        result.undo_log = undo_log
        result.actions.append(
            Action("link", extra.path, link=link, target=keeper.path, nbytes=extra.size)
        )
        result.recoverable_bytes += extra.size


def _one_path_per_inode(files: list[LiveFile]) -> list[LiveFile]:
    chosen: dict[tuple[int, int], LiveFile] = {}
    for item in sorted(files, key=lambda entry: os.path.normcase(entry.path)):
        chosen.setdefault((item.device, item.inode), item)
    return list(chosen.values())


def _replace_with_link(keeper: str, duplicate: str, *, link: str, expected_hash: str) -> None:
    """Point duplicate at keeper without deleting the last copy of the bytes.

    The keeper is checked, the duplicate is hashed, a link is created beside
    the duplicate, that link is hashed, and only then does it replace the
    duplicate's directory entry.
    """
    if os.path.normcase(os.path.abspath(keeper)) == os.path.normcase(os.path.abspath(duplicate)):
        raise ModelShelfError("refusing to replace a file with itself")
    if not os.path.isfile(keeper) or os.path.islink(keeper):
        raise ModelShelfError("keeper is missing; the remaining copy was left in place")
    if not os.path.isfile(duplicate) or os.path.islink(duplicate):
        raise ModelShelfError("duplicate is not a regular file; left untouched")
    try:
        if os.path.samefile(keeper, duplicate):
            raise ModelShelfError("already the same file; left untouched")
    except OSError as exc:
        raise ModelShelfError(exc.strerror or str(exc)) from exc

    # Re-check immediately before the replacement. A stale catalogue is not enough.
    keeper_hash = sha256_file(keeper)
    duplicate_hash = sha256_file(duplicate)
    if keeper_hash != expected_hash or duplicate_hash != expected_hash or keeper_hash != duplicate_hash:
        raise ModelShelfError("hash does not match the catalogue; left untouched")

    parent = os.path.dirname(duplicate) or "."
    if link == "hard" and device_id(keeper) != device_id(parent):
        raise ModelShelfError("different volume; a hard link was not created")

    temporary = os.path.join(
        parent,
        f".model-shelf-{os.getpid()}-{uuid.uuid4().hex}.tmp",
    )
    if os.path.lexists(temporary):
        raise ModelShelfError("temporary link path already exists; left untouched")
    try:
        if link == "hard":
            os.link(keeper, temporary)
        else:
            os.symlink(_link_target(keeper, parent), temporary)
        if sha256_file(temporary) != expected_hash:
            raise ModelShelfError("replacement hash did not match; original file kept")
        if not os.path.isfile(keeper) or os.path.islink(keeper):
            raise ModelShelfError("keeper disappeared; original file kept")
        # Rename the verified link over the extra name. The keeper still exists,
        # so this does not remove the last copy of the bytes.
        os.replace(temporary, duplicate)
    except Exception:
        if os.path.lexists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
        raise


def _link_target(keeper: str, directory: str) -> str:
    try:
        return os.path.relpath(keeper, directory)
    except ValueError:
        # relpath fails across Windows drives. An absolute target still works.
        return os.path.abspath(keeper)


def _ensure_log_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        raise ModelShelfError(f"undo log directory does not exist: {parent}")


def _append_undo(path: str, record: dict) -> None:
    line = json.dumps(record, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def undo(log_path: str, *, apply: bool) -> DedupeResult:
    """Copy linked files back to independent files, using an undo log.

    A record is skipped when the bytes no longer match the logged hash.
    The keeper recorded in the log is not deleted.
    """
    if not os.path.isfile(log_path):
        raise ModelShelfError(f"undo log not found: {log_path}")
    result = DedupeResult(dry_run=not apply, mode="undo")
    records = _read_undo(log_path)
    for record in reversed(records):
        path = record["path"]
        expected = record["sha256"]
        if not os.path.lexists(path):
            result.actions.append(Action("skip", path, reason="path is missing"))
            result.failures += 1
            continue
        try:
            current = sha256_file(path)
        except OSError as exc:
            result.actions.append(Action("skip", path, reason=exc.strerror or str(exc)))
            result.failures += 1
            continue
        if current != expected:
            result.actions.append(
                Action("skip", path, reason="hash does not match the undo log; left untouched")
            )
            result.failures += 1
            continue
        target = record.get("target", "")
        if _already_independent(path, target):
            result.actions.append(Action("skip", path, reason="already an independent file"))
            continue
        if not apply:
            result.actions.append(Action("restore", path, nbytes=int(record.get("size") or 0)))
            continue
        try:
            _restore_independent(path, expected)
        except (ModelShelfError, OSError) as exc:
            message = str(exc) if isinstance(exc, ModelShelfError) else (exc.strerror or str(exc))
            result.actions.append(Action("skip", path, reason=message))
            result.failures += 1
            continue
        result.actions.append(Action("restore", path, nbytes=int(record.get("size") or 0)))
    return result


def _already_independent(path: str, target: str) -> bool:
    if os.path.islink(path):
        return False
    if not target or not os.path.exists(target):
        return True
    try:
        return not os.path.samefile(path, target)
    except OSError:
        return False


def _restore_independent(path: str, expected_hash: str) -> None:
    """Replace path with a new file that holds the same bytes.

    The new file is written and hashed first. The old directory entry is
    replaced only after that check. If path is a hard link, the other names
    keep the original inode.
    """
    parent = os.path.dirname(path) or "."
    temporary = os.path.join(parent, f".model-shelf-undo-{os.getpid()}-{uuid.uuid4().hex}.tmp")
    try:
        with open(path, "rb") as source, open(temporary, "wb") as dest:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                dest.write(block)
            dest.flush()
            os.fsync(dest.fileno())
        if sha256_file(temporary) != expected_hash:
            raise ModelShelfError("restored copy hash did not match; original name kept")
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
        raise


def _read_undo(path: str) -> list[dict]:
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ModelShelfError(f"undo log line {number} is not valid JSON") from exc
            if not isinstance(record, dict):
                raise ModelShelfError(f"undo log line {number} is not a record")
            if record.get("version") != UNDO_VERSION:
                raise ModelShelfError(f"undo log line {number} has an unsupported version")
            if record.get("action") != "replace" or not record.get("path") or not record.get("sha256"):
                raise ModelShelfError(f"undo log line {number} is incomplete")
            records.append(record)
    return records
