"""SQLite catalogue. The database is a local file. Nothing here uses the network."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from .errors import ModelShelfError
from .paths import normal_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    model_type TEXT NOT NULL,
    is_symlink INTEGER NOT NULL DEFAULT 0,
    source_url TEXT,
    licence TEXT,
    notes TEXT,
    scanned_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tags (
    model_id INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    PRIMARY KEY (model_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_models_sha256 ON models(sha256);
CREATE INDEX IF NOT EXISTS idx_models_type ON models(model_type);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def like_contains(text: str) -> str:
    """LIKE pattern that matches a substring, with % and _ treated as text."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class Catalogue:
    """One SQLite file of model rows and tags."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = normal_path(path)
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Catalogue:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        try:
            yield
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def get(self, path: str) -> dict[str, Any] | None:
        stored = normal_path(path)
        row = self.conn.execute("SELECT * FROM models WHERE path = ?", (stored,)).fetchone()
        if row is None and os.name == "nt":
            wanted = os.path.normcase(stored)
            for candidate in self.conn.execute("SELECT * FROM models"):
                if os.path.normcase(candidate["path"]) == wanted:
                    row = candidate
                    break
        if row is None:
            return None
        return self._with_tags(row)

    def upsert_file(
        self,
        *,
        path: str,
        size: int,
        mtime_ns: int,
        sha256: str,
        model_type: str,
        is_symlink: bool,
    ) -> None:
        """Insert or refresh a file. Source, licence, notes, and tags are kept."""
        self.conn.execute(
            """
            INSERT INTO models (
                path, size, mtime_ns, sha256, model_type, is_symlink, scanned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                size = excluded.size,
                mtime_ns = excluded.mtime_ns,
                sha256 = excluded.sha256,
                model_type = excluded.model_type,
                is_symlink = excluded.is_symlink,
                scanned_at = excluded.scanned_at
            """,
            (
                normal_path(path),
                size,
                mtime_ns,
                sha256,
                model_type,
                1 if is_symlink else 0,
                utc_now(),
            ),
        )

    def touch(self, path: str) -> None:
        """Refresh scanned_at without changing the cached hash."""
        self.conn.execute(
            "UPDATE models SET scanned_at = ? WHERE path = ?",
            (utc_now(), normal_path(path)),
        )

    def delete_path(self, path: str) -> None:
        self.conn.execute("DELETE FROM models WHERE path = ?", (normal_path(path),))

    def all_paths(self) -> list[str]:
        return [row[0] for row in self.conn.execute("SELECT path FROM models ORDER BY path")]

    def iter_models(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM models ORDER BY path").fetchall()
        return [self._with_tags(row) for row in rows]

    def hash_groups(self) -> list[tuple[str, list[dict[str, Any]]]]:
        """Groups of two or more catalogue rows that share a SHA-256."""
        found = self.conn.execute(
            """
            SELECT sha256 FROM models
            GROUP BY sha256
            HAVING COUNT(*) > 1
            ORDER BY sha256
            """
        ).fetchall()
        groups: list[tuple[str, list[dict[str, Any]]]] = []
        for (digest,) in found:
            rows = self.conn.execute(
                "SELECT * FROM models WHERE sha256 = ? ORDER BY path",
                (digest,),
            ).fetchall()
            groups.append((digest, [dict(row) for row in rows]))
        return groups

    def update_metadata(
        self,
        path: str,
        *,
        source_url: str | None = None,
        licence: str | None = None,
        notes: str | None = None,
        set_source: bool = False,
        set_licence: bool = False,
        set_notes: bool = False,
    ) -> dict[str, Any]:
        row = self.get(path)
        if row is None:
            raise ModelShelfError(
                f"not in the catalogue: {path}. Run scan on its directory first."
            )
        assignments: list[str] = []
        values: list[Any] = []
        if set_source:
            assignments.append("source_url = ?")
            values.append(source_url)
        if set_licence:
            assignments.append("licence = ?")
            values.append(licence)
        if set_notes:
            assignments.append("notes = ?")
            values.append(notes)
        if assignments:
            values.append(row["path"])
            self.conn.execute(
                f"UPDATE models SET {', '.join(assignments)} WHERE path = ?",
                values,
            )
            self.conn.commit()
        updated = self.get(row["path"])
        if updated is None:
            raise ModelShelfError(f"not in the catalogue: {path}")
        return updated

    def add_tag(self, path: str, tag: str) -> None:
        row = self.get(path)
        if row is None:
            raise ModelShelfError(
                f"not in the catalogue: {path}. Run scan on its directory first."
            )
        for existing in row["tags"]:
            if existing.casefold() == tag.casefold():
                return
        self.conn.execute(
            "INSERT INTO tags (model_id, tag) VALUES (?, ?)",
            (row["id"], tag),
        )
        self.conn.commit()

    def remove_tag(self, path: str, tag: str) -> None:
        row = self.get(path)
        if row is None:
            raise ModelShelfError(
                f"not in the catalogue: {path}. Run scan on its directory first."
            )
        self.conn.execute(
            "DELETE FROM tags WHERE model_id = ? AND lower(tag) = lower(?)",
            (row["id"], tag),
        )
        self.conn.commit()

    def search(
        self,
        *,
        name: str | None = None,
        model_type: str | None = None,
        tag: str | None = None,
        licence: str | None = None,
    ) -> list[dict[str, Any]]:
        from .paths import basename_matches

        sql = "SELECT * FROM models WHERE 1 = 1"
        params: list[Any] = []
        if model_type is not None:
            sql += " AND model_type = ?"
            params.append(model_type)
        if licence is not None:
            sql += " AND lower(coalesce(licence, '')) LIKE ? ESCAPE '\\'"
            params.append(like_contains(licence.casefold()))
        if tag is not None:
            sql += (
                " AND id IN (SELECT model_id FROM tags WHERE lower(tag) = lower(?))"
            )
            params.append(tag)
        sql += " ORDER BY path"
        rows = [
            self._with_tags(row) for row in self.conn.execute(sql, params).fetchall()
        ]
        if name:
            rows = [row for row in rows if basename_matches(row["path"], name)]
        return rows

    def _with_tags(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        tags = self.conn.execute(
            "SELECT tag FROM tags WHERE model_id = ? ORDER BY tag",
            (data["id"],),
        ).fetchall()
        data["tags"] = [item[0] for item in tags]
        return data
