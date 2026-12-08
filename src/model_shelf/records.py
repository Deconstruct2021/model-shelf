"""Tags, search, and catalogue export. Text in, text out. No network."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

from .db import Catalogue
from .detect import canonical_type
from .errors import ModelShelfError

EXPORT_FIELDS = (
    "path",
    "size",
    "mtime",
    "sha256",
    "type",
    "source_url",
    "licence",
    "notes",
    "tags",
    "link",
)

_LIMITS = {
    "source": 2000,
    "licence": 500,
    "notes": 4000,
    "tag": 100,
}


def clean_text(value: str, *, field: str) -> str:
    if "\n" in value or "\r" in value or "\t" in value:
        raise ModelShelfError(f"{field} cannot contain line breaks")
    limit = _LIMITS[field]
    if len(value) > limit:
        raise ModelShelfError(f"{field} is longer than {limit} characters")
    return value


def clean_tag(value: str) -> str:
    text = clean_text(value, field="tag").strip()
    if not text:
        raise ModelShelfError("tag is empty")
    if any(char.isspace() for char in text) or "," in text or ";" in text:
        raise ModelShelfError("a tag cannot contain spaces, commas, or semicolons")
    return text


def tag_model(
    catalogue: Catalogue,
    path: str,
    *,
    source: str | None,
    licence: str | None,
    notes: str | None,
    tags: list[str],
    remove_tags: list[str],
) -> dict[str, Any]:
    if source is None and licence is None and notes is None and not tags and not remove_tags:
        raise ModelShelfError("pass --source, --licence, --notes, --tag, or --remove-tag")
    if source is not None:
        source = clean_text(source, field="source")
    if licence is not None:
        licence = clean_text(licence, field="licence")
    if notes is not None:
        notes = clean_text(notes, field="notes")
    row = catalogue.update_metadata(
        path,
        source_url=source,
        licence=licence,
        notes=notes,
        set_source=source is not None,
        set_licence=licence is not None,
        set_notes=notes is not None,
    )
    for name in tags:
        catalogue.add_tag(row["path"], clean_tag(name))
    for name in remove_tags:
        catalogue.remove_tag(row["path"], clean_tag(name))
    updated = catalogue.get(row["path"])
    if updated is None:
        raise ModelShelfError(f"not in the catalogue: {path}")
    return updated


def search_models(
    catalogue: Catalogue,
    *,
    name: str | None,
    model_type: str | None,
    tag: str | None,
    licence: str | None,
) -> list[dict[str, Any]]:
    stored_type = None
    if model_type is not None:
        stored_type = canonical_type(model_type)
        if stored_type is None:
            raise ModelShelfError(
                "unknown type. Use checkpoint, lora, vae, text_encoder, upscaler, or unknown."
            )
    return catalogue.search(name=name, model_type=stored_type, tag=tag, licence=licence)


def format_mtime(mtime_ns: int) -> str:
    seconds, nanos = divmod(int(mtime_ns), 1_000_000_000)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{stamp}.{nanos:09d}Z"


def format_search(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "no matches\n"
    blocks = [format_record(row).rstrip("\n") for row in rows]
    return "\n\n".join(blocks) + "\n"


def format_record(row: dict[str, Any]) -> str:
    link = "symlink" if row.get("is_symlink") else "file"
    tags = ", ".join(row.get("tags") or [])
    lines = [
        f"path={row['path']}",
        f"type={row['model_type']}",
        f"size={row['size']}",
        f"sha256={row['sha256']}",
        f"source={row.get('source_url') or ''}",
        f"licence={row.get('licence') or ''}",
        f"notes={row.get('notes') or ''}",
        f"tags={tags}",
        f"link={link}",
    ]
    return "\n".join(lines) + "\n"


def export_rows(rows: list[dict[str, Any]], kind: str) -> str:
    if kind == "json":
        return _export_json(rows)
    if kind == "csv":
        return _export_csv(rows)
    if kind == "markdown":
        return _export_markdown(rows)
    raise ModelShelfError("export format must be csv, json, or markdown")


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": row["path"],
        "size": row["size"],
        "mtime": format_mtime(row["mtime_ns"]),
        "sha256": row["sha256"],
        "type": row["model_type"],
        "source_url": row.get("source_url"),
        "licence": row.get("licence"),
        "notes": row.get("notes"),
        "tags": list(row.get("tags") or []),
        "link": "symlink" if row.get("is_symlink") else "file",
    }


def _export_json(rows: list[dict[str, Any]]) -> str:
    payload = [_public(row) for row in rows]
    return json.dumps(payload, indent=2) + "\n"


def _export_csv(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        public = _public(row)
        public["tags"] = ";".join(public["tags"])
        public["source_url"] = public["source_url"] or ""
        public["licence"] = public["licence"] or ""
        public["notes"] = public["notes"] or ""
        writer.writerow(public)
    return buffer.getvalue()


def _export_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(EXPORT_FIELDS) + " |"
    rule = "| " + " | ".join("---" for _ in EXPORT_FIELDS) + " |"
    lines = [header, rule]
    for row in rows:
        public = _public(row)
        cells = []
        for field in EXPORT_FIELDS:
            value = public[field]
            if field == "tags":
                value = ", ".join(value)
            elif value is None:
                value = ""
            cells.append(_markdown_cell(str(value)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
