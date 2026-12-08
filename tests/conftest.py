"""Shared fixtures. Link probes run once so skips can name the OS error."""

from __future__ import annotations

import json
import os
import struct
import tempfile

import pytest

from model_shelf.db import Catalogue


def _probe(kind: str) -> tuple[bool, str]:
    try:
        with tempfile.TemporaryDirectory(prefix="model-shelf-probe-") as directory:
            source = os.path.join(directory, "source.bin")
            dest = os.path.join(directory, "dest.bin")
            with open(source, "wb") as handle:
                handle.write(b"probe")
            if kind == "hard":
                os.link(source, dest)
            else:
                os.symlink(source, dest)
            with open(dest, "rb") as handle:
                if handle.read() != b"probe":
                    return False, f"{kind} links do not preserve file bytes here"
        return True, ""
    except OSError as exc:
        detail = exc.strerror or str(exc)
        if kind == "hard":
            return False, f"hard links are not supported on this filesystem: {detail}"
        return (
            False,
            "symlinks are not supported here "
            f"({detail}). On Windows this usually means Developer Mode is off "
            "and the process is not elevated.",
        )


HARDLINKS, HARDLINK_REASON = _probe("hard")
SYMLINKS, SYMLINK_REASON = _probe("sym")

requires_hardlink = pytest.mark.skipif(
    not HARDLINKS,
    reason=HARDLINK_REASON or "hard links are not supported on this filesystem",
)
requires_symlink = pytest.mark.skipif(
    not SYMLINKS,
    reason=SYMLINK_REASON or "symlinks are not supported on this filesystem",
)


def safetensors_bytes(
    keys: list[str],
    metadata: dict | None = None,
    payload: bytes = b"\x00\x01\x02\x03",
    *,
    include_weights: bool = True,
) -> bytes:
    """Build a tiny safetensors file. Weights are optional raw bytes, never objects."""
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    pieces: list[bytes] = []
    offset = 0
    for key in keys:
        header[key] = {
            "dtype": "U8",
            "shape": [len(payload)],
            "data_offsets": [offset, offset + len(payload)],
        }
        if include_weights:
            pieces.append(payload)
            offset += len(payload)
    blob = json.dumps(header).encode("utf-8")
    body = b"".join(pieces) if include_weights else b""
    return struct.pack("<Q", len(blob)) + blob + body


@pytest.fixture
def catalogue(tmp_path):
    shelf = Catalogue(tmp_path / "catalogue.db")
    try:
        yield shelf
    finally:
        shelf.close()
