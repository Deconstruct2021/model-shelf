"""Write text files without clobbering an existing file by surprise."""

from __future__ import annotations

import os
import sys

from .errors import ModelShelfError


def write_text_file(path: str, text: str, *, force: bool) -> None:
    """Write UTF-8 text. Refuse to overwrite, or to follow a symlink.

    The bytes land in a temporary file in the same directory and are renamed
    into place only after the write finishes.
    """
    if os.path.islink(path):
        raise ModelShelfError(f"refusing to write through a symlink: {path}")
    if os.path.isdir(path):
        raise ModelShelfError(f"output path is a directory: {path}")
    if os.path.exists(path) and not force:
        raise ModelShelfError(f"file exists: {path} (pass --force to overwrite)")
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        raise ModelShelfError(f"directory does not exist: {parent}")
    temporary = f"{path}.{os.getpid()}.model-shelf-tmp"
    if os.path.exists(temporary):
        raise ModelShelfError(f"temporary file already exists: {temporary}")
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
        raise


def write_stdout(text: str) -> None:
    sys.stdout.write(text)
    if text and not text.endswith("\n"):
        sys.stdout.write("\n")
