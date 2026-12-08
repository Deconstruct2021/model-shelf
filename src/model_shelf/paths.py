"""Path helpers and the set of files a scan will index."""

from __future__ import annotations

import os

# Extensions people actually store model weights under. ".pt", ".pth", ".ckpt",
# and ".bin" are often pickle containers; model-shelf still treats them as raw
# bytes and never unpickles them. ".pkl" and ".pickle" are skipped on purpose.
MODEL_SUFFIXES = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pt2",
    ".pth",
    ".bin",
    ".gguf",
    ".onnx",
    ".onnx_data",
    ".sft",
)


def is_model_filename(name: str) -> bool:
    """True when the file name looks like a model weight file."""
    lowered = name.lower()
    if lowered.endswith(".onnx.data"):
        return True
    return any(lowered.endswith(suffix) for suffix in MODEL_SUFFIXES)


def normal_path(path: str | os.PathLike[str]) -> str:
    """Absolute path with redundant separators removed. Symlinks stay as given."""
    return os.path.normpath(os.path.abspath(os.fspath(path)))


def path_is_under(path: str, root: str) -> bool:
    """True when path is root or a file inside root, on the same drive."""
    path_n = os.path.normcase(os.path.abspath(path))
    root_n = os.path.normcase(os.path.abspath(root))
    try:
        common = os.path.commonpath([path_n, root_n])
    except ValueError:
        return False
    return common == root_n


def basename_matches(path: str, query: str) -> bool:
    """Case-insensitive name match. A query with a slash matches the full path."""
    needle = query.casefold()
    if "/" in query or "\\" in query:
        return needle in path.casefold()
    return needle in os.path.basename(path).casefold()
