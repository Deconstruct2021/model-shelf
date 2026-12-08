"""Stream a file through SHA-256 without loading it all at once."""

from __future__ import annotations

import hashlib

# One megabyte keeps the read loop cheap on multi-gigabyte model files
# without holding the file in memory.
CHUNK_BYTES = 1024 * 1024


def sha256_file(path: str, chunk_size: int = CHUNK_BYTES) -> str:
    """Return the lowercase hex SHA-256 of a file's bytes.

    The file is read in chunks. Symbolic links are followed by the normal
    file open, which is what we want when hashing the model a link points at.
    Nothing in this function interprets the bytes.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
