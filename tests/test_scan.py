"""Scanning indexes model files and reuses hashes when size and mtime match."""

from __future__ import annotations

import hashlib
import os
import stat

from model_shelf.hashing import sha256_file
from model_shelf.scan import scan

from conftest import safetensors_bytes


def test_sha256_streams_in_chunks(tmp_path):
    payload = b"hello model shelf\n"
    path = tmp_path / "example.bin"
    path.write_bytes(payload)
    assert sha256_file(str(path), chunk_size=3) == hashlib.sha256(payload).hexdigest()
    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"")
    assert sha256_file(str(empty), chunk_size=7) == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_scan_indexes_model_extensions_and_skips_other_files(catalogue, tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    kept = {
        "example.safetensors": safetensors_bytes(
            ["lora_te_text_model.lora_down.weight", "lora_te_text_model.lora_up.weight"]
        ),
        "example.ckpt": b"ckpt-bytes",
        "example.pt": b"\x80\x04not-really-unpickled",
        "example.pt2": b"pt2",
        "example.pth": b"pth",
        "example.bin": b"bin",
        "example.gguf": b"gguf",
        "example.onnx": b"onnx",
        "example.onnx_data": b"onnx-data",
        "weights.onnx.data": b"onnx-dot-data",
        "example.sft": b"sft",
    }
    for name, payload in kept.items():
        (root / name).write_bytes(payload)
    (root / "notes.txt").write_text("notes", encoding="utf-8")
    (root / "weights.pkl").write_bytes(b"\x80\x04pickle")
    (root / "weights.pickle").write_bytes(b"\x80\x04pickle")
    nested = root / "nested"
    nested.mkdir()
    (nested / "nested.safetensors").write_bytes(b"nested")

    stats = scan(catalogue, [str(root)])
    paths = {os.path.basename(path): path for path in catalogue.all_paths()}
    assert stats.indexed == len(kept) + 1
    assert stats.hashed == stats.indexed
    assert "notes.txt" not in paths
    assert "weights.pkl" not in paths
    assert "weights.pickle" not in paths
    row = catalogue.get(paths["example.safetensors"])
    assert row["model_type"] == "lora"
    assert row["sha256"] == hashlib.sha256(kept["example.safetensors"]).hexdigest()
    assert catalogue.get(paths["example.pt"])["model_type"] == "unknown"
    assert catalogue.get(paths["example.pt"])["sha256"] == hashlib.sha256(
        kept["example.pt"]
    ).hexdigest()


def test_scan_does_not_follow_directory_symlinks(catalogue, tmp_path):
    root = tmp_path / "library"
    real = root / "checkpoints"
    real.mkdir(parents=True)
    (real / "example.safetensors").write_bytes(b"weights")
    try:
        os.symlink(real, root / "alias", target_is_directory=True)
    except (OSError, TypeError, NotImplementedError) as exc:
        # Some platforms reject the directory flag; a plain symlink is enough.
        try:
            os.symlink(real, root / "alias")
        except OSError:
            import pytest

            pytest.skip(f"this platform cannot create a directory symlink: {exc}")
    stats = scan(catalogue, [str(root)])
    assert stats.indexed == 1
    assert len(catalogue.all_paths()) == 1


def test_file_symlink_is_indexed_and_not_treated_as_a_second_full_copy(catalogue, tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    original = root / "example.safetensors"
    payload = safetensors_bytes(
        ["encoder.conv_in.weight", "decoder.conv_out.weight", "quant_conv.weight"]
    )
    original.write_bytes(payload)
    link = root / "link.safetensors"
    try:
        os.symlink(original, link)
    except OSError as exc:
        import pytest

        pytest.skip(f"this platform cannot create a symlink: {exc}")
    stats = scan(catalogue, [str(root)])
    assert stats.indexed == 2
    linked = catalogue.get(link)
    assert linked["is_symlink"] == 1
    assert linked["model_type"] == "vae"
    assert linked["sha256"] == catalogue.get(original)["sha256"]


def test_rescan_reuses_hash_until_size_or_mtime_changes(catalogue, tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    path = root / "example.bin"
    path.write_bytes(b"aaaa")
    calls = {"n": 0}
    real = sha256_file

    def counting(file, chunk_size=1024 * 1024):
        calls["n"] += 1
        return real(file, chunk_size)

    monkeypatch.setattr("model_shelf.scan.sha256_file", counting)
    first = scan(catalogue, [str(root)])
    assert first.hashed == 1
    assert calls["n"] == 1
    original = catalogue.get(path)["sha256"]

    second = scan(catalogue, [str(root)])
    assert second.reused == 1
    assert second.hashed == 0
    assert calls["n"] == 1

    info = path.stat()
    path.write_bytes(b"bbbb")
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    restored = path.stat().st_mtime_ns == info.st_mtime_ns and path.stat().st_size == 4
    if restored:
        third = scan(catalogue, [str(root)])
        assert third.reused == 1
        assert calls["n"] == 1
        assert catalogue.get(path)["sha256"] == original
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    fourth = scan(catalogue, [str(root)])
    assert fourth.hashed == 1
    assert calls["n"] == 2
    assert catalogue.get(path)["sha256"] == hashlib.sha256(b"bbbb").hexdigest()


def test_scan_prunes_missing_files_only_under_the_scanned_root(catalogue, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    gone = first / "gone.safetensors"
    kept = second / "kept.safetensors"
    gone.write_bytes(b"gone")
    kept.write_bytes(b"kept")
    scan(catalogue, [str(first), str(second)])
    gone.unlink()
    stats = scan(catalogue, [str(first)])
    assert stats.removed == 1
    names = [os.path.basename(path) for path in catalogue.all_paths()]
    assert names == ["kept.safetensors"]


def test_tags_survive_rescan(catalogue, tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    path = root / "example.safetensors"
    path.write_bytes(safetensors_bytes(["lora_unet.lora_down.weight"]))
    scan(catalogue, [str(root)])
    catalogue.update_metadata(str(path), licence="example-licence", set_licence=True)
    catalogue.add_tag(str(path), "example")
    path.write_bytes(
        safetensors_bytes(
            ["encoder.conv_in.weight", "decoder.conv_out.weight", "quant_conv.weight"]
        )
    )
    scan(catalogue, [str(root)])
    row = catalogue.get(path)
    assert row["model_type"] == "vae"
    assert row["licence"] == "example-licence"
    assert row["tags"] == ["example"]


def test_unreadable_file_is_skipped(catalogue, tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    path = root / "example.bin"
    path.write_bytes(b"mode-zero-bytes")
    path.chmod(0)
    try:
        try:
            path.read_bytes()
        except OSError:
            pass
        else:
            import pytest

            pytest.skip("this user can still read a mode-0 file")
        stats = scan(catalogue, [str(root)])
        assert stats.skipped == 1
        assert stats.indexed == 0
        assert stats.warnings
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
