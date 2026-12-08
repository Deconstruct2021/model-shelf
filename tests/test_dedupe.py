"""Duplicate reports and link replacement, including the cases that must not delete data."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from model_shelf.cli import run
from model_shelf.dedupe import default_undo_log
from model_shelf.dupes import duplicate_groups, total_recoverable
from model_shelf.scan import scan

from conftest import requires_hardlink, requires_symlink


PAYLOAD = b"model-shelf-example-bytes"


def _write_pair(root):
    root.mkdir(parents=True, exist_ok=True)
    keeper = root / "a.safetensors"
    extra = root / "b.safetensors"
    keeper.write_bytes(PAYLOAD)
    extra.write_bytes(PAYLOAD)
    return keeper, extra


def _scan(catalogue, root):
    scan(catalogue, [str(root)])


def test_dupes_report_recoverable_bytes_and_ignore_existing_links(catalogue, tmp_path):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    _scan(catalogue, root)
    groups = duplicate_groups(catalogue)
    assert len(groups) == 1
    assert groups[0].recoverable_bytes == len(PAYLOAD)
    assert total_recoverable(groups) == len(PAYLOAD)
    assert {os.path.basename(item.path) for item in groups[0].files} == {
        "a.safetensors",
        "b.safetensors",
    }

    try:
        os.link(keeper, root / "c.safetensors")
    except OSError as exc:
        pytest.skip(f"hard links are not supported on this filesystem: {exc}")
    _scan(catalogue, root)
    # a and c share an inode. b is still a separate copy, so one file of space remains.
    assert total_recoverable(duplicate_groups(catalogue)) == len(PAYLOAD)


def test_dry_run_is_the_default_and_writes_nothing(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    code = run(["--db", str(catalogue.path), "scan", str(root)])
    assert code == 0
    before = (keeper.stat().st_ino, extra.stat().st_ino, extra.read_bytes())
    code = run(["--db", str(catalogue.path), "dedupe"])
    assert code == 0
    output = capsys.readouterr().out
    assert "dry-run: no files changed" in output
    assert "link  hard" in output
    assert f"recoverable_bytes={len(PAYLOAD)}" in output
    assert (keeper.stat().st_ino, extra.stat().st_ino, extra.read_bytes()) == before
    assert not os.path.exists(default_undo_log(catalogue.path))


def test_explicit_dry_run_flag_matches_the_default(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    _write_pair(root)
    assert run(["--db", str(catalogue.path), "scan", str(root)]) == 0
    assert run(["--db", str(catalogue.path), "dedupe", "--dry-run", "--link", "hard"]) == 0
    assert "dry-run: no files changed" in capsys.readouterr().out


def test_apply_and_dry_run_together_is_an_error(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    _write_pair(root)
    scan(catalogue, [str(root)])
    code = run(["--db", str(catalogue.path), "dedupe", "--apply", "--dry-run"])
    assert code == 1
    assert "only one" in capsys.readouterr().err


@requires_hardlink
def test_apply_hardlink_keeps_one_copy_and_undo_restores_bytes(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    nested = root / "nested"
    nested.mkdir(parents=True)
    keeper = root / "a.safetensors"
    second = nested / "b.safetensors"
    third = nested / "c.safetensors"
    for path in (keeper, second, third):
        path.write_bytes(PAYLOAD)
    scan(catalogue, [str(root)])
    keeper_inode = keeper.stat().st_ino
    log_path = tmp_path / "undo.jsonl"

    code = run(
        [
            "--db",
            str(catalogue.path),
            "dedupe",
            "--link",
            "hard",
            "--apply",
            "--undo-log",
            str(log_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "apply:" in captured.out
    assert f"undo_log={log_path}" in captured.out
    assert keeper.stat().st_ino == keeper_inode
    assert not keeper.is_symlink()
    for path in (second, third):
        assert path.read_bytes() == PAYLOAD
        assert os.path.samefile(path, keeper)
        assert not path.is_symlink()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert {os.path.basename(record["path"]) for record in records} == {
        "b.safetensors",
        "c.safetensors",
    }
    assert {record["target"] for record in records} == {os.path.abspath(keeper)}
    assert {record["sha256"] for record in records} == {hashlib.sha256(PAYLOAD).hexdigest()}
    assert {record["link"] for record in records} == {"hard"}

    # Already one inode, so a second apply must not append another undo record.
    code = run(
        [
            "--db",
            str(catalogue.path),
            "dedupe",
            "--link",
            "hard",
            "--apply",
            "--undo-log",
            str(log_path),
        ]
    )
    assert code == 0
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 2
    capsys.readouterr()

    code = run(["--db", str(catalogue.path), "dedupe", "--undo", str(log_path)])
    assert code == 0
    assert "dry-run: no files changed" in capsys.readouterr().out
    assert os.path.samefile(second, keeper)

    code = run(["--db", str(catalogue.path), "dedupe", "--undo", str(log_path), "--apply"])
    assert code == 0, capsys.readouterr().err
    inodes = {path.stat().st_ino for path in (keeper, second, third)}
    assert len(inodes) == 3
    for path in (keeper, second, third):
        assert path.read_bytes() == PAYLOAD
        assert not path.is_symlink()
    assert keeper.stat().st_ino == keeper_inode


@requires_hardlink
def test_undo_refuses_when_the_bytes_changed(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    scan(catalogue, [str(root)])
    log_path = tmp_path / "undo.jsonl"
    assert (
        run(
            [
                "--db",
                str(catalogue.path),
                "dedupe",
                "--apply",
                "--undo-log",
                str(log_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    edited = b"X" * len(PAYLOAD)
    with extra.open("r+b") as handle:
        handle.write(edited)
        handle.flush()
    code = run(["--db", str(catalogue.path), "dedupe", "--undo", str(log_path), "--apply"])
    captured = capsys.readouterr()
    assert code == 1
    assert "hash does not match the undo log" in captured.out
    assert os.path.samefile(keeper, extra)
    assert keeper.read_bytes() == edited


def test_hash_mismatch_leaves_both_files_untouched(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    scan(catalogue, [str(root)])
    extra.write_bytes(b"this is different content")
    inode = extra.stat().st_ino
    code = run(["--db", str(catalogue.path), "dedupe", "--apply"])
    captured = capsys.readouterr()
    assert code == 1
    assert "hash does not match the catalogue" in captured.out
    assert extra.read_bytes() == b"this is different content"
    assert extra.stat().st_ino == inode
    assert keeper.read_bytes() == PAYLOAD
    assert not os.path.exists(default_undo_log(catalogue.path))


def test_last_copy_is_not_replaced_when_the_other_path_is_gone(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    scan(catalogue, [str(root)])
    extra.unlink()
    inode = keeper.stat().st_ino
    code = run(["--db", str(catalogue.path), "dedupe", "--apply"])
    assert code == 0
    assert keeper.read_bytes() == PAYLOAD
    assert keeper.stat().st_ino == inode
    assert not keeper.is_symlink()
    output = capsys.readouterr().out
    assert "link  hard" not in output
    assert "no files were changed" in output


def test_hardlink_across_volumes_is_not_attempted(catalogue, tmp_path, monkeypatch, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    scan(catalogue, [str(root)])

    def device(path):
        name = os.path.basename(path)
        if name.startswith("a"):
            return 1
        if name.startswith("b"):
            return 2
        raise AssertionError(f"unexpected device check for {path}")

    def forbid_link(*_args, **_kwargs):
        raise AssertionError("hard link was attempted across volumes")

    monkeypatch.setattr("model_shelf.dedupe.device_id", device)
    monkeypatch.setattr(os, "link", forbid_link)
    code = run(["--db", str(catalogue.path), "dedupe", "--link", "hard", "--apply"])
    captured = capsys.readouterr()
    assert code == 0
    assert "different volume" in captured.out
    assert "volume" in captured.err
    assert keeper.read_bytes() == PAYLOAD
    assert extra.read_bytes() == PAYLOAD
    assert keeper.stat().st_ino != extra.stat().st_ino


@requires_symlink
def test_apply_symlink_and_undo(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    scan(catalogue, [str(root)])
    log_path = tmp_path / "undo.jsonl"
    code = run(
        [
            "--db",
            str(catalogue.path),
            "dedupe",
            "--link",
            "sym",
            "--apply",
            "--undo-log",
            str(log_path),
        ]
    )
    assert code == 0, capsys.readouterr().err
    assert extra.is_symlink()
    assert os.readlink(extra) == keeper.name
    assert os.path.samefile(extra, keeper)
    assert keeper.read_bytes() == PAYLOAD
    assert not keeper.is_symlink()
    record = json.loads(log_path.read_text(encoding="utf-8"))
    assert record["link"] == "sym"
    assert record["target"] == os.path.abspath(keeper)

    code = run(["--db", str(catalogue.path), "dedupe", "--undo", str(log_path), "--apply"])
    assert code == 0
    assert not extra.is_symlink()
    assert extra.read_bytes() == PAYLOAD
    assert keeper.read_bytes() == PAYLOAD
    assert extra.stat().st_ino != keeper.stat().st_ino


def test_symlink_failure_keeps_the_file_and_explains_windows(catalogue, tmp_path, monkeypatch, capsys):
    root = tmp_path / "models"
    keeper, extra = _write_pair(root)
    scan(catalogue, [str(root)])

    def fail_symlink(*_args, **_kwargs):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "symlink", fail_symlink)
    monkeypatch.setattr("model_shelf.dedupe.sys.platform", "win32")
    code = run(["--db", str(catalogue.path), "dedupe", "--link", "sym", "--apply"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Developer Mode" in captured.err or "Developer Mode" in captured.out
    assert "Prefer --link hard" in captured.out or "Prefer --link hard" in captured.err
    assert extra.read_bytes() == PAYLOAD
    assert not extra.is_symlink()
    assert keeper.read_bytes() == PAYLOAD


def test_windows_symlink_dry_run_explains_the_privilege(catalogue, tmp_path, monkeypatch, capsys):
    root = tmp_path / "models"
    _write_pair(root)
    scan(catalogue, [str(root)])
    monkeypatch.setattr("model_shelf.dedupe.sys.platform", "win32")
    code = run(["--db", str(catalogue.path), "dedupe", "--link", "sym"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Developer Mode" in captured.err
    assert "Hard links" in captured.err
    assert "dry-run: no files changed" in captured.out


def test_undo_rejects_a_broken_log(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    _write_pair(root)
    scan(catalogue, [str(root)])
    log_path = tmp_path / "undo.jsonl"
    log_path.write_text("{not json}\n", encoding="utf-8")
    code = run(["--db", str(catalogue.path), "dedupe", "--undo", str(log_path), "--apply"])
    assert code == 1
    assert "not valid JSON" in capsys.readouterr().err


def test_default_undo_log_sits_beside_the_catalogue(catalogue, tmp_path, capsys):
    if not os.path.exists(catalogue.path):
        pytest.skip("catalogue was not created")
    root = tmp_path / "models"
    _write_pair(root)
    scan(catalogue, [str(root)])
    try:
        probe_a = tmp_path / "probe-a"
        probe_b = tmp_path / "probe-b"
        probe_a.write_bytes(b"x")
        os.link(probe_a, probe_b)
    except OSError as exc:
        pytest.skip(f"hard links are not supported on this filesystem: {exc}")
    code = run(["--db", str(catalogue.path), "dedupe", "--apply"])
    assert code == 0
    expected = default_undo_log(catalogue.path)
    assert os.path.isfile(expected)
    assert f"undo_log={expected}" in capsys.readouterr().out
