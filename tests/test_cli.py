"""Command line defaults, catalogue location, and offline behaviour."""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest

from model_shelf.cli import run


def test_version_and_help():
    with pytest.raises(SystemExit) as caught:
        run(["--version"])
    assert caught.value.code == 0

    env = os.environ.copy()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "model_shelf", "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0
    assert "scan" in completed.stdout
    assert "network" in completed.stdout.lower()

    dedupe_help = subprocess.run(
        [sys.executable, "-m", "model_shelf", "dedupe", "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert dedupe_help.returncode == 0
    assert "--apply" in dedupe_help.stdout
    assert "--dry-run" in dedupe_help.stdout
    assert "Developer Mode" in dedupe_help.stdout
    assert "--link" in dedupe_help.stdout


def test_db_flag_before_or_after_the_command_and_env(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    (root / "example.safetensors").write_bytes(b"abc")
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"
    assert run(["--db", str(first), "scan", str(root)]) == 0
    assert run(["scan", "--db", str(second), str(root)]) == 0
    third = tmp_path / "third.db"
    assert run(["--db=" + str(third), "scan", str(root)]) == 0
    assert run(["dupes", "--db", str(first)]) == 0
    assert first.exists() and second.exists() and third.exists()

    env_db = tmp_path / "env.db"
    monkeypatch.setenv("MODEL_SHELF_DB", str(env_db))
    monkeypatch.chdir(tmp_path)
    assert run(["scan", str(root)]) == 0
    assert env_db.exists()
    assert not (tmp_path / "model-shelf.db").exists()


def test_bad_root_does_not_create_a_database(tmp_path, capsys):
    database = tmp_path / "shelf.db"
    code = run(["--db", str(database), "scan", str(tmp_path / "missing")])
    assert code == 1
    assert "not a directory" in capsys.readouterr().err
    assert not database.exists()


def test_undo_does_not_create_a_catalogue(tmp_path, capsys):
    log_path = tmp_path / "undo.jsonl"
    log_path.write_text("{not json}\n", encoding="utf-8")
    database = tmp_path / "missing.db"
    code = run(["--db", str(database), "dedupe", "--undo", str(log_path)])
    assert code == 1
    assert "not valid JSON" in capsys.readouterr().err
    assert not database.exists()


def test_commands_that_need_a_catalogue_say_so(tmp_path, capsys):
    code = run(["--db", str(tmp_path / "missing.db"), "dupes"])
    assert code == 1
    assert "run scan first" in capsys.readouterr().err


def test_scan_summary(tmp_path, capsys):
    root = tmp_path / "models"
    root.mkdir()
    (root / "example.gguf").write_bytes(b"gguf-bytes")
    code = run(["--db", str(tmp_path / "shelf.db"), "scan", str(root)])
    assert code == 0
    output = capsys.readouterr().out
    assert "indexed=1" in output
    assert "hashed=1" in output
    assert "reused=0" in output


def test_scan_does_not_connect_a_socket(tmp_path, monkeypatch):
    def refuse(self, *_args, **_kwargs):
        raise AssertionError("model-shelf tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    root = tmp_path / "models"
    root.mkdir()
    (root / "example.onnx").write_bytes(b"onnx")
    assert run(["--db", str(tmp_path / "shelf.db"), "scan", str(root)]) == 0
