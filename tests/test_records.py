"""Tags, search, and export stay on the local catalogue."""

from __future__ import annotations

import csv
import io
import json
import os

from model_shelf.cli import run
from model_shelf.records import export_rows, search_models, tag_model
from model_shelf.scan import scan

from conftest import safetensors_bytes


def _seed(catalogue, tmp_path):
    root = tmp_path / "models"
    (root / "checkpoints").mkdir(parents=True)
    (root / "loras").mkdir()
    lora = root / "loras" / "example.safetensors"
    other = root / "checkpoints" / "other.safetensors"
    lora.write_bytes(safetensors_bytes(["lora_unet.lora_down.weight", "lora_unet.lora_up.weight"]))
    other.write_bytes(b"checkpoint-bytes")
    scan(catalogue, [str(root)])
    return lora, other


def test_tag_search_and_export_round_trip(catalogue, tmp_path):
    lora, other = _seed(catalogue, tmp_path)
    row = tag_model(
        catalogue,
        str(lora),
        source="https://example.com/models/example",
        licence="example-licence",
        notes="base example",
        tags=["example", "sd"],
        remove_tags=[],
    )
    assert row["source_url"] == "https://example.com/models/example"
    assert row["tags"] == ["example", "sd"]

    found = search_models(
        catalogue,
        name="EXAMPLE",
        model_type="LoRA",
        tag="example",
        licence="Example-Licence",
    )
    assert [item["path"] for item in found] == [row["path"]]

    assert search_models(catalogue, name="example", model_type=None, tag="sdxl", licence=None) == []
    assert search_models(catalogue, name="other", model_type="lora", tag=None, licence=None) == []
    named = search_models(catalogue, name="example", model_type=None, tag=None, licence=None)
    assert len(named) == 1

    text_encoder = search_models(
        catalogue, name=None, model_type="text encoder", tag=None, licence=None
    )
    assert text_encoder == []

    tag_model(
        catalogue,
        str(lora),
        source=None,
        licence=None,
        notes=None,
        tags=[],
        remove_tags=["sd"],
    )
    remaining = search_models(catalogue, name=None, model_type="lora", tag="example", licence=None)
    assert remaining[0]["tags"] == ["example"]

    payload = json.loads(export_rows(catalogue.iter_models(), "json"))
    by_name = {item["path"]: item for item in payload}
    assert by_name[row["path"]]["type"] == "lora"
    assert by_name[row["path"]]["licence"] == "example-licence"
    assert by_name[row["path"]]["tags"] == ["example"]
    assert by_name[catalogue.get(other)["path"]]["type"] == "unknown"

    table = csv.DictReader(io.StringIO(export_rows(catalogue.iter_models(), "csv")))
    rows = list(table)
    assert {item["type"] for item in rows} == {"lora", "unknown"}
    markdown = export_rows(catalogue.iter_models(), "markdown")
    assert markdown.startswith("| path |")
    assert "example-licence" in markdown


def test_licence_search_treats_wildcards_as_text(catalogue, tmp_path):
    lora, other = _seed(catalogue, tmp_path)
    tag_model(
        catalogue,
        str(lora),
        source=None,
        licence="example",
        notes=None,
        tags=[],
        remove_tags=[],
    )
    tag_model(
        catalogue,
        str(other),
        source=None,
        licence="100%_done",
        notes=None,
        tags=[],
        remove_tags=[],
    )

    def names(licence):
        return [
            os.path.basename(row["path"])
            for row in search_models(
                catalogue, name=None, model_type=None, tag=None, licence=licence
            )
        ]

    assert names("100%") == ["other.safetensors"]
    assert names("%") == ["other.safetensors"]
    assert names("_") == ["other.safetensors"]
    assert names("example") == ["example.safetensors"]


def test_cli_export_does_not_overwrite(catalogue, tmp_path, capsys):
    _seed(catalogue, tmp_path)
    output = tmp_path / "catalogue.json"
    output.write_text("[]\n", encoding="utf-8")
    code = run(["--db", str(catalogue.path), "export", "--json", "--output", str(output)])
    assert code == 1
    assert output.read_text(encoding="utf-8") == "[]\n"
    code = run(
        ["--db", str(catalogue.path), "export", "--json", "--output", str(output), "--force"]
    )
    assert code == 0
    body = json.loads(output.read_text(encoding="utf-8"))
    assert len(body) == 2
    code = run(["--db", str(catalogue.path), "export", "--markdown"])
    assert code == 0
    assert "| path |" in capsys.readouterr().out


def test_tag_requires_a_scanned_path_and_a_field(catalogue, tmp_path, capsys):
    root = tmp_path / "models"
    root.mkdir()
    missing = root / "missing.safetensors"
    missing.write_bytes(b"bytes")
    code = run(
        ["--db", str(catalogue.path), "tag", str(missing), "--notes", "hello"]
    )
    # catalogue fixture creates the db, but the file was not scanned.
    assert code == 1
    assert "not in the catalogue" in capsys.readouterr().err

    scanned = root / "example.bin"
    scanned.write_bytes(b"bytes")
    scan(catalogue, [str(root)])
    code = run(["--db", str(catalogue.path), "tag", str(scanned)])
    assert code == 1
    assert "pass --source" in capsys.readouterr().err
