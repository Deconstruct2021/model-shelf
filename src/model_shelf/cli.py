"""Command line for model-shelf. The tool does not use the network."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .comfy import render_extra_model_paths, sections_from_roots
from .db import Catalogue
from .dedupe import WINDOWS_SYMLINK_NOTE, default_undo_log, dedupe, undo
from .dupes import duplicate_groups, format_dupes
from .errors import ModelShelfError
from .output import write_stdout, write_text_file
from .records import export_rows, format_record, format_search, search_models, tag_model
from .scan import scan

DEFAULT_DB = "model-shelf.db"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-shelf",
        description=(
            "Catalogue local AI model files, list duplicate copies, and write "
            "a ComfyUI extra_model_paths.yaml. Nothing is downloaded. "
            "Weights are not loaded. Pickle files are not opened."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The catalogue is a SQLite file. Pass --db PATH before or after the\n"
            "command. The default is model-shelf.db in the current directory,\n"
            "or the MODEL_SHELF_DB environment variable.\n"
            "\n"
            "model-shelf does not contact the network."
        ),
    )
    parser.add_argument("--db", metavar="PATH", help=f"SQLite catalogue (default: {DEFAULT_DB})")
    parser.add_argument("--version", action="version", version=f"model-shelf {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_cmd = sub.add_parser("scan", help="Index model files under one or more directories")
    scan_cmd.add_argument("roots", nargs="+", help="Directories to index")

    sub.add_parser("dupes", help="List duplicate files and the space extra copies use")

    dedupe_cmd = sub.add_parser(
        "dedupe",
        help="Replace extra copies with hard links or symlinks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Replace extra copies that share a hash with a hard link or a symlink.\n"
            "The default is a dry run: no file is changed unless you pass --apply.\n"
            "\n"
            "Hard links (the default) only work on the same volume. Each volume\n"
            "keeps one copy. A hard link is another name for the same bytes:\n"
            "editing one name in place edits the others, and the bytes remain\n"
            "until the last name is deleted.\n"
            "\n"
            "Symlinks can cross volumes. They break if the target is moved.\n"
            + WINDOWS_SYMLINK_NOTE
            + "\n\n"
            "The last copy is not deleted. --apply hashes both files again\n"
            "before it changes anything, and appends an undo log."
        ),
    )
    dedupe_cmd.add_argument(
        "--link",
        choices=("hard", "sym"),
        default=None,
        help="hard (default) or sym. Hard links are preferred on Windows.",
    )
    dedupe_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would change. This is the default.",
    )
    dedupe_cmd.add_argument(
        "--apply",
        action="store_true",
        help="Replace extra copies. Without this flag, nothing is changed.",
    )
    dedupe_cmd.add_argument(
        "--undo",
        metavar="LOG",
        help="Restore independent files from an undo log. Still needs --apply.",
    )
    dedupe_cmd.add_argument(
        "--undo-log",
        metavar="PATH",
        help="Append undo records here (default: beside the catalogue).",
    )

    comfy_cmd = sub.add_parser(
        "comfy-paths",
        help="Write a ComfyUI extra_model_paths.yaml for the given roots",
        description=(
            "Map folder names under each root to ComfyUI categories and print\n"
            "YAML, or write it to --output. An existing file is left alone\n"
            "unless you pass --force."
        ),
    )
    comfy_cmd.add_argument("roots", nargs="+", help="Model library directories")
    comfy_cmd.add_argument("--name", help="Section name when there is one root")
    comfy_cmd.add_argument("--output", "-o", help="Write YAML here instead of printing it")
    comfy_cmd.add_argument("--force", action="store_true", help="Overwrite --output if it exists")

    tag_cmd = sub.add_parser("tag", help="Attach a source URL, licence, notes, or tags")
    tag_cmd.add_argument("path", help="Model path already in the catalogue")
    tag_cmd.add_argument("--source", help="Source URL to store as text. It is not fetched.")
    tag_cmd.add_argument("--licence", help="Licence note")
    tag_cmd.add_argument("--notes", help="Free-text notes")
    tag_cmd.add_argument("--tag", action="append", default=[], help="Add a tag. Repeatable.")
    tag_cmd.add_argument("--remove-tag", action="append", default=[], help="Remove a tag.")

    search_cmd = sub.add_parser("search", help="Search the catalogue")
    search_cmd.add_argument("--name", help="Substring of the file name, or of the path if it contains a slash")
    search_cmd.add_argument("--type", dest="model_type", help="checkpoint, lora, vae, text_encoder, upscaler, or unknown")
    search_cmd.add_argument("--tag", help="Exact tag (case-insensitive)")
    search_cmd.add_argument("--licence", help="Substring of the licence note")

    export_cmd = sub.add_parser("export", help="Write the catalogue as CSV, JSON, or Markdown")
    format_group = export_cmd.add_mutually_exclusive_group(required=True)
    format_group.add_argument("--csv", action="store_true")
    format_group.add_argument("--json", action="store_true")
    format_group.add_argument("--markdown", action="store_true")
    export_cmd.add_argument("--output", "-o", help="Write here instead of printing")
    export_cmd.add_argument("--force", action="store_true", help="Overwrite --output if it exists")
    return parser


def main(argv: list[str] | None = None) -> None:
    sys.exit(run(argv))


def run(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        db_flag, remaining = _extract_db(raw)
    except ModelShelfError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser = build_parser()
    args = parser.parse_args(remaining)
    args.db = _resolve_db(db_flag)
    try:
        if args.command == "comfy-paths":
            return _cmd_comfy(args)
        # Undo reads the log and the linked files. It does not need the catalogue,
        # and it must not create a new database just to restore names.
        if args.command == "dedupe" and args.undo:
            return _cmd_dedupe(args, None)
        create = args.command == "scan"
        if create:
            for root in args.roots:
                if not os.path.isdir(root):
                    raise ModelShelfError(f"not a directory: {root}")
        elif not os.path.exists(args.db):
            raise ModelShelfError(f"no catalogue at {args.db}; run scan first")
        catalogue = Catalogue(args.db)
        try:
            if args.command == "scan":
                return _cmd_scan(args, catalogue)
            if args.command == "dupes":
                return _cmd_dupes(catalogue)
            if args.command == "dedupe":
                return _cmd_dedupe(args, catalogue)
            if args.command == "tag":
                return _cmd_tag(args, catalogue)
            if args.command == "search":
                return _cmd_search(args, catalogue)
            if args.command == "export":
                return _cmd_export(args, catalogue)
            raise ModelShelfError(f"unknown command: {args.command}")
        finally:
            catalogue.close()
    except ModelShelfError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc.strerror or exc}", file=sys.stderr)
        return 1


def _cmd_scan(args: argparse.Namespace, catalogue: Catalogue) -> int:
    stats = scan(catalogue, list(args.roots))
    for warning in stats.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    write_stdout(stats.render(catalogue.path))
    return 0


def _cmd_dupes(catalogue: Catalogue) -> int:
    write_stdout(format_dupes(duplicate_groups(catalogue)))
    return 0


def _cmd_dedupe(args: argparse.Namespace, catalogue: Catalogue | None) -> int:
    if args.dry_run and args.apply:
        raise ModelShelfError("pass only one of --dry-run and --apply")
    if args.undo and args.link is not None:
        raise ModelShelfError("do not pass --link with --undo")
    if args.undo and args.undo_log:
        raise ModelShelfError("pass the undo log with --undo, not --undo-log")
    apply = bool(args.apply)
    if args.undo:
        result = undo(args.undo, apply=apply)
    else:
        if catalogue is None:
            raise ModelShelfError("internal error: dedupe was started without a catalogue")
        link = args.link or "hard"
        log_path = args.undo_log or default_undo_log(catalogue.path)
        result = dedupe(catalogue, link=link, apply=apply, undo_log=log_path)
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    write_stdout(result.render())
    return 1 if result.failures else 0


def _cmd_comfy(args: argparse.Namespace) -> int:
    sections = sections_from_roots(list(args.roots), args.name)
    text = render_extra_model_paths(sections)
    if args.output:
        write_text_file(args.output, text, force=bool(args.force))
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        write_stdout(text)
    return 0


def _cmd_tag(args: argparse.Namespace, catalogue: Catalogue) -> int:
    row = tag_model(
        catalogue,
        args.path,
        source=args.source,
        licence=args.licence,
        notes=args.notes,
        tags=list(args.tag),
        remove_tags=list(args.remove_tag),
    )
    write_stdout(format_record(row))
    return 0


def _cmd_search(args: argparse.Namespace, catalogue: Catalogue) -> int:
    rows = search_models(
        catalogue,
        name=args.name,
        model_type=args.model_type,
        tag=args.tag,
        licence=args.licence,
    )
    write_stdout(format_search(rows))
    return 0


def _cmd_export(args: argparse.Namespace, catalogue: Catalogue) -> int:
    if args.csv:
        kind = "csv"
    elif args.json:
        kind = "json"
    else:
        kind = "markdown"
    text = export_rows(catalogue.iter_models(), kind)
    if args.output:
        write_text_file(args.output, text, force=bool(args.force))
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        write_stdout(text)
    return 0


def _extract_db(argv: list[str]) -> tuple[str | None, list[str]]:
    """Pull --db out so it works before or after the subcommand."""
    db_value: str | None = None
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--":
            remaining.extend(argv[index:])
            break
        if item == "--db":
            if index + 1 >= len(argv):
                raise ModelShelfError("--db needs a path")
            db_value = argv[index + 1]
            index += 2
            continue
        if item.startswith("--db="):
            db_value = item.split("=", 1)[1]
            index += 1
            continue
        remaining.append(item)
        index += 1
    return db_value, remaining


def _resolve_db(flag: str | None) -> str:
    if flag:
        return flag
    return os.environ.get("MODEL_SHELF_DB", DEFAULT_DB)
