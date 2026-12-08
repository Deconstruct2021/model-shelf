# model-shelf

model-shelf is a local catalogue for people who keep large AI model folders
for more than one program: ComfyUI, another local UI, or a Hugging Face cache.

It indexes files you already have. It does not download models, it does not
load weights, and it does not open pickle files. It does not use the network.

Python 3.10 or newer. The runtime dependencies are the standard library only
(including `sqlite3`).

## Install

```bash
pip install .
```

From a checkout, with tests:

```bash
pip install -e ".[dev]"
pytest
```

After installation the command is `model-shelf`. `python -m model_shelf` works
from a checkout or an install.

The catalogue is a SQLite file. The default path is `model-shelf.db` in the
current directory. Pass `--db PATH` before or after the subcommand, or set
`MODEL_SHELF_DB`. Delete that file if you want to start over. Tags live only
in that file.

Run one command at a time against a given database.

## scan

```bash
model-shelf scan ./models ./cache
```

Indexes these names: `.safetensors`, `.ckpt`, `.pt`, `.pt2`, `.pth`, `.bin`,
`.gguf`, `.onnx`, `.onnx_data`, `.onnx.data`, and `.sft`.

`.pkl` and `.pickle` are skipped on purpose. `.pt`, `.pth`, `.ckpt`, and
`.bin` are often pickle containers. model-shelf hashes them as raw bytes and
never unpickles them. Pass model directories, not a whole disk: `.bin` is a
broad extension.

For each file the catalogue stores the path, size, modification time, and a
SHA-256 read in chunks. A later scan reuses that hash when the size and
modification time are unchanged, so a rescan of a large folder is fast. If a
program rewrites the bytes but leaves the size and modification time the same,
the stored hash stays stale until one of those changes. That is the tradeoff.

Safetensors files are typed from the header JSON only. The type is one of
`checkpoint`, `lora`, `vae`, `text_encoder`, `upscaler`, or `unknown`. A
diffusion model (including a file that is only a diffusion network) is labelled
`checkpoint`. The guess is based on key names and `modelspec` / kohya metadata.
It can be wrong, and then the type is `unknown`. Headers larger than 64 MiB
are not parsed. The weight bytes after the header are not read for typing.
Other extensions are stored as `unknown`.

Broken symlinks are skipped. Directory symlinks are not followed.

## dupes

```bash
model-shelf dupes
```

Groups catalogue paths that share a hash and prints how many bytes a second
copy is using. Two names that are already one hard link are not counted as
reclaimable space. A symlink is not counted as a full copy.

## dedupe

```bash
model-shelf dedupe
model-shelf dedupe --link hard --apply
model-shelf dedupe --link sym --apply
model-shelf dedupe --undo model-shelf-undo.jsonl --apply
```

The default is a dry run, including when you pass `--dry-run`. No file is
changed unless you pass `--apply`. `--link` is `hard` (the default) or `sym`.

A dry run does not re-read file contents. `--apply` hashes the keeper and the
extra copy again immediately before it changes anything. If either hash does
not match the catalogue, that file is left untouched.

Hard links only work on the same volume. model-shelf does not move bytes
between volumes. On each volume it keeps one regular file (the first path in
sorted order whose hash still matches) and can link the other regular files
on that volume to it. A file that is the only copy on its volume is left in
place.

The replacement is a new link under a temporary name. That link is hashed.
Only then is it renamed over the extra path. The keeper is not deleted. The
last remaining copy of the bytes is not removed. If anything fails, the
original extra file is kept.

Each successful replacement is appended to an undo log. The default log sits
next to the database (`model-shelf-undo.jsonl` for `model-shelf.db`). Pass
`--undo-log PATH` to put it somewhere else. Undo is also a dry run unless you
pass `--apply`. Undo copies the bytes out to a new independent file when the
hash still matches the log. It does not delete the keeper. If the bytes have
changed, undo leaves the path alone.

A leftover file named `.model-shelf-*.tmp` can appear if the process is killed
after creating the temporary link and before the rename. If no model-shelf
process is running, that temporary name is an extra link to the keeper, or an
incomplete copy. Deleting the temporary name does not remove the keeper.

### Risks of linking

A hard link is a second name for the same file. There is one copy of the bytes.

- Deleting one name does not delete the bytes while another name remains.
  Deleting the last name deletes the data.
- Writing to either name, or saving over it from a program that edits the file
  in place, changes the file for every name. An editor that writes a new file
  and renames it over one path breaks the link for that path only, and the
  disk use comes back.
- Backup, sync, and copy tools sometimes expand hard links into full copies,
  or follow them in ways you did not expect.
- model-shelf will not turn the last copy into a link to a missing file. It
  can still surprise you if you later delete every name except one and then
  delete that one.
- This is not a backup. The undo log is not a backup. Keep your own copies of
  anything you cannot download again.

A symlink is a path that points at another path. It can cross volumes. It
does not keep the target alive. If the target is moved or removed, the link
dangles and programs fail when they open it.

On Windows, creating a symlink usually requires Administrator rights or
Developer Mode (Windows Settings, For developers, Developer Mode). Hard links
do not need that privilege when both files are on the same volume. Prefer
`--link hard` on Windows.

Do not point dedupe at a directory you have not scanned, and read the dry-run
output before you pass `--apply`.

## comfy-paths

```bash
model-shelf comfy-paths ./models
model-shelf comfy-paths ./models --name shared --output extra_model_paths.yaml
```

Writes a ComfyUI `extra_model_paths.yaml` section for each root. Immediate
folder names, and names a few levels down, are matched to ComfyUI category
keys (`checkpoints`, `loras`, `vae`, and the other keys ComfyUI reads). A
folder inside an already matched category is not mapped again. Folders that
do not match are listed in a comment. A Hugging Face cache uses snapshot
folder names, not these category names, so this command will not invent a
ComfyUI mapping for that cache.

The YAML is printed, or written to `--output`. An existing file is left alone
unless you pass `--force`. The command will not write through a symlink.
Review the file before you give it to ComfyUI, and restart ComfyUI after you
change it. This command does not edit a ComfyUI install and does not move
models. It does not use the catalogue.

## tag

```bash
model-shelf tag ./models/checkpoints/example.safetensors \
  --source https://example.com/models/example \
  --licence "example-licence" \
  --notes "base model" \
  --tag example
```

Attaches a source URL, a licence note, notes, and tags to a path that is
already in the catalogue. The URL is stored as text. It is not fetched.
`--remove-tag` removes one tag. Tags are a single token: no spaces, commas,
or semicolons.

The licence field is a note you type. model-shelf does not decide whether a
licence allows you to use a file.

## search

```bash
model-shelf search --name example --type lora --tag example --licence example
```

Filters are combined. `--name` matches the file name (or the full path if the
query contains a slash), case-insensitively, as a substring. `--type` is
`checkpoint`, `lora`, `vae`, `text_encoder`, `upscaler`, or `unknown`.
`--tag` is an exact tag. `--licence` is a substring. With no filters, every
row is printed.

## export

```bash
model-shelf export --json
model-shelf export --csv --output catalogue.csv
model-shelf export --markdown --output catalogue.md
```

Writes the catalogue. An existing output file is left alone unless you pass
`--force`. Files are UTF-8 with newline characters, including on Windows.
CSV puts tags in one column separated by semicolons. JSON uses a list.

## What this does not do

- No accounts, no telemetry, and no network calls.
- No downloading, conversion, or loading of weights.
- No reading of pickle, and no execution of anything found in a file.
- No check that a file is safe to load. See the related tools below.

## Related tools

These are separate projects:

- [model-airlock](https://github.com/Deconstruct2021/model-airlock) is an
  offline scanner for downloaded models, Hugging Face snapshots, and ComfyUI
  custom nodes. It flags risky pickle files, `trust_remote_code`, network
  calls, and install scripts before you load anything.
- [hf-verify](https://github.com/Deconstruct2021/hf-verify) checks that
  downloaded Hugging Face files are complete and match the Hub sha256 and
  size. It can do that offline against a saved manifest.

model-shelf only indexes and links local files. It does not do those checks.

## Licence

MIT. Copyright (c) 2026 Deconstruct.
