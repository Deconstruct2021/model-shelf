# Contributing

Thanks for helping with model-shelf.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the virtual environment (`.venv/bin/activate`, or
`.venv\Scripts\activate` on Windows), then install the tool and the test
runner:

```bash
pip install -e ".[dev]"
pytest
```

## What to keep true

The installed program uses the Python standard library only. Do not add a
runtime dependency. `pytest` belongs in the `dev` extra.

Do not add network calls. The commands read and write local files only.
A source URL stored with `tag` is text. Do not fetch it.

Do not unpickle files and do not load tensor weights. Hash unknown formats
as bytes. Safetensors typing reads the header only.

Tests should use temporary directories and small synthetic files. Do not
commit real model weights.

Link tests must skip, and the skip reason must say why, when the operating
system or filesystem cannot create that kind of link.

## Checks

GitHub Actions runs `pytest` on Ubuntu, Windows, and macOS, on Python 3.10
and 3.12. Run the same `pytest` command locally before you open a pull request.

## Privacy

This is a community tool. Do not put personal information in code, docs,
tests, fixtures, commit messages, or pull requests. That includes machine
names, private paths, email addresses, and usernames. Use generic names
such as `example`.

## Licence

Contributions are under the MIT licence, Copyright (c) 2026 Deconstruct.
The licence text is in `LICENSE`.
