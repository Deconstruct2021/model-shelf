"""Errors a person can fix by changing the command or the files."""


class ModelShelfError(Exception):
    """Expected failure. The CLI prints the message and exits with status 1."""
