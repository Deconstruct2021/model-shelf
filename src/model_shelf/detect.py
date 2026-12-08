"""Guess a model type from a safetensors header.

The safetensors header is a small JSON object. This module reads that object
and nothing else: it does not load weight bytes and it does not unpickle.
Other formats are reported as unknown.
"""

from __future__ import annotations

import json
import re
import struct

# Real headers are far smaller than this. A length above the cap is rejected
# before the body is read, so a hostile length prefix cannot force a huge read.
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024

CHECKPOINT = "checkpoint"
LORA = "lora"
VAE = "vae"
TEXT_ENCODER = "text_encoder"
UPSCALER = "upscaler"
UNKNOWN = "unknown"

MODEL_TYPES = (CHECKPOINT, LORA, VAE, TEXT_ENCODER, UPSCALER, UNKNOWN)

_TYPE_ALIASES = {
    "checkpoint": CHECKPOINT,
    "checkpoints": CHECKPOINT,
    "lora": LORA,
    "lycoris": LORA,
    "vae": VAE,
    "text_encoder": TEXT_ENCODER,
    "text-encoder": TEXT_ENCODER,
    "text encoder": TEXT_ENCODER,
    "textencoder": TEXT_ENCODER,
    "clip": TEXT_ENCODER,
    "upscaler": UPSCALER,
    "upscale": UPSCALER,
    "upscale_models": UPSCALER,
    "unknown": UNKNOWN,
}


def canonical_type(name: str) -> str | None:
    """Return the stored type token for a user-typed name, or None."""
    return _TYPE_ALIASES.get(name.strip().casefold())


def detect_type(path: str) -> str:
    """Return a type token for a file. Non-safetensors files are unknown."""
    if not path.lower().endswith(".safetensors"):
        return UNKNOWN
    try:
        header = read_safetensors_header(path)
    except OSError:
        raise
    except Exception:
        return UNKNOWN
    if header is None:
        return UNKNOWN
    try:
        return classify_header(header)
    except Exception:
        return UNKNOWN


def read_safetensors_header(path: str) -> dict | None:
    """Read only the safetensors JSON header.

    Returns None when the file is not a header we can parse. The weight
    region after the header is never read.
    """
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            return None
        (length,) = struct.unpack("<Q", prefix)
        if length <= 1 or length > MAX_SAFETENSORS_HEADER_BYTES:
            return None
        blob = handle.read(length)
        if len(blob) != length:
            return None
    try:
        header = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(header, dict):
        return None
    return header


def classify_header(header: dict) -> str:
    """Classify a parsed safetensors header. Does not touch the filesystem."""
    if not isinstance(header, dict):
        return UNKNOWN
    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        meta = {}
    keys = [key for key in header if isinstance(key, str) and key != "__metadata__"]
    arch = meta.get("modelspec.architecture", "")
    if not isinstance(arch, str):
        arch = ""
    if _is_lora(keys, meta, arch):
        return LORA
    if _is_vae(keys, arch):
        return VAE
    if _is_text_encoder(keys, arch):
        return TEXT_ENCODER
    if _is_upscaler(keys, arch):
        return UPSCALER
    if _is_checkpoint(keys, arch):
        return CHECKPOINT
    return UNKNOWN


def _tokens(value: str) -> set[str]:
    return {part for part in re.split(r"[^a-z0-9]+", value.lower()) if part}


def _has_token(value: str, token: str) -> bool:
    return token in _tokens(value)


def _has_phrase(value: str, phrase: str) -> bool:
    return phrase in value.lower()


def _is_lora(keys: list[str], meta: dict, arch: str) -> bool:
    if any(name in meta for name in ("ss_network_module", "ss_network_dim", "ss_network_args")):
        return True
    if _has_token(arch, "lora") or _has_token(arch, "lycoris") or _has_token(arch, "locon"):
        return True
    for key in keys:
        lowered = key.lower()
        if "lora" in _tokens(lowered):
            return True
        if any(marker in lowered for marker in ("lora_down", "lora_up", "lora_a", "lora_b")):
            return True
    return False


def _is_vae(keys: list[str], arch: str) -> bool:
    if _has_token(arch, "lora"):
        return False
    lowered = [key.lower() for key in keys]
    # A full checkpoint often embeds a VAE under first_stage_model.
    if any("diffusion_model" in key or "cond_stage_model" in key for key in lowered):
        return False
    if _has_token(arch, "vae"):
        return True
    has_encoder = any(
        key.startswith("encoder.") or ".encoder." in key for key in lowered
    )
    has_decoder = any(
        key.startswith("decoder.") or ".decoder." in key for key in lowered
    )
    has_quant = any("quant_conv" in key for key in lowered)
    return has_encoder and has_decoder and has_quant


def _is_text_encoder(keys: list[str], arch: str) -> bool:
    lowered = [key.lower() for key in keys]
    if any("diffusion_model" in key for key in lowered):
        return False
    if not _has_token(arch, "lora") and (
        _has_phrase(arch, "text_encoder")
        or _has_phrase(arch, "text-encoder")
        or _has_token(arch, "clip")
        or _has_token(arch, "t5")
        or _has_token(arch, "umt5")
    ):
        return True
    if any(key.startswith("text_model.") or ".text_model." in key for key in lowered):
        return True
    has_shared = any(key == "shared.weight" or key.endswith(".shared.weight") for key in lowered)
    has_block = any("encoder.block." in key for key in lowered)
    return has_shared and has_block


def _is_upscaler(keys: list[str], arch: str) -> bool:
    if (
        _has_phrase(arch, "esrgan")
        or _has_phrase(arch, "swinir")
        or _has_token(arch, "upscaler")
        or _has_token(arch, "upscale")
    ):
        return True
    lowered = [key.lower() for key in keys]
    has_conv_first = any(
        key.startswith("conv_first.") or ".conv_first." in key for key in lowered
    )
    has_body = any(
        key.startswith("body.") or key.startswith("conv_body.") or "rrdb" in key or ".rdb" in key
        for key in lowered
    )
    if has_conv_first and has_body:
        return True
    return any("rrdb" in key or ".rdb" in key for key in lowered)


def _is_checkpoint(keys: list[str], arch: str) -> bool:
    lowered = [key.lower() for key in keys]
    if any("diffusion_model" in key for key in lowered):
        return True
    if any(key.startswith("unet.") or ".unet." in key for key in lowered):
        return True
    if any(key.startswith("double_blocks.") or key.startswith("single_blocks.") for key in lowered):
        return True
    if any("cond_stage_model" in key for key in lowered) and any(
        "first_stage_model" in key for key in lowered
    ):
        return True
    if _has_token(arch, "lora") or _has_token(arch, "vae"):
        return False
    return (
        _has_phrase(arch, "stable-diffusion")
        or _has_phrase(arch, "stable_diffusion")
        or _has_token(arch, "sdxl")
        or _has_token(arch, "flux")
        or _has_token(arch, "sd3")
        or _has_phrase(arch, "checkpoint")
    )
