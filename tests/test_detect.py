"""Type detection reads a safetensors header and does not load weights."""

from __future__ import annotations

import builtins
import struct

from model_shelf.detect import (
    CHECKPOINT,
    LORA,
    MAX_SAFETENSORS_HEADER_BYTES,
    TEXT_ENCODER,
    UNKNOWN,
    UPSCALER,
    VAE,
    classify_header,
    detect_type,
)

from conftest import safetensors_bytes


def test_classify_lora_keys():
    header = {
        "lora_unet_down_blocks_0.lora_down.weight": {},
        "lora_unet_down_blocks_0.lora_up.weight": {},
    }
    assert classify_header(header) == LORA


def test_classify_lora_metadata_beats_diffusion_keys():
    header = {
        "__metadata__": {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"},
        "model.diffusion_model.weight": {},
    }
    assert classify_header(header) == LORA


def test_classify_lora_from_network_metadata():
    header = {
        "__metadata__": {"ss_network_dim": "8", "ss_network_module": "networks.lora"},
        "layer.weight": {},
    }
    assert classify_header(header) == LORA


def test_classify_vae_and_not_a_partial_encoder():
    assert classify_header(
        {
            "encoder.conv_in.weight": {},
            "decoder.conv_out.weight": {},
            "quant_conv.weight": {},
            "post_quant_conv.weight": {},
        }
    ) == VAE
    assert classify_header({"encoder.conv_in.weight": {}}) == UNKNOWN


def test_full_checkpoint_is_not_a_vae_or_text_encoder():
    header = {
        "model.diffusion_model.input_blocks.0.0.weight": {},
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": {},
        "first_stage_model.encoder.conv_in.weight": {},
        "first_stage_model.decoder.conv_out.weight": {},
        "first_stage_model.quant_conv.weight": {},
    }
    assert classify_header(header) == CHECKPOINT


def test_classify_text_encoder_clip_and_t5():
    assert classify_header(
        {
            "text_model.embeddings.token_embedding.weight": {},
            "text_model.encoder.layers.0.mlp.fc1.weight": {},
        }
    ) == TEXT_ENCODER
    assert classify_header(
        {
            "shared.weight": {},
            "encoder.block.0.layer.0.SelfAttention.q.weight": {},
        }
    ) == TEXT_ENCODER


def test_architecture_clip_is_text_encoder_and_eclipse_is_not():
    assert classify_header(
        {"__metadata__": {"modelspec.architecture": "clip-l"}, "x.weight": {}}
    ) == TEXT_ENCODER
    assert classify_header(
        {"__metadata__": {"modelspec.architecture": "eclipse"}, "x.weight": {}}
    ) == UNKNOWN


def test_classify_upscaler():
    assert classify_header(
        {
            "conv_first.weight": {},
            "body.0.rdb1.conv1.weight": {},
            "conv_body.weight": {},
        }
    ) == UPSCALER


def test_classify_diffusion_only_and_unknown():
    assert classify_header({"diffusion_model.input_blocks.0.0.weight": {}}) == CHECKPOINT
    assert classify_header({"double_blocks.0.img_attn.qkv.weight": {}}) == CHECKPOINT
    assert classify_header({"some.custom.weight": {}}) == UNKNOWN
    assert classify_header([]) == UNKNOWN


def test_detect_file_without_loading_weight_bytes(tmp_path):
    path = tmp_path / "vae.safetensors"
    path.write_bytes(
        safetensors_bytes(
            ["encoder.conv_in.weight", "decoder.conv_out.weight", "quant_conv.weight"],
            include_weights=False,
        )
    )
    assert detect_type(str(path)) == VAE
    assert path.stat().st_size < 500


def test_other_extensions_are_unknown(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(
        safetensors_bytes(["text_model.embeddings.token_embedding.weight"])
    )
    assert detect_type(str(path)) == UNKNOWN


def test_truncated_and_non_object_headers_are_unknown(tmp_path):
    truncated = tmp_path / "short.safetensors"
    truncated.write_bytes(struct.pack("<Q", 100) + b"{}")
    assert detect_type(str(truncated)) == UNKNOWN

    not_object = tmp_path / "list.safetensors"
    blob = b"[]"
    not_object.write_bytes(struct.pack("<Q", len(blob)) + blob)
    assert detect_type(str(not_object)) == UNKNOWN

    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(struct.pack("<Q", 2) + b"{{")
    assert detect_type(str(broken)) == UNKNOWN


def test_huge_header_length_is_rejected_without_a_huge_read(tmp_path, monkeypatch):
    path = tmp_path / "big.safetensors"
    path.write_bytes(struct.pack("<Q", 2**62) + b"abcdefghij")
    real_open = builtins.open
    reads: list[int] = []

    class Guard:
        def __init__(self, handle):
            self.handle = handle

        def read(self, size=-1):
            reads.append(size)
            if size is None or size < 0 or size > MAX_SAFETENSORS_HEADER_BYTES:
                raise AssertionError(f"header read asked for {size} bytes")
            return self.handle.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.handle.close()
            return False

    def guarded(file, mode="r", *args, **kwargs):
        if str(file).endswith("big.safetensors") and "b" in mode:
            return Guard(real_open(file, "rb"))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    assert detect_type(str(path)) == UNKNOWN
    assert reads == [8]
    assert sum(size for size in reads if size > 0) <= 8
