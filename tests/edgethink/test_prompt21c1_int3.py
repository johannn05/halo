"""CPU unit tests for Prompt #21C1 (Arm B-350 Marlin check & Native Humming dense INT3 packer)."""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import humming_int3_probe_21c1 as c1  # noqa: E402
from quantization.w3_representations import (  # noqa: E402
    dequantize_grid,
    snap_affine8,
    snap_signed8,
    snap_symmetric7,
)

pytestmark = pytest.mark.cpu


def _bit_by_bit_pack_3bit_ref(row_codes: list[int]) -> list[int]:
    """Independent bit-by-bit reference packer for 3-bit LSB-first contiguous bitstream into signed int32 words."""
    assert len(row_codes) % 32 == 0
    big_int = 0
    for idx, code in enumerate(row_codes):
        assert 0 <= code <= 7
        big_int |= code << (3 * idx)
    n_words = (len(row_codes) * 3) // 32
    words: list[int] = []
    for w in range(n_words):
        u32 = (big_int >> (32 * w)) & 0xFFFFFFFF
        words.append(u32 - (1 << 32) if u32 >= (1 << 31) else u32)
    return words


def test_log_facts_captures_humming_and_marlin_kernels():
    text = "\n".join(
        [
            "INFO Using MarlinLinearKernel for CompressedTensorsWNA16",
            "INFO Using HummingLinearKernel for CompressedTensorsWNA16",
            "INFO Model loading took 9.42 GiB memory and 38.1 seconds",
            "INFO Available KV cache memory: 67.80 GiB",
            "INFO GPU KV cache size: 1,265,432 tokens",
        ]
    )
    facts = c1.log_facts(text)
    assert facts["kernels_named"] == ["HummingLinearKernel", "MarlinLinearKernel"]
    assert facts["weights_gib"] == 9.42
    assert facts["kv_cache_gib"] == 67.80
    assert facts["kv_cache_tokens"] == 1265432


def test_select_pilot30_is_deterministic_stratified_and_preserves_order():
    reqs = [
        {"id": f"dev_math::m{i:03d}", "prompt": "p", "prompt_tokens": 50 + ((i * 37) % 300), "seed": 0, "max_tokens": 8192}
        for i in range(150)
    ] + [{"id": f"ifeval::f{i}", "prompt": "p", "prompt_tokens": 60, "seed": 0, "max_tokens": 8192} for i in range(10)]
    chosen1, meta1 = c1.select_pilot30_math_requests(reqs)
    chosen2, meta2 = c1.select_pilot30_math_requests(reqs)
    assert len(chosen1) == 30
    assert [r["id"] for r in chosen1] == [r["id"] for r in chosen2]
    assert meta1 == meta2
    assert all(r["id"].startswith("dev_math::") for r in chosen1)
    assert [s["picked"] for s in meta1["strata"]] == [10, 10, 10]
    idx_map = {r["id"]: idx for idx, r in enumerate(reqs)}
    indices = [idx_map[r["id"]] for r in chosen1]
    assert indices == sorted(indices)


def test_job1_and_job2_commands_enforce_caps_and_disjoint_prefixes():
    cmd1 = c1.job1_command(bucket="u/b", timeout="25m", submit=False)
    assert cmd1[cmd1.index("--name") + 1] == "edgethink-21c1-marlin-inspect"
    assert "deploy_21c1/_inputs/job1" in cmd1[-1]
    with pytest.raises(ValueError, match="exceeds Job 1 cap"):
        c1.job1_command(bucket="u/b", timeout="30m", submit=False)

    cmd2 = c1.job2_command(bucket="u/b", timeout="35m", submit=False)
    assert cmd2[cmd2.index("--name") + 1] == "edgethink-21c1-humming-int3"
    assert "deploy_21c1/_inputs/job2" in cmd2[-1]
    with pytest.raises(ValueError, match="exceeds Job 2 cap"):
        c1.job2_command(bucket="u/b", timeout="40m", submit=False)


def test_dense_int3_bitstream_word_boundary_straddling_and_bit_by_bit_reference():
    """Verify codes 10 and 21 straddling 32-bit word boundaries match independent bit-by-bit reference."""
    # Single-element isolated patterns for every index 0..31 (especially 10 and 21) and every code 1..7
    rows: list[list[int]] = []
    for pos in (0, 9, 10, 11, 20, 21, 22, 31):
        for val in (1, 2, 3, 4, 5, 6, 7):
            row = [0] * 32
            row[pos] = val
            rows.append(row)
    rows.append([0] * 32)
    rows.append([7] * 32)
    rows.append([i % 8 for i in range(32)])

    u3 = torch.tensor(rows, dtype=torch.uint8)
    packed = c1.pack_dense_int3(u3, packed_dim=1)
    assert packed.dtype == torch.int32
    assert packed.shape == (len(rows), 3)

    expected = torch.tensor([_bit_by_bit_pack_3bit_ref(r) for r in rows], dtype=torch.int32)
    assert torch.equal(packed, expected)

    # Check exact bit positions for code 10 (val=0b101 -> low 2 bits 0b01 at w0[31:30], high bit 0b1 at w1[0])
    r10 = torch.zeros((1, 32), dtype=torch.uint8)
    r10[0, 10] = 0b101
    p10 = c1.pack_dense_int3(r10, packed_dim=1)[0]
    assert (int(p10[0]) & 0xFFFFFFFF) == (0b01 << 30)
    assert (int(p10[1]) & 0xFFFFFFFF) == 0b1
    assert (int(p10[2]) & 0xFFFFFFFF) == 0

    # Check exact bit positions for code 21 (val=0b110 -> low 1 bit 0b0 at w1[31], high 2 bits 0b11 at w2[1:0];
    # val=0b011 -> low 1 bit 0b1 at w1[31] (sign bit of int32!), high 2 bits 0b01 at w2[1:0])
    r21 = torch.zeros((1, 32), dtype=torch.uint8)
    r21[0, 21] = 0b011
    p21 = c1.pack_dense_int3(r21, packed_dim=1)[0]
    assert int(p21[0]) == 0
    assert (int(p21[1]) & 0xFFFFFFFF) == (1 << 31)
    assert int(p21[1]) == -(1 << 31)  # signed int32 representation
    assert (int(p21[2]) & 0xFFFFFFFF) == 0b01

    assert torch.equal(c1.unpack_dense_int3(packed, packed_dim=1), u3)


def test_dense_int3_gemma4_exact_shapes_and_merged_column_fraction_math():
    """Verify exact Gemma 4 packed weight & ZP shapes and Fraction(32, 3) sharding for fused gate_up_proj / qkv_proj."""
    manifest = json.loads(c1.MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    quantized_shapes = sorted({tuple(m["weight_shape"]) for m in manifest if m["quantized"]})
    assert len(quantized_shapes) > 0
    pack_factor = Fraction(32, 3)

    for out_f, in_f in quantized_shapes:
        assert out_f % 32 == 0 and in_f % 32 == 0
        # vLLM CompressedTensorsWNA16 packed dimensions
        w_packed_cols = math.ceil(in_f * 3 / 32)
        assert w_packed_cols == (in_f * 3) // 32
        assert Fraction(in_f) / pack_factor == w_packed_cols
        zp_packed_rows = math.ceil(out_f * 3 / 32)
        assert zp_packed_rows == (out_f * 3) // 32
        assert Fraction(out_f) / pack_factor == zp_packed_rows

    # Spot-check exact Gemma 4 MLP dimensions required by spec: in=2560 -> 240, in=10240 -> 960
    torch.manual_seed(7)
    w_gate = torch.randint(0, 8, (64, 2560), dtype=torch.uint8)
    assert c1.pack_dense_int3(w_gate, packed_dim=1).shape == (64, 240)
    w_down = torch.randint(0, 8, (64, 10240), dtype=torch.uint8)
    assert c1.pack_dense_int3(w_down, packed_dim=1).shape == (64, 960)

    # Zero-point packing along dim=0 (output_dim) for fused gate_up_proj (shard 0 & shard 1)
    zp_gate = torch.randint(0, 8, (10240, 80), dtype=torch.uint8)
    zp_up = torch.randint(0, 8, (10240, 80), dtype=torch.uint8)
    p_gate = c1.pack_dense_int3(zp_gate, packed_dim=0)
    p_up = c1.pack_dense_int3(zp_up, packed_dim=0)
    assert p_gate.shape == (960, 80)
    assert p_up.shape == (960, 80)
    # Concatenating packed shards along packed_dim=0 matches packing concatenated ZP directly
    p_cat = torch.cat([p_gate, p_up], dim=0)
    p_full = c1.pack_dense_int3(torch.cat([zp_gate, zp_up], dim=0), packed_dim=0)
    assert torch.equal(p_cat, p_full)
    assert torch.equal(c1.unpack_dense_int3(p_cat, packed_dim=0), torch.cat([zp_gate, zp_up], dim=0))


@pytest.mark.parametrize("group_size", [32, 64])
def test_dense_int3_roundtrip_and_dequant_parity_sym7_signed8_affine8(group_size: int):
    """Verify exact byte-for-byte dequant parity vs quantization.w3_representations.dequantize_grid for g=32, 64."""
    torch.manual_seed(42 + group_size)
    w = (torch.randn(64, 256, dtype=torch.bfloat16) * 0.25).contiguous()

    # 1) Conventional symmetric 7-level {-3..3} (offset-binary {1..7})
    s7 = snap_symmetric7(w, group_size)
    u7 = c1.encode_signed_int3(s7.codes)
    assert int(u7.min()) >= 1 and int(u7.max()) <= 7
    p7 = c1.pack_dense_int3(u7, packed_dim=1)
    exact7, has_zp7, diff7 = c1._verify_dense_int3_dequant(p7, s7.scales, s7.snapped_weight, group_size=group_size)
    assert exact7 and not has_zp7 and diff7 == 0.0
    assert torch.equal(c1.decode_signed_int3(c1.unpack_dense_int3(p7, packed_dim=1)), s7.codes)

    # 2) Signed 8-level {-4..3} (offset-binary {0..7}, zero-point-free 3.500 bpw)
    s8 = snap_signed8(w, group_size)
    u8 = c1.encode_signed_int3(s8.codes)
    assert int(u8.min()) == 0 and int(u8.max()) == 7  # uses full 8-level codebook including -4 -> 0
    p8 = c1.pack_dense_int3(u8, packed_dim=1)
    exact8, has_zp8, diff8 = c1._verify_dense_int3_dequant(p8, s8.scales, s8.snapped_weight, group_size=group_size)
    assert exact8 and not has_zp8 and diff8 == 0.0
    assert torch.equal(c1.decode_signed_int3(c1.unpack_dense_int3(p8, packed_dim=1)), s8.codes)

    # 3) Asymmetric 8-level {0..7} + 3-bit ZP {0..7} packed along dim=0 (3.59375 bpw)
    af = snap_affine8(w, group_size, zero_point="int3")
    assert af.offsets is not None
    p_af = c1.pack_dense_int3(af.codes.to(torch.uint8), packed_dim=1)
    zp_af = c1.pack_dense_int3(af.offsets.to(torch.uint8), packed_dim=0)
    assert zp_af.shape == ((w.shape[0] * 3) // 32, w.shape[1] // group_size)
    exact_af, has_zp_af, diff_af = c1._verify_dense_int3_dequant(
        p_af, af.scales, af.snapped_weight, group_size=group_size, zero_point_packed=zp_af
    )
    assert exact_af and has_zp_af and diff_af == 0.0
    ref_deq = dequantize_grid(
        c1.unpack_dense_int3(p_af, packed_dim=1).to(torch.int8),
        af.scales,
        c1.unpack_dense_int3(zp_af, packed_dim=0).to(torch.int8),
        "int3",
        group_size,
    )
    assert torch.equal(ref_deq.view(torch.uint16), af.snapped_weight.view(torch.uint16))


def test_encode_signed_int3_rejects_out_of_range():
    with pytest.raises(ValueError, match="signed int3 codes"):
        c1.encode_signed_int3(torch.tensor([[-5, 0]], dtype=torch.int8))
    with pytest.raises(ValueError, match="signed int3 codes"):
        c1.encode_signed_int3(torch.tensor([[0, 4]], dtype=torch.int8))
    with pytest.raises(ValueError, match="divisible by 32"):
        c1.pack_dense_int3(torch.zeros((4, 30), dtype=torch.uint8), packed_dim=1)
