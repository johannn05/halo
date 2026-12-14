"""Defensive hardening of the W3 STE quantizer for use inside Halo.

Two behaviours mirror ``halo/kernels/lowp/linear.py``:

* a ``DTensor`` weight is quantized shard-locally and re-wrapped
  (``linear.py:18-24``);
* a target module with an instance-level ``forward`` is refused before
  anything is replaced (``linear.py:48-55``).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import quantization.ste as ste
from quantization import STEQuantizedLinear, snap_weight, ste_quantize, wrap_decoder_linears

GROUP = 128


class _FakeDTensor:
    """Duck-typed stand-in exposing the four members the quantizer uses."""

    def __init__(self, local, device_mesh="mesh", placements=("Shard(0)",)):
        self._local = local
        self.device_mesh = device_mesh
        self.placements = placements
        self.rewrapped_without_check = None

    def to_local(self):
        return self._local

    @classmethod
    def from_local(cls, local, device_mesh, placements, run_check=True):
        out = cls(local, device_mesh, placements)
        out.rewrapped_without_check = run_check is False
        return out


def test_dtensor_like_weight_is_quantized_shard_locally(monkeypatch):
    monkeypatch.setattr(ste, "DTensor", _FakeDTensor)
    torch.manual_seed(0)
    local = torch.randn(6, 2 * GROUP, dtype=torch.bfloat16, requires_grad=True)
    wrapped = _FakeDTensor(local, device_mesh="mesh-A", placements=("Shard(0)",))

    quantized = ste_quantize(wrapped)
    assert isinstance(quantized, _FakeDTensor)
    assert (quantized.device_mesh, quantized.placements) == ("mesh-A", ("Shard(0)",))
    assert quantized.rewrapped_without_check
    assert torch.equal(quantized.to_local(), ste_quantize(local))

    # The identity STE still reaches the shard.
    upstream = torch.randn(6, 2 * GROUP)
    (quantized.to_local().float() * upstream).sum().backward()
    assert torch.equal(local.grad.float(), upstream.to(torch.bfloat16).float())

    snapped = snap_weight(wrapped)
    plain = snap_weight(local)
    for name in ("codes", "scales", "snapped_weight"):
        got = getattr(snapped, name)
        assert isinstance(got, _FakeDTensor) and got.device_mesh == "mesh-A"
        assert torch.equal(got.to_local(), getattr(plain, name))
    assert (snapped.bits, snapped.group_size) == (plain.bits, plain.group_size)

    # A shard that splits a group is refused by the ordinary shape check.
    with pytest.raises(AssertionError, match="not divisible"):
        ste_quantize(_FakeDTensor(torch.randn(2, GROUP + 64, dtype=torch.bfloat16)))


def test_plain_tensors_take_the_unchanged_path(monkeypatch):
    """With the DTensor branch present, plain tensors produce exactly what the autograd function does."""
    torch.manual_seed(1)
    weight = torch.randn(4, GROUP, dtype=torch.bfloat16)
    direct = ste.GroupSymmetricQuantizeSTE.apply(weight, 3, GROUP, ste.SCALE_CLAMP_MIN)
    assert torch.equal(ste_quantize(weight), direct)
    monkeypatch.setattr(ste, "DTensor", None)  # a torch build without DTensor
    assert torch.equal(ste_quantize(weight), direct)
    assert torch.equal(snap_weight(weight).snapped_weight, direct)


@pytest.mark.filterwarnings("ignore:DTensor random operators")
def test_real_dtensor_master_weight_forward_backward_and_snap(single_rank_mesh):
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    torch.manual_seed(2)
    full = torch.randn(8, 2 * GROUP, dtype=torch.bfloat16)
    layer = STEQuantizedLinear(nn.Parameter(distribute_tensor(full.clone(), single_rank_mesh, [Shard(0)])))
    assert isinstance(layer.weight, DTensor)

    quantized = layer.quantized_weight()
    assert isinstance(quantized, DTensor)
    assert quantized.placements == layer.weight.placements
    assert torch.equal(quantized.to_local(), ste_quantize(full))

    # Identity STE: the master gradient equals the gradient with respect to the quantized weight.
    # The linear itself runs on the local shard: FSDP2 hands forward() plain tensors, and DTensor
    # matmul dispatch on a one-rank CPU mesh is torch's business, not the quantizer's.
    x_full = torch.randn(3, 2 * GROUP, dtype=torch.bfloat16)
    reference = ste_quantize(full).detach().requires_grad_(True)
    nn.functional.linear(x_full, reference).float().sum().backward()
    nn.functional.linear(x_full, quantized.to_local()).float().sum().backward()
    assert torch.equal(layer.weight.grad.to_local(), reference.grad)

    snapped = layer.snap_to_grid()
    plain = snap_weight(full)
    assert isinstance(snapped.snapped_weight, DTensor)
    assert torch.equal(snapped.codes.full_tensor(), plain.codes)
    assert torch.equal(snapped.scales.full_tensor(), plain.scales)
    assert torch.equal(snapped.snapped_weight.full_tensor(), plain.snapped_weight)


class _Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)


class _Tiny(nn.Module):
    def __init__(self, width=GROUP):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([_Attention(width)])


def test_wrap_rejects_instance_level_forward_and_leaves_model_untouched():
    model = _Tiny()
    target = model.language_model.layers[0].q_proj
    original_forward = target.forward

    def hooked_forward(x):  # what accelerate's add_hook_to_module installs
        return original_forward(x)

    target.forward = hooked_forward
    before = {name: type(module) for name, module in model.named_modules()}
    flags = {name: param.requires_grad for name, param in model.named_parameters()}

    with pytest.raises(TypeError, match="instance-level forward") as raised:
        wrap_decoder_linears(model, allowed_target_prefixes=("language_model",))
    assert "language_model.layers.0.q_proj" in str(raised.value)
    assert "hooked_forward" in str(raised.value)
    assert "language_model.layers.0.o_proj" not in str(raised.value)

    # Nothing was replaced or frozen, including the clean sibling target.
    assert {name: type(module) for name, module in model.named_modules()} == before
    assert {name: param.requires_grad for name, param in model.named_parameters()} == flags

    # Once the wrapper is removed the same model wraps.
    del target.forward
    manifest = wrap_decoder_linears(model, allowed_target_prefixes=("language_model",))
    assert manifest["wrap"]["num_wrapped_modules"] == 2
    assert isinstance(model.language_model.layers[0].q_proj, STEQuantizedLinear)
