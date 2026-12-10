"""Wrap the text-decoder linear projections of a model with fake quantization.

Implements the wrapping step of ``docs/preregistration.md`` section 2: the
module manifest is generated from the live model first, and only if it is
free of violations are the target ``nn.Linear`` layers replaced by
:class:`~quantization.ste.STEQuantizedLinear`. Everything else is frozen.

Nothing here reads weight values, so the function also runs on a model built
on the ``meta`` device. That allows the manifest and the wrapping plan for
the full-size model to be checked on a machine without the weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

from torch import nn

from quantization.ste import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    STEQuantizedLinear,
    build_module_manifest,
    quantization_levels,
    write_module_manifest,
)


def wrap_decoder_linears(
    model: nn.Module,
    *,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    allowed_target_prefixes: Optional[Sequence[str]] = None,
    freeze_non_targets: bool = True,
    manifest_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Replace every quantization target in ``model`` with an STE-quantized linear.

    The manifest from :func:`~quantization.ste.build_module_manifest` decides
    what is wrapped. If it lists any violation (a fused projection, a target
    whose ``in_features`` is not divisible by ``group_size``, or a target that
    shares storage with another parameter) a ``ValueError`` naming all of
    them is raised and the model is left untouched. A model with no target at
    all is also refused.

    A target that carries an instance-level ``forward`` attribute is refused
    with a ``TypeError`` before anything is replaced. Such an attribute (set by
    ``accelerate`` dispatch hooks or by transformers' tensor-parallel
    transforms) shadows the class ``forward``; replacing the module would drop
    the wrapper silently, and keeping it would leave the captured
    ``nn.Linear.forward`` computing on unquantized weights. Halo's
    ``LowPrecisionLinear.convert_`` refuses the same case.

    Each wrapped layer adopts the original ``weight`` and ``bias`` parameters,
    so the master shadow weights start from the original values and no copy
    is made. With ``freeze_non_targets`` every parameter is frozen except the
    master weights of the wrapped layers; biases of wrapped layers stay
    frozen, as they are not quantized.

    ``allowed_target_prefixes`` restricts targets to module paths under the
    given prefixes, in addition to the frozen-component blocklist. The
    manifest is written to ``manifest_path`` when one is given, and returned
    with a ``wrap`` entry recording what was done.
    """
    quantization_levels(bits)
    manifest = build_module_manifest(
        model, group_size=group_size, allowed_target_prefixes=allowed_target_prefixes
    )
    violations = manifest["summary"]["violations"]
    if violations:
        raise ValueError(
            f"module manifest has {len(violations)} violation(s); nothing was wrapped:\n  "
            + "\n  ".join(violations)
        )
    targets = [entry["path"] for entry in manifest["modules"] if entry["quantized"]]
    if not targets:
        raise ValueError("module manifest lists no quantization target; nothing was wrapped")

    resolved = []
    shadowed: list[str] = []
    for path in targets:
        parent_path, _, leaf = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        linear = getattr(parent, leaf)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{path}: expected nn.Linear, found {type(linear).__name__}")
        instance_forward = vars(linear).get("forward")
        if instance_forward is not None:
            shadowed.append(f"{path} ({getattr(instance_forward, '__qualname__', instance_forward)!r})")
        resolved.append((parent, leaf, linear))
    if shadowed:
        raise TypeError(
            f"{len(shadowed)} quantization target(s) carry an instance-level forward that shadows the class "
            "forward; nothing was wrapped. Remove the wrapper (for example accelerate's remove_hook_from_module, "
            "or load without device_map), wrap, then re-install it around the wrapped module:\n  "
            + "\n  ".join(shadowed)
        )

    wrapped = []
    for parent, leaf, linear in resolved:
        layer = STEQuantizedLinear.from_linear(linear, bits=bits, group_size=group_size)
        setattr(parent, leaf, layer)
        wrapped.append(layer)

    if freeze_non_targets:
        for param in model.parameters():
            param.requires_grad_(False)
        for layer in wrapped:
            layer.weight.requires_grad_(True)

    manifest["wrap"] = {
        "bits": bits,
        "group_size": group_size,
        "num_wrapped_modules": len(wrapped),
        "wrapped_paths": targets,
        "freeze_non_targets": freeze_non_targets,
        "num_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if manifest_path is not None:
        write_module_manifest(manifest, manifest_path)
    return manifest
