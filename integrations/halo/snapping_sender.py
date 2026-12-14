"""Send snapped W3 weights through a Halo weight push.

Halo's push streams ``named_parameters()`` storage to the rollout engine
(``halo/trainers/grpo/rollout/weight_push.py``, ``_send_dense_weights``). For a
model wrapped with :class:`~quantization.ste.STEQuantizedLinear` that storage
is the master shadow weight, while the engine must roll out with
``codes * scales``. :class:`SnappingSender` sits between the push and the
engine client and replaces each wrapped master weight by its snapped weight;
every other tensor is forwarded unchanged.

The class implements Halo's four-method ``WeightSyncSender`` protocol by duck
typing and imports nothing from Halo, so it is testable on CPU.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import Tensor, nn

from quantization.ste import STEQuantizedLinear, _is_dtensor, snap_weight


def _storage_key(tensor: Any) -> tuple[int, int, tuple[int, ...]] | None:
    """Storage pointer, offset and shape, or ``None`` for a tensor with no single local storage to point at.

    Under FSDP2 a parameter is a ``DTensor``: a shard per rank, gathered into a new full tensor before a push, so
    its storage never equals what is sent. A meta tensor has no storage either. Such tensors are matched by name.
    """
    if not isinstance(tensor, Tensor) or _is_dtensor(tensor) or tensor.device.type == "meta":
        return None
    try:
        return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape))
    except (RuntimeError, NotImplementedError, AttributeError):
        return None


class SnappingSender:
    """Forward a weight push, snapping every wrapped master weight on the way.

    A pushed tensor is recognised as a master weight first by storage (the
    push hands over the live parameter's data, under a hub name that may
    differ from the module path) and otherwise by its name
    ``<module path>.weight``. A ``DTensor`` master weight (FSDP2) has no
    storage to match and is recognised by name alone, so there the pushed
    name has to be the module path. :meth:`require_complete` raises unless
    every wrapped layer was snapped exactly once, so a push that silently
    sent a master weight, or skipped a layer, cannot pass.
    """

    def __init__(self, inner: Any, model: nn.Module) -> None:
        self._inner = inner
        self._layers: dict[str, STEQuantizedLinear] = {
            f"{name}.weight": module
            for name, module in model.named_modules()
            if isinstance(module, STEQuantizedLinear)
        }
        if not self._layers:
            raise ValueError("model has no STEQuantizedLinear layer; there is nothing to snap")
        self._by_storage = {
            key: name for name, layer in self._layers.items() if (key := _storage_key(layer.weight)) is not None
        }
        self.snapped: dict[str, int] = {}
        self.forwarded: list[str] = []

    @property
    def num_wrapped(self) -> int:
        return len(self._layers)

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None:
        self._inner.scope_co_load_groups(module_names)

    def _wrapped_name(self, name: str, weights: Tensor) -> str | None:
        key = _storage_key(weights)
        if key is not None and key in self._by_storage:
            return self._by_storage[key]
        return name if name in self._layers else None

    def update_named_param(self, name: str, weights: Tensor, *, owned: bool = False) -> None:
        wrapped = self._wrapped_name(name, weights)
        self.forwarded.append(name)
        if wrapped is None:
            self._inner.update_named_param(name, weights, owned=owned)
            return
        layer = self._layers[wrapped]
        with torch.no_grad():
            snapped = snap_weight(weights, layer.bits, layer.group_size, layer.scale_clamp_min).snapped_weight
        self.snapped[wrapped] = self.snapped.get(wrapped, 0) + 1
        # A tensor made for this push: the client may keep it without a copy.
        self._inner.update_named_param(name, snapped.to(weights.dtype), owned=True)

    def finish_weight_update(self) -> None:
        self._inner.finish_weight_update()

    def abort_weight_update(self) -> None:
        self._inner.abort_weight_update()

    def require_complete(self) -> None:
        """Raise unless each wrapped layer was snapped exactly once in this push."""
        missing = sorted(set(self._layers) - set(self.snapped))
        repeated = sorted(name for name, count in self.snapped.items() if count != 1)
        if missing or repeated:
            raise RuntimeError(
                f"snapped {len(self.snapped)} of {len(self._layers)} wrapped weights; "
                f"missing {missing[:5]}{' ...' if len(missing) > 5 else ''}, "
                f"sent more than once {repeated[:5]}{' ...' if len(repeated) > 5 else ''}. "
                "The engine would hold master weights or stale layers."
            )
