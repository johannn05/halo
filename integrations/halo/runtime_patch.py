"""Runtime-only changes to a running Halo process. No file under ``halo/`` is edited.

Two things Path A (online distillation and GRPO through Halo's live weight sync) needs and Halo 1.3.0 does not do:

:func:`enable_dense_gemma4_sync`
    Halo refuses weight sync into dense Gemma 4 at the config
    (``halo/trainers/grpo/rollout/weight_push.py``, ``dense_tower_refusal``), because ``GEMMA4`` in
    ``halo/models/moe/family_specs.py`` lists no ``synced_dense_towers``. This sets it to
    ``("gemma4_text",)`` on the live spec object.

:func:`install_snapping_weight_sync`
    Halo's push sends master weights. This puts a :class:`~integrations.halo.snapping_sender.SnappingSender`
    in front of the trainer's vLLM client for every push and checks afterwards that every wrapped layer went
    out snapped.

And one thing every load of ``google/gemma-4-E4B-it`` needs:

:func:`enable_gemma4_audio_eager_attn`
    Halo hands one attention label to every tower of a composite, and E4B's audio tower refuses SDPA. This wraps
    Halo's two whole-model loaders so the label becomes :func:`gemma4_attn_implementation`, a per-tower dictionary.

Nothing here runs on import, and importing this module does not import Halo. Call
:func:`enable_dense_gemma4_sync` only after the Gate 2 ``probe-sync`` passed against a live vLLM server: Halo's
rule for the field is a GPU run in which the engine took the weights.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Callable, Mapping

from integrations.halo.snapping_sender import SnappingSender

DENSE_GEMMA4_TOWER = "gemma4_text"
GEMMA4_MODEL_TYPES = ("gemma4", "gemma4_text")
_FAMILY_SPECS_MODULE = "halo.models.moe.family_specs"
_GEMMA4_EP_MODULE = "halo.distributed.expert_parallel.families.gemma4"
_SNAPPING_MARKER = "_edgethink_snapping_weight_sync"


def _stale_references(family_specs: Any, spec: Any, ep_layer_classes: tuple[type, ...]) -> list[str]:
    """Every registry entry that claims a Gemma 4 spelling but is not ``spec`` itself."""
    stale = []
    if not any(entry is spec for entry in family_specs.MOE_FAMILY_SPECS):
        stale.append("MOE_FAMILY_SPECS")
    by_type = getattr(family_specs, "_SPECS_BY_MODEL_TYPE", None)
    for model_type in spec.model_types:
        if by_type is not None and by_type.get(model_type) is not spec:
            stale.append(f"_SPECS_BY_MODEL_TYPE[{model_type!r}]")
        if family_specs.find_moe_family_spec(model_type) is not spec:
            stale.append(f"find_moe_family_spec({model_type!r})")
    stale += [f"{cls.__name__}.FAMILY" for cls in ep_layer_classes if vars(cls).get("FAMILY") is not spec]
    return stale


def _refresh_references(family_specs: Any, spec: Any, ep_layer_classes: tuple[type, ...]) -> list[str]:
    """Point every registry entry for Gemma 4 at ``spec`` and drop the module's memoised views.

    With the in-place update of :func:`enable_dense_gemma4_sync` nothing is stale and this changes nothing. It
    exists for a process in which something replaced the spec object (``dataclasses.replace``) instead of updating
    it: the specs are compared by identity, so a registry left on the old object would keep refusing.
    """
    refreshed = []
    types = set(spec.model_types)
    specs = tuple(family_specs.MOE_FAMILY_SPECS)
    if not any(entry is spec for entry in specs):
        family_specs.MOE_FAMILY_SPECS = tuple(spec if types & set(entry.model_types) else entry for entry in specs)
        refreshed.append("MOE_FAMILY_SPECS")
    by_type = getattr(family_specs, "_SPECS_BY_MODEL_TYPE", None)
    if by_type is not None:
        for model_type in spec.model_types:
            if by_type.get(model_type) is not spec:
                by_type[model_type] = spec
                refreshed.append(f"_SPECS_BY_MODEL_TYPE[{model_type!r}]")
    for cls in ep_layer_classes:
        if vars(cls).get("FAMILY") is not spec:
            cls.FAMILY = spec
            refreshed.append(f"{cls.__name__}.FAMILY")
    if refreshed:
        # Views derived from the spec tuple (expert roots, per-expert layouts, ...) are memoised per process.
        for value in vars(family_specs).values():
            cache_clear = getattr(value, "cache_clear", None)
            if callable(cache_clear):
                cache_clear()
    return refreshed


def _gemma4_ep_layer_classes() -> tuple[type, ...]:
    try:
        module = importlib.import_module(_GEMMA4_EP_MODULE)
    except Exception:  # the EP layer needs the full Halo runtime; its absence leaves nothing to refresh
        return ()
    return tuple(
        value for value in vars(module).values() if isinstance(value, type) and "FAMILY" in vars(value)
    )


def enable_dense_gemma4_sync(
    family_specs: Any = None, ep_layer_classes: tuple[type, ...] | None = None
) -> dict[str, Any]:
    """Admit the dense ``gemma4_text`` tower to Halo's full-weight sync, in this process only.

    The live ``GEMMA4`` spec is updated in place. ``MoEFamilySpec`` is a frozen dataclass compared by identity, and
    the family tuple, the model-type index and ``EPGemma4MoELayer.FAMILY`` all hold that one object, so an in-place
    update reaches every one of them, whereas a replaced object would leave them on the old spec. After the update
    every reference is checked, and repaired if another object had taken a place.

    Idempotent: a second call changes nothing and says so. ``rollout_adapter_sync`` stays refused, and a bare
    text-only ``gemma4_text`` checkpoint stays refused, as for the Mistral dense tower. Returns what was done.
    ``family_specs`` and ``ep_layer_classes`` are for tests; by default they are Halo's own.
    """
    if family_specs is None:
        family_specs = importlib.import_module(_FAMILY_SPECS_MODULE)
    if ep_layer_classes is None:
        ep_layer_classes = _gemma4_ep_layer_classes()
    spec = family_specs.GEMMA4
    if tuple(spec.model_types) != GEMMA4_MODEL_TYPES:
        raise RuntimeError(
            f"family_specs.GEMMA4 claims {tuple(spec.model_types)}, expected {GEMMA4_MODEL_TYPES}: this is not the "
            "Halo 1.3.0 layout the patch was written against"
        )
    before = tuple(spec.synced_dense_towers)
    changed = DENSE_GEMMA4_TOWER not in before
    if changed:
        # Frozen dataclass: object.__setattr__ is the one way to keep the object, and with it every reference.
        object.__setattr__(spec, "synced_dense_towers", before + (DENSE_GEMMA4_TOWER,))
    refreshed = _refresh_references(family_specs, spec, ep_layer_classes)
    stale = _stale_references(family_specs, spec, ep_layer_classes)
    if stale:
        raise RuntimeError(f"stale Gemma 4 family references remain after the refresh: {stale}")
    return {
        "changed": changed,
        "synced_dense_towers_before": before,
        "synced_dense_towers": tuple(spec.synced_dense_towers),
        "refreshed_references": refreshed,
    }


def dense_gemma4_sync_enabled(family_specs: Any = None) -> bool:
    if family_specs is None:
        family_specs = importlib.import_module(_FAMILY_SPECS_MODULE)
    return DENSE_GEMMA4_TOWER in family_specs.GEMMA4.synced_dense_towers


class SnappingClient(SnappingSender):
    """A :class:`SnappingSender` that also answers for everything else the wrapped client does.

    The trainer scores through the same client object after a push (the first-push parity probe), so any attribute
    the sender does not define is the client's own.
    """

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or "_inner" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._inner, name)


def _unwrapped_model(trainer: Any) -> Any:
    try:
        unwrap = importlib.import_module("halo.models.introspection.unwrapping").unwrap_framework_wrappers
    except Exception:  # outside the Halo image the trainer's model is used as it is
        return trainer.model
    return unwrap(trainer.model)


def install_snapping_weight_sync(trainer: Any) -> Callable[..., Any]:
    """Make every weight push of ``trainer`` send snapped W3 weights, and prove it after each push.

    Halo's online trainer binds its push at construction as ``trainer.vllm_generation.sync_weights``
    (``halo/trainers/grpo/online.py``, ``_install_weight_sync``); that function reads the client from
    ``trainer.vllm_generation.vllm_client`` each time. The wrapper installed here swaps a fresh
    :class:`SnappingClient` in for the duration of one push, restores the client, and then calls
    ``require_complete()``: unless every wrapped layer went out snapped exactly once it raises, so a master weight
    cannot reach the engine unnoticed. A rank that does not forward (no client, or not the main process) pushes
    unchanged, as it sends nothing.

    Idempotent. Returns the installed function. ``trainer.snapped_weight_pushes`` counts verified pushes.
    """
    generation = getattr(trainer, "vllm_generation", None)
    if generation is None or not callable(getattr(generation, "sync_weights", None)):
        raise RuntimeError(
            "trainer.vllm_generation.sync_weights is missing: install the snapping sync after the trainer is "
            "constructed, on a trainer that rolls out through a vLLM server"
        )
    current = generation.sync_weights
    if getattr(current, _SNAPPING_MARKER, False):
        return current
    model = _unwrapped_model(trainer)
    SnappingSender(_NullSender(), model)  # fails here, at install, if the model holds no wrapped layer
    trainer.snapped_weight_pushes = 0

    def sync_weights(*args: Any, **kwargs: Any) -> Any:
        client = getattr(generation, "vllm_client", None)
        accelerator = getattr(trainer, "accelerator", None)
        forwards = client is not None and getattr(accelerator, "is_main_process", True)
        if not forwards:
            return current(*args, **kwargs)
        sender = SnappingClient(client, model)
        generation.vllm_client = sender
        try:
            result = current(*args, **kwargs)
        finally:
            generation.vllm_client = client
        sender.require_complete()
        trainer.snapped_weight_pushes += 1
        return result

    setattr(sync_weights, _SNAPPING_MARKER, True)
    generation.sync_weights = sync_weights
    # A direct call of the trainer's own method must take the same route.
    trainer._distributed_sync_weights = sync_weights
    return sync_weights


class _NullSender:
    def scope_co_load_groups(self, module_names: Any) -> None:
        pass

    def update_named_param(self, name: str, weights: Any, *, owned: bool = False) -> None:
        pass

    def finish_weight_update(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Per-tower attention for the Gemma 4 composites that carry an audio tower (E2B, E4B)
# ---------------------------------------------------------------------------

GEMMA4_AUDIO_MODEL_TYPE = "gemma4_audio"
GEMMA4_VISION_ATTN = "sdpa"
GEMMA4_AUDIO_ATTN = "eager"
# Whether the dictionary also names the root config (key ""). Settled by `gate12_probe.py check-attn` inside the
# Halo image, which builds the model with and without it.
GEMMA4_ATTN_SETS_ROOT = True
_USE_DEFAULT = object()
_MODEL_PREPARATION_MODULE = "halo.model_loading.model_preparation"
_CHECKPOINT_COVERAGE_MODULE = "halo.model_loading.checkpoint_coverage"
_ATTN_MARKER = "_edgethink_gemma4_per_tower_attn"
_TOWER_KEYS = ("text_config", "vision_config", "audio_config")


def _sub_config(config: Any, name: str) -> Any:
    if config is None:
        return None
    return config.get(name) if isinstance(config, Mapping) else getattr(config, name, None)


def has_gemma4_audio_tower(config: Any) -> bool:
    """True for a Gemma 4 composite whose ``audio_config`` is a ``gemma4_audio`` tower (E2B and E4B; not 26B-A4B)."""
    return _sub_config(_sub_config(config, "audio_config"), "model_type") == GEMMA4_AUDIO_MODEL_TYPE


def gemma4_attn_implementation(
    config: Any, text_attn: Any, *, set_root: Any = _USE_DEFAULT, vision_attn: Any = _USE_DEFAULT
) -> Any:
    """The ``attn_implementation`` to load a Gemma 4 checkpoint with, given the one resolved for its text tower.

    transformers sets a string on the root config and on every sub-config, and a tower that does not support SDPA
    raises when SDPA is asked of it by name. ``Gemma4AudioModel`` is such a tower (transformers 5.24.1), so
    ``google/gemma-4-E4B-it`` does not load under the single label Halo resolves. For a config with that tower and a
    non-eager string, this returns the per-tower dictionary transformers also accepts: the text tower (and the root)
    keep ``text_attn``, the vision tower takes ``sdpa``, the audio tower ``eager``. The text-only training and
    probes never run the audio tower, so its implementation cannot change a number.

    Anything else is returned unchanged: a config without the audio tower, ``eager``, ``None``, or a value that is
    already a dictionary. ``set_root`` and ``vision_attn`` (``None`` leaves the vision tower to transformers'
    default) exist for the in-image check that compares the variants.
    """
    if not isinstance(text_attn, str) or text_attn == GEMMA4_AUDIO_ATTN or not has_gemma4_audio_tower(config):
        return text_attn
    set_root = GEMMA4_ATTN_SETS_ROOT if set_root is _USE_DEFAULT else bool(set_root)
    vision_attn = GEMMA4_VISION_ATTN if vision_attn is _USE_DEFAULT else vision_attn
    towers: dict[str, str] = {"": text_attn} if set_root else {}
    towers["text_config"] = text_attn
    if vision_attn is not None and _sub_config(config, "vision_config") is not None:
        towers["vision_config"] = vision_attn
    towers["audio_config"] = GEMMA4_AUDIO_ATTN
    return towers


def tower_attn_implementations(config: Any) -> dict[str, Any]:
    """``_attn_implementation`` as recorded on the root config and on each tower's sub-config."""
    found = {"root": getattr(config, "_attn_implementation", None)}
    for key in _TOWER_KEYS:
        tower = _sub_config(config, key)
        if tower is not None:
            found[key] = getattr(tower, "_attn_implementation", None)
    return found


def _per_tower_kwargs(
    model_name_or_path: Any, kwargs: dict[str, Any], resolve_config: Any, conversions: list[dict[str, Any]]
) -> dict[str, Any]:
    """``kwargs`` with a string ``attn_implementation`` replaced by the per-tower dictionary where one applies."""
    requested = kwargs.get("attn_implementation")
    if not isinstance(requested, str) or requested == GEMMA4_AUDIO_ATTN:
        return kwargs
    config = kwargs.get("config")
    if config is None and callable(resolve_config) and isinstance(model_name_or_path, str):
        try:
            config = resolve_config(
                model_name_or_path,
                revision=kwargs.get("revision"),
                trust_remote_code=kwargs.get("trust_remote_code", False),
            )
        except Exception:  # the loader reads the config next and reports what is wrong with it
            return kwargs
    applied = gemma4_attn_implementation(config, requested)
    if applied is requested:
        return kwargs
    conversions.append({"model": model_name_or_path, "requested": requested, "applied": dict(applied)})
    return {**kwargs, "attn_implementation": applied}


def _wrap_loader(original: Callable[..., Any], name_index: int, resolve_config: Any) -> Callable[..., Any]:
    """``original`` with its ``attn_implementation`` keyword converted; ``name_index`` is the position of the
    checkpoint name among its positional arguments."""
    conversions: list[dict[str, Any]] = []

    def loader(*args: Any, **kwargs: Any) -> Any:
        name = args[name_index] if len(args) > name_index else kwargs.get("model_name_or_path")
        return original(*args, **_per_tower_kwargs(name, kwargs, resolve_config, conversions))

    loader.__name__ = getattr(original, "__name__", "loader")
    loader.__doc__ = getattr(original, "__doc__", None)
    loader.__wrapped__ = original  # type: ignore[attr-defined]
    loader.conversions = conversions  # type: ignore[attr-defined]
    setattr(loader, _ATTN_MARKER, True)
    return loader


def _rebind(original: Any, replacement: Any, modules: Mapping[str, Any]) -> list[str]:
    """Point every module-level name that is ``original`` at ``replacement``. Halo's modules import their loaders
    by name, so replacing the name where it is defined would leave every importer on the old function."""
    rebound = []
    for module_name, module in list(modules.items()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for attribute, value in list(namespace.items()):
            if value is original:
                namespace[attribute] = replacement
                rebound.append(f"{module_name}.{attribute}")
    return sorted(rebound)


def enable_gemma4_audio_eager_attn(
    model_preparation: Any = None, checkpoint_coverage: Any = None, modules: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Make Halo's own loaders build an audio-carrying Gemma 4 with per-tower attention, in this process only.

    ``halo.model_loading.model_preparation.auto_load_model`` and
    ``halo.model_loading.checkpoint_coverage.from_pretrained_verified`` are the two functions through which Halo's
    whole-model loads reach ``from_pretrained`` (the trainer's policy in ``parallel/whole_model.py``, the frozen
    teacher and reference in ``parallel/frozen_models.py``). Each is wrapped so that a string
    ``attn_implementation`` becomes :func:`gemma4_attn_implementation` of the checkpoint's config, and every module
    that already imported the function by name is pointed at the wrapper. Everything else passes through
    untouched: other families, Gemma 4 26B-A4B, ``eager``, and an ``attn_implementation`` that is already a
    dictionary. No file under ``halo/`` is edited.

    The expert-parallel and tensor-parallel shells (``lazy_safetensors/meta_shell.py``) build from the config
    without these functions and are not covered; a single-GPU dense run does not use them.

    Idempotent: a second call wraps nothing again, and only rebinds names imported since. Returns what was done;
    the wrappers' ``conversions`` lists record every load they changed. The arguments are for tests.
    """
    if model_preparation is None:
        model_preparation = importlib.import_module(_MODEL_PREPARATION_MODULE)
    if checkpoint_coverage is None:
        checkpoint_coverage = importlib.import_module(_CHECKPOINT_COVERAGE_MODULE)
    if modules is None:
        modules = sys.modules
    resolve_config = getattr(model_preparation, "resolve_build_config", None)
    report: dict[str, Any] = {"changed": False, "wrapped": [], "rebound": []}
    targets = (
        (checkpoint_coverage, "from_pretrained_verified", 1),
        (model_preparation, "auto_load_model", 0),
    )
    for owner, name, name_index in targets:
        current = getattr(owner, name)
        if getattr(current, _ATTN_MARKER, False):
            wrapper, original = current, current.__wrapped__
        else:
            wrapper, original = _wrap_loader(current, name_index, resolve_config), current
            setattr(owner, name, wrapper)
            report["changed"] = True
            report["wrapped"].append(name)
        report["rebound"] += _rebind(original, wrapper, modules)
    return report


def gemma4_audio_eager_attn_enabled(model_preparation: Any = None) -> bool:
    if model_preparation is None:
        model_preparation = importlib.import_module(_MODEL_PREPARATION_MODULE)
    return bool(getattr(model_preparation.auto_load_model, _ATTN_MARKER, False))


def gemma4_attn_conversions(model_preparation: Any = None, checkpoint_coverage: Any = None) -> list[dict[str, Any]]:
    """Every load the wrappers changed so far, in order, as ``{model, requested, applied}``."""
    if model_preparation is None:
        model_preparation = importlib.import_module(_MODEL_PREPARATION_MODULE)
    if checkpoint_coverage is None:
        checkpoint_coverage = importlib.import_module(_CHECKPOINT_COVERAGE_MODULE)
    found: list[dict[str, Any]] = []
    for function in (model_preparation.auto_load_model, checkpoint_coverage.from_pretrained_verified):
        found += list(getattr(function, "conversions", ()))
    return found
