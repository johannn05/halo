"""CPU tests for ``integrations/halo/runtime_patch.py``.

Halo does not import outside its image, so the family registry is a stand-in with the properties the patch relies on
in ``halo/models/moe/family_specs.py``: a frozen dataclass compared by identity, a tuple of specs, an index by
model type built once at import, a lookup that reads the index, and memoised views of the tuple. The trainer is a
stand-in that binds its push the way ``DistributedOnlineGRPOTrainer._install_weight_sync`` does.
"""

from __future__ import annotations

import subprocess
import sys
import types
from dataclasses import FrozenInstanceError, dataclass, replace
from functools import lru_cache
from pathlib import Path

import pytest
import torch
from torch import nn

from integrations.halo import (
    DENSE_GEMMA4_TOWER,
    GEMMA4_AUDIO_ATTN,
    GEMMA4_VISION_ATTN,
    SnappingClient,
    dense_gemma4_sync_enabled,
    enable_dense_gemma4_sync,
    enable_gemma4_audio_eager_attn,
    gemma4_attn_conversions,
    gemma4_attn_implementation,
    gemma4_audio_eager_attn_enabled,
    has_gemma4_audio_tower,
    install_snapping_weight_sync,
    tower_attn_implementations,
)
from quantization import snap_weight, wrap_decoder_linears

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# enable_dense_gemma4_sync
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Spec:
    model_types: tuple[str, ...]
    synced_dense_towers: tuple[str, ...] = ()
    expert_weight_roots: tuple[str, ...] = ("gate_up_proj",)


def _family_specs(gemma4_towers: tuple[str, ...] = ()):
    """A module shaped like ``halo.models.moe.family_specs``."""
    module = types.ModuleType("fake_family_specs")
    module.GEMMA4 = _Spec(("gemma4", "gemma4_text"), gemma4_towers)
    module.MISTRAL4 = _Spec(("mistral4", "mistral3"), ("ministral3",))
    module.QWEN3 = _Spec(("qwen3_moe",))
    module.MOE_FAMILY_SPECS = (module.GEMMA4, module.MISTRAL4, module.QWEN3)
    module._SPECS_BY_MODEL_TYPE = {mt: spec for spec in module.MOE_FAMILY_SPECS for mt in spec.model_types}
    module.find_moe_family_spec = lambda model_type: module._SPECS_BY_MODEL_TYPE.get(model_type or "")

    @lru_cache(maxsize=1)
    def expert_weight_roots():
        return frozenset(root for spec in module.MOE_FAMILY_SPECS for root in spec.expert_weight_roots)

    module.expert_weight_roots = expert_weight_roots
    return module


def _ep_layer(spec):
    return type("EPGemma4MoELayer", (), {"FAMILY": spec})


def _refused(module, root_type: str, tower_type: str | None) -> bool:
    """Halo's rule (``weight_push._synced_dense_tower``): a dense tower syncs only under a composite whose family
    lists it."""
    spec = module.find_moe_family_spec(root_type)
    composite = tower_type is not None
    return not (composite and spec is not None and tower_type in spec.synced_dense_towers)


def test_enable_is_in_place_and_idempotent():
    module = _family_specs()
    spec, layer = module.GEMMA4, _ep_layer(module.GEMMA4)
    module.expert_weight_roots()
    assert not dense_gemma4_sync_enabled(module)
    assert _refused(module, "gemma4", "gemma4_text")
    with pytest.raises(FrozenInstanceError):
        spec.synced_dense_towers = ("gemma4_text",)  # the dataclass is frozen: plain assignment is not available

    first = enable_dense_gemma4_sync(module, (layer,))
    assert first == {
        "changed": True,
        "synced_dense_towers_before": (),
        "synced_dense_towers": (DENSE_GEMMA4_TOWER,),
        "refreshed_references": [],
    }
    # The same object everywhere: nothing can be left holding an old spec.
    assert module.GEMMA4 is spec and module.MOE_FAMILY_SPECS[0] is spec and layer.FAMILY is spec
    assert module.find_moe_family_spec("gemma4") is spec and module.find_moe_family_spec("gemma4_text") is spec
    assert spec.synced_dense_towers == ("gemma4_text",) and dense_gemma4_sync_enabled(module)
    assert module.expert_weight_roots.cache_info().currsize == 1   # nothing was refreshed, so nothing was dropped

    assert not _refused(module, "gemma4", "gemma4_text")           # the composite E4B checkpoint
    assert _refused(module, "gemma4_text", None)                   # a bare text-only config stays refused
    assert _refused(module, "gemma4", "gemma3_text")               # another tower under the same composite
    assert module.MISTRAL4.synced_dense_towers == ("ministral3",)  # other families untouched

    second = enable_dense_gemma4_sync(module, (layer,))
    assert second["changed"] is False and second["refreshed_references"] == []
    assert second["synced_dense_towers_before"] == second["synced_dense_towers"] == ("gemma4_text",)
    assert spec.synced_dense_towers == ("gemma4_text",)            # not appended twice


def test_enable_keeps_towers_already_listed():
    module = _family_specs(gemma4_towers=("some_other_tower",))
    report = enable_dense_gemma4_sync(module, ())
    assert report["synced_dense_towers"] == ("some_other_tower", "gemma4_text")


def test_stale_registry_references_are_refreshed():
    """If something replaced the spec object, every registry still on the old one is repointed."""
    module = _family_specs()
    old = module.GEMMA4
    layer = _ep_layer(old)
    module.expert_weight_roots()
    module.GEMMA4 = replace(old, expert_weight_roots=("gate_proj", "up_proj"))   # tuple, index and layer stay on `old`
    assert module.find_moe_family_spec("gemma4") is old and module.MOE_FAMILY_SPECS[0] is old

    report = enable_dense_gemma4_sync(module, (layer,))
    new = module.GEMMA4
    assert new is not old and report["changed"] is True
    assert report["refreshed_references"] == [
        "MOE_FAMILY_SPECS",
        "_SPECS_BY_MODEL_TYPE['gemma4']",
        "_SPECS_BY_MODEL_TYPE['gemma4_text']",
        "EPGemma4MoELayer.FAMILY",
    ]
    assert module.MOE_FAMILY_SPECS == (new, module.MISTRAL4, module.QWEN3)        # same order, one entry replaced
    assert module.find_moe_family_spec("gemma4") is new and module.find_moe_family_spec("gemma4_text") is new
    assert module.find_moe_family_spec("mistral3") is module.MISTRAL4
    assert layer.FAMILY is new and new.synced_dense_towers == ("gemma4_text",)
    assert old.synced_dense_towers == ()                                          # the orphan is left alone
    assert module.expert_weight_roots.cache_info().currsize == 0                  # the memoised view was dropped
    assert module.expert_weight_roots() == frozenset({"gate_up_proj", "gate_proj", "up_proj"})

    assert enable_dense_gemma4_sync(module, (layer,))["refreshed_references"] == []


def test_enable_refuses_an_unexpected_layout_and_unrepairable_lookup():
    module = _family_specs()
    module.GEMMA4 = _Spec(("gemma4",))
    with pytest.raises(RuntimeError, match="not the Halo 1.3.0 layout"):
        enable_dense_gemma4_sync(module, ())

    module = _family_specs()
    module.find_moe_family_spec = lambda model_type: None     # a lookup the patch cannot repoint
    with pytest.raises(RuntimeError, match="stale Gemma 4 family references"):
        enable_dense_gemma4_sync(module, ())


def test_importing_the_patch_imports_no_halo_and_changes_nothing():
    code = (
        "import sys\n"
        "import integrations.halo\n"
        "import integrations.halo.runtime_patch\n"
        "print(sorted(m for m in sys.modules if m == 'halo' or m.startswith('halo.')))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_enable_on_real_halo_when_it_imports():
    """Runs inside the Halo image only. The spec is restored afterwards."""
    try:
        from halo.models.moe import family_specs
    except Exception:
        pytest.skip("Halo does not import here")
    spec, before = family_specs.GEMMA4, family_specs.GEMMA4.synced_dense_towers
    try:
        report = enable_dense_gemma4_sync()
        assert DENSE_GEMMA4_TOWER in spec.synced_dense_towers and report["refreshed_references"] == []
        assert family_specs.find_moe_family_spec("gemma4") is spec is family_specs.GEMMA4
        assert any(entry is spec for entry in family_specs.MOE_FAMILY_SPECS)
        assert enable_dense_gemma4_sync()["changed"] is False
    finally:
        object.__setattr__(spec, "synced_dense_towers", before)


# ---------------------------------------------------------------------------
# install_snapping_weight_sync
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([_Block(), _Block()])
        self.language_model.embed_tokens = nn.Embedding(16, 128)


def _wrapped_model() -> nn.Module:
    torch.manual_seed(0)
    model = _Model().to(torch.bfloat16)
    wrap_decoder_linears(model, allowed_target_prefixes=("language_model",))
    return model


class _Client:
    """Stands in for the vLLM client TRL holds: the sender protocol plus the scoring the parity probe uses."""

    def __init__(self):
        self.pushes: list[dict[str, torch.Tensor]] = []
        self._open: dict[str, torch.Tensor] = {}
        self.aborted = 0
        self.scored = 0

    def scope_co_load_groups(self, module_names):
        list(module_names)

    def update_named_param(self, name, weights, *, owned=False):
        self._open[name] = weights.detach().clone()

    def finish_weight_update(self):
        self.pushes.append(self._open)
        self._open = {}

    def abort_weight_update(self):
        self.aborted += 1

    def score_completion_logprobs(self, prompt_ids, completion_ids):
        self.scored += 1
        return [0.0] * len(completion_ids)


class _Trainer:
    """Binds its push at construction, as Halo's online trainer does (``online.py``, ``_install_weight_sync``)."""

    def __init__(self, model, *, main: bool = True, skip: str | None = None, fail: bool = False):
        self.model = model
        self.accelerator = types.SimpleNamespace(is_main_process=main)
        self.vllm_generation = types.SimpleNamespace(vllm_client=_Client())
        self.vllm_generation.sync_weights = types.MethodType(type(self)._distributed_sync_weights, self)
        self.skip, self.fail = skip, fail
        self.client_seen_by_probe = None

    def _distributed_sync_weights(self):
        client = self.vllm_generation.vllm_client if self.accelerator.is_main_process else None
        if client is None:
            return "no client on this rank"
        client.scope_co_load_groups(name for name, _ in self.model.named_modules())
        for name, param in self.model.named_parameters():
            if name == self.skip:
                continue
            client.update_named_param(name, param.data)
        if self.fail:
            raise OSError("the engine went away mid-push")
        client.finish_weight_update()
        self.client_seen_by_probe = client
        client.score_completion_logprobs([1], [2, 3])  # the first-push parity probe scores through the same object
        return "pushed"


def _masters(model) -> dict[str, torch.Tensor]:
    return {name: param for name, param in model.named_parameters() if "_proj" in name}


def test_every_push_goes_out_snapped_and_is_verified():
    model = _wrapped_model()
    trainer = _Trainer(model)
    client = trainer.vllm_generation.vllm_client
    bound_before = trainer.vllm_generation.sync_weights

    installed = install_snapping_weight_sync(trainer)
    assert trainer.vllm_generation.sync_weights is installed is not bound_before
    assert trainer.snapped_weight_pushes == 0

    assert trainer.vllm_generation.sync_weights() == "pushed"
    assert trainer.snapped_weight_pushes == 1
    assert trainer.vllm_generation.vllm_client is client             # the real client is back in place
    assert isinstance(trainer.client_seen_by_probe, SnappingClient)  # the push itself saw the snapping client
    assert client.scored == 1                                        # and scoring passed through it

    sent = client.pushes[0]
    masters = _masters(model)
    assert len(masters) == 4 and set(sent) == set(dict(model.named_parameters()))
    for name, master in masters.items():
        assert torch.equal(sent[name], snap_weight(master).snapped_weight)
        assert not torch.equal(sent[name], master)                   # zero master weights reached the client
    embed = "language_model.embed_tokens.weight"
    assert torch.equal(sent[embed], dict(model.named_parameters())[embed])   # frozen tensors unchanged

    # A second push gets a fresh sender: the exactly-once rule is per push, and it follows the weights.
    with torch.no_grad():
        masters["language_model.layers.0.q_proj.weight"].mul_(1.5)
    trainer._distributed_sync_weights()                              # the trainer's own method takes the same route
    assert trainer.snapped_weight_pushes == 2 and len(client.pushes) == 2
    name = "language_model.layers.0.q_proj.weight"
    assert torch.equal(client.pushes[1][name], snap_weight(masters[name]).snapped_weight)
    assert not torch.equal(client.pushes[1][name], client.pushes[0][name])

    assert install_snapping_weight_sync(trainer) is installed        # idempotent: not wrapped twice
    trainer.vllm_generation.sync_weights()
    assert trainer.snapped_weight_pushes == 3 and len(client.pushes) == 3


def test_a_push_that_leaks_or_skips_a_layer_raises():
    model = _wrapped_model()
    trainer = _Trainer(model, skip="language_model.layers.1.o_proj.weight")
    client = trainer.vllm_generation.vllm_client
    install_snapping_weight_sync(trainer)
    with pytest.raises(RuntimeError, match="snapped 3 of 4 wrapped weights"):
        trainer.vllm_generation.sync_weights()
    assert trainer.snapped_weight_pushes == 0
    assert trainer.vllm_generation.vllm_client is client             # restored although the check failed

    # A master weight sent as a copy under a name the sender does not know is a leak, and is caught the same way.
    class _RenamingTrainer(_Trainer):
        def _distributed_sync_weights(self):
            client = self.vllm_generation.vllm_client
            for name, param in self.model.named_parameters():
                client.update_named_param("hub." + name, param.data.clone())
            client.finish_weight_update()

    trainer = _RenamingTrainer(_wrapped_model())
    install_snapping_weight_sync(trainer)
    with pytest.raises(RuntimeError, match="snapped 0 of 4"):
        trainer.vllm_generation.sync_weights()


def test_client_is_restored_when_the_push_itself_fails():
    trainer = _Trainer(_wrapped_model(), fail=True)
    client = trainer.vllm_generation.vllm_client
    install_snapping_weight_sync(trainer)
    with pytest.raises(OSError, match="mid-push"):
        trainer.vllm_generation.sync_weights()
    assert trainer.vllm_generation.vllm_client is client and trainer.snapped_weight_pushes == 0


def test_a_rank_that_does_not_forward_is_left_alone():
    trainer = _Trainer(_wrapped_model(), main=False)
    install_snapping_weight_sync(trainer)
    assert trainer.vllm_generation.sync_weights() == "no client on this rank"
    assert trainer.snapped_weight_pushes == 0

    trainer = _Trainer(_wrapped_model())
    trainer.vllm_generation.vllm_client = None
    install_snapping_weight_sync(trainer)
    assert trainer.vllm_generation.sync_weights() == "no client on this rank"


def test_install_refuses_a_trainer_it_cannot_guard():
    with pytest.raises(RuntimeError, match="vllm_generation.sync_weights is missing"):
        install_snapping_weight_sync(types.SimpleNamespace(model=_wrapped_model()))
    with pytest.raises(RuntimeError, match="vllm_generation.sync_weights is missing"):
        no_sync = types.SimpleNamespace(model=_wrapped_model(), vllm_generation=types.SimpleNamespace())
        install_snapping_weight_sync(no_sync)
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="nothing to snap"):
        install_snapping_weight_sync(_Trainer(_Model()))             # not wrapped: there is no W3 weight to send


def test_snapping_client_passes_unknown_attributes_through():
    client = _Client()
    proxy = SnappingClient(client, _wrapped_model())
    assert proxy.score_completion_logprobs([1], [2]) == [0.0] and client.scored == 1
    assert proxy.num_wrapped == 4                                    # its own attributes win
    with pytest.raises(AttributeError):
        proxy.no_such_method


# ---------------------------------------------------------------------------
# Per-tower attention for Gemma 4 E4B: gemma4_attn_implementation, enable_gemma4_audio_eager_attn
# ---------------------------------------------------------------------------


def _e4b_config(audio: bool = True, vision: bool = True):
    """The shape of google/gemma-4-E4B-it's config: a gemma4 root over text, vision and audio towers."""
    return types.SimpleNamespace(
        model_type="gemma4",
        text_config=types.SimpleNamespace(model_type="gemma4_text"),
        vision_config=types.SimpleNamespace(model_type="gemma4_vision") if vision else None,
        audio_config=types.SimpleNamespace(model_type="gemma4_audio") if audio else None,
    )


@pytest.mark.parametrize("label", ["sdpa", "sdpa_flex_sliding"])
def test_per_tower_dictionary_for_a_config_with_the_audio_tower(label):
    towers = gemma4_attn_implementation(_e4b_config(), label)
    assert towers == {"": label, "text_config": label, "vision_config": "sdpa", "audio_config": "eager"}
    assert (GEMMA4_VISION_ATTN, GEMMA4_AUDIO_ATTN) == ("sdpa", "eager")
    assert has_gemma4_audio_tower(_e4b_config()) and not has_gemma4_audio_tower(_e4b_config(audio=False))
    # The variants the in-image check compares: the root key left out, and the vision tower left to its default.
    assert gemma4_attn_implementation(_e4b_config(), label, set_root=False) == {
        "text_config": label, "vision_config": "sdpa", "audio_config": "eager"
    }
    assert "vision_config" not in gemma4_attn_implementation(_e4b_config(), label, vision_attn=None)
    assert "vision_config" not in gemma4_attn_implementation(_e4b_config(vision=False), label)
    # A config read as plain JSON gives the same answer.
    as_json = {"model_type": "gemma4", "vision_config": {}, "audio_config": {"model_type": "gemma4_audio"}}
    assert gemma4_attn_implementation(as_json, label)["audio_config"] == "eager"


def test_everything_else_keeps_its_attention_implementation():
    e4b, a4b = _e4b_config(), _e4b_config(audio=False)
    assert gemma4_attn_implementation(a4b, "sdpa") == "sdpa"                   # 26B-A4B: no audio tower
    assert gemma4_attn_implementation(e4b, "eager") == "eager"                 # eager suits every tower
    assert gemma4_attn_implementation(e4b, None) is None                       # unpinned: transformers decides
    given = {"text_config": "sdpa", "audio_config": "eager"}
    assert gemma4_attn_implementation(e4b, given) is given                     # already per tower
    other_audio = types.SimpleNamespace(model_type="qwen", audio_config=types.SimpleNamespace(model_type="whisper"))
    assert gemma4_attn_implementation(other_audio, "sdpa") == "sdpa"           # another family's audio tower
    assert gemma4_attn_implementation(None, "sdpa") == "sdpa"


def _halo_loading_modules():
    """Stand-ins for Halo's two loader modules and three modules that imported the loaders by name."""
    calls: list[tuple] = []
    coverage = types.ModuleType("halo.model_loading.checkpoint_coverage")

    def from_pretrained_verified(model_class, model_name_or_path, *, excuse_task_head=True, source=None, **kwargs):
        calls.append(("verified", model_name_or_path, kwargs.get("attn_implementation")))
        return types.SimpleNamespace(loaded=model_name_or_path, attn=kwargs.get("attn_implementation"))

    coverage.from_pretrained_verified = from_pretrained_verified
    preparation = types.ModuleType("halo.model_loading.model_preparation")
    preparation.from_pretrained_verified = from_pretrained_verified            # imported by name, as in Halo
    preparation.configs = {"google/gemma-4-E4B-it": _e4b_config(), "google/gemma-4-26B-A4B-it": _e4b_config(False)}
    preparation.config_reads = []

    def resolve_build_config(model_name_or_path, *, revision, trust_remote_code):
        preparation.config_reads.append((model_name_or_path, revision))
        return preparation.configs[model_name_or_path]

    def auto_load_model(model_name_or_path, *, trust_remote_code=False, model_class=None, text_only=False, **kwargs):
        calls.append(("auto", model_name_or_path, kwargs.get("attn_implementation")))
        return preparation.from_pretrained_verified(model_class, model_name_or_path, **kwargs)

    preparation.resolve_build_config = resolve_build_config
    preparation.auto_load_model = auto_load_model
    whole_model = types.ModuleType("halo.model_loading.parallel.whole_model")
    whole_model.auto_load_model, whole_model.from_pretrained_verified = auto_load_model, from_pretrained_verified
    frozen = types.ModuleType("halo.model_loading.parallel.frozen_models")
    frozen.auto_load_model = auto_load_model
    unrelated = types.ModuleType("somewhere.else")
    unrelated.auto_load_model = lambda *args, **kwargs: "another function of the same name"
    modules = {module.__name__: module for module in (coverage, preparation, whole_model, frozen, unrelated)}
    modules["not_a_module"] = None                                             # sys.modules holds such entries
    originals = {"auto": auto_load_model, "verified": from_pretrained_verified}
    return preparation, coverage, modules, calls, originals


def test_enable_wraps_halos_loaders_and_every_module_that_imported_them():
    preparation, coverage, modules, calls, originals = _halo_loading_modules()
    whole_model_name = "halo.model_loading.parallel.whole_model"
    whole_model, frozen = modules[whole_model_name], modules["halo.model_loading.parallel.frozen_models"]
    assert not gemma4_audio_eager_attn_enabled(preparation)
    report = enable_gemma4_audio_eager_attn(preparation, coverage, modules)
    assert report["changed"] is True and report["wrapped"] == ["from_pretrained_verified", "auto_load_model"]
    assert report["rebound"] == [
        "halo.model_loading.model_preparation.from_pretrained_verified",
        f"{whole_model_name}.from_pretrained_verified",
        "halo.model_loading.parallel.frozen_models.auto_load_model",
        f"{whole_model_name}.auto_load_model",
    ]
    assert gemma4_audio_eager_attn_enabled(preparation)
    # One wrapper per loader, reached from every module that held the original.
    assert whole_model.auto_load_model is frozen.auto_load_model is preparation.auto_load_model
    assert whole_model.from_pretrained_verified is coverage.from_pretrained_verified
    assert preparation.auto_load_model.__wrapped__ is originals["auto"]
    assert modules["somewhere.else"].auto_load_model() == "another function of the same name"

    # The trainer's call (parallel/whole_model.py): a config and the one resolved label.
    e4b = preparation.configs["google/gemma-4-E4B-it"]
    model = whole_model.auto_load_model(
        "google/gemma-4-E4B-it", config=e4b, attn_implementation="sdpa_flex_sliding", revision="4ecc2ba6"
    )
    per_tower = {
        "": "sdpa_flex_sliding", "text_config": "sdpa_flex_sliding", "vision_config": "sdpa", "audio_config": "eager"
    }
    assert model.attn == per_tower
    assert calls == [("auto", "google/gemma-4-E4B-it", per_tower), ("verified", "google/gemma-4-E4B-it", per_tower)]
    assert preparation.config_reads == []                                      # the caller's config was enough
    assert gemma4_attn_conversions(preparation, coverage) == [
        {"model": "google/gemma-4-E4B-it", "requested": "sdpa_flex_sliding", "applied": per_tower}
    ]                                                                          # converted once, by the outer loader


def test_wrapped_loaders_read_the_config_when_none_is_passed_and_leave_other_loads_alone():
    preparation, coverage, modules, calls, _ = _halo_loading_modules()
    enable_gemma4_audio_eager_attn(preparation, coverage, modules)
    whole_model = modules["halo.model_loading.parallel.whole_model"]

    # A direct from_pretrained_verified call without a config (parallel/whole_model.py, load_whole_model).
    e4b = "google/gemma-4-E4B-it"
    model = whole_model.from_pretrained_verified(object, e4b, attn_implementation="sdpa", revision="r")
    assert model.attn["audio_config"] == "eager" and preparation.config_reads == [("google/gemma-4-E4B-it", "r")]

    calls.clear()
    assert whole_model.auto_load_model("google/gemma-4-26B-A4B-it", attn_implementation="sdpa").attn == "sdpa"
    assert whole_model.auto_load_model("google/gemma-4-E4B-it", attn_implementation="eager").attn == "eager"
    assert whole_model.auto_load_model("google/gemma-4-E4B-it").attn is None
    given = {"text_config": "sdpa", "audio_config": "eager"}
    assert whole_model.auto_load_model("google/gemma-4-E4B-it", attn_implementation=given).attn is given
    # A state-dict build has no checkpoint name to read a config from, and a config that cannot be read is the
    # loader's to report.
    assert whole_model.from_pretrained_verified(object, None, attn_implementation="sdpa").attn == "sdpa"
    assert whole_model.auto_load_model("no/such-model", attn_implementation="sdpa").attn == "sdpa"
    assert len(gemma4_attn_conversions(preparation, coverage)) == 1            # only the E4B load above


def test_enable_is_idempotent_and_catches_later_imports():
    preparation, coverage, modules, _, originals = _halo_loading_modules()
    first = enable_gemma4_audio_eager_attn(preparation, coverage, modules)
    wrapper = preparation.auto_load_model
    again = enable_gemma4_audio_eager_attn(preparation, coverage, modules)
    assert first["changed"] is True and again == {"changed": False, "wrapped": [], "rebound": []}
    assert preparation.auto_load_model is wrapper and wrapper.__wrapped__ is originals["auto"]   # not wrapped twice

    # A module that got hold of the original function afterwards is caught by the next call.
    late = types.ModuleType("halo.late")
    late.auto_load_model = originals["auto"]
    modules["halo.late"] = late
    assert enable_gemma4_audio_eager_attn(preparation, coverage, modules)["rebound"] == ["halo.late.auto_load_model"]
    assert late.auto_load_model is wrapper


def test_tower_attn_implementations_reads_each_sub_config():
    config = _e4b_config()
    config._attn_implementation = "sdpa_flex_sliding"
    config.text_config._attn_implementation = "sdpa_flex_sliding"
    config.vision_config._attn_implementation = "sdpa"
    config.audio_config._attn_implementation = "eager"
    assert tower_attn_implementations(config) == {
        "root": "sdpa_flex_sliding",
        "text_config": "sdpa_flex_sliding",
        "vision_config": "sdpa",
        "audio_config": "eager",
    }
    assert tower_attn_implementations(_e4b_config(audio=False, vision=False)) == {"root": None, "text_config": None}


def test_enable_attn_on_real_halo_when_it_imports():
    """Runs inside the Halo image only. Halo's functions are restored afterwards."""
    try:
        from halo.model_loading import checkpoint_coverage, model_preparation
        from halo.model_loading.parallel import whole_model
    except Exception:
        pytest.skip("Halo does not import here")
    originals = (model_preparation.auto_load_model, checkpoint_coverage.from_pretrained_verified)
    try:
        report = enable_gemma4_audio_eager_attn()
        assert report["changed"] and "halo.model_loading.parallel.whole_model.auto_load_model" in report["rebound"]
        assert whole_model.auto_load_model is model_preparation.auto_load_model
        assert enable_gemma4_audio_eager_attn()["changed"] is False
    finally:
        for wrapper, original in zip(
            (model_preparation.auto_load_model, checkpoint_coverage.from_pretrained_verified), originals
        ):
            for module in list(sys.modules.values()):
                for name, value in list(getattr(module, "__dict__", {}).items()):
                    if value is wrapper:
                        setattr(module, name, original)
