"""CPU-only: how the pinned vLLM image reads a two-grid decoder ``quantization_config``. Loads no weights.

    python h3_affine_vllm_preflight.py --config <file written by `h3_affine_23.py export-config`>

Without ``--config`` the payload comes from ``H3_AFFINE_PREFLIGHT_CONFIG``: a path, or the base64 of the gzipped
JSON (``export-config --base64``). Prints ``FACT key = value`` lines and the source of every function a verdict
rests on, and exits 1 unless each module resolves to one group with the grid the payload expects. The kernel a
layer gets is decided on CUDA, so it is reported as each candidate's own verdict, not asserted.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import importlib
import importlib.metadata as metadata
import inspect
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Optional

CONFIG_ENV = "H3_AFFINE_PREFLIGHT_CONFIG"
CT_PACKAGE = "vllm.model_executor.layers.quantization.compressed_tensors"
KERNEL_PACKAGE = "vllm.model_executor.kernels.linear"
MODEL_CLASS = "Gemma4ForConditionalGeneration"
GRID_FIELDS = ("num_bits", "symmetric", "group_size", "strategy")
SOURCE_LINES = 90

failures: list[str] = []


def fact(key: str, value: Any) -> None:
    print(f"FACT {key} = {value}", flush=True)


def section(name: str) -> None:
    print(f"\n=== {name} ===", flush=True)


def check(key: str, passed: bool, detail: Any = "") -> None:
    fact(f"check.{key}", f"{'PASS' if passed else 'FAIL'} {detail}".strip())
    if not passed:
        failures.append(key)


def attempt(key: str, action: Callable[[], Any]) -> Any:
    """``action()``, or ``None`` with the error printed as a fact: one missing symbol must not end the report."""
    try:
        return action()
    except Exception as error:  # noqa: BLE001 - every later section still has to print
        fact(f"error.{key}", f"{type(error).__name__}: {str(error)[:400]}")
        traceback.print_exc(limit=3)
        return None


def show(key: str, subject: Any) -> None:
    if subject is None:
        fact(f"source.{key}", "ABSENT")
        return

    def source() -> None:
        lines, first = inspect.getsourcelines(subject)
        fact(f"source.{key}", f"{inspect.getsourcefile(subject)}:{first}")
        for offset, line in enumerate(lines[:SOURCE_LINES]):
            print(f"  {first + offset:5d}| {line.rstrip()[:180]}")
        if len(lines) > SOURCE_LINES:
            print(f"  ... {len(lines) - SOURCE_LINES} more lines")

    attempt(f"source.{key}", source)


def read_payload(path: Optional[str]) -> dict[str, Any]:
    """The exported payload. Raises ``ValueError`` when neither ``--config`` nor ``CONFIG_ENV`` names one."""
    value = path or os.environ.get(CONFIG_ENV, "")
    if not value:
        raise ValueError(f"give --config or set {CONFIG_ENV}")
    # A base64 payload is longer than any file name: ``Path.is_file`` raises on it where it would say no.
    if path or len(value) < 256:
        return json.loads(Path(value).read_text(encoding="utf-8"))
    return json.loads(gzip.decompress(base64.b64decode(value)).decode("utf-8"))


def grid_of(args: Any) -> dict[str, Any]:
    """The grid fields of a ``QuantizationArgs`` as plain values (its enums print as their values)."""
    return {field: getattr(getattr(args, field), "value", getattr(args, field)) for field in GRID_FIELDS}


def own_claims(quantization: dict[str, Any], name: str, class_name: str) -> list[str]:
    """The groups whose targets claim ``name`` under compressed-tensors' rule: ``re:`` is a regex matched from the
    start of the name, anything else the exact name or the module's class."""
    claimed = []
    for group, body in quantization["config_groups"].items():
        for target in body["targets"]:
            hit = re.match(target[3:], name) if target.startswith("re:") else target in (name, class_name)
            if hit:
                claimed.append(group)
                break
    return claimed


def stand_in(class_name: str) -> Any:
    """A module vLLM's target matching sees as ``class_name``: it reads the class name, never the weights."""
    import torch  # noqa: PLC0415

    return type(class_name, (torch.nn.Module,), {})()


def report_versions() -> None:
    section("versions")
    for dist in ("vllm", "compressed-tensors", "torch", "transformers", "humming-kernels"):
        fact(f"version.{dist}", attempt(f"version.{dist}", lambda dist=dist: metadata.version(dist)))


def parse_with_compressed_tensors(quantization: dict[str, Any]) -> None:
    section("compressed_tensors.QuantizationConfig")

    def parse() -> bool:
        from compressed_tensors.quantization import QuantizationConfig  # noqa: PLC0415

        parsed = QuantizationConfig.model_validate(copy.deepcopy(quantization))
        fact("ct.format", parsed.format)
        fact("ct.quantization_status", getattr(parsed.quantization_status, "value", parsed.quantization_status))
        fact("ct.ignore_entries", len(parsed.ignore or []))
        for group, scheme in parsed.config_groups.items():
            fact(f"ct.{group}.targets", scheme.targets)
            fact(f"ct.{group}.weights", grid_of(scheme.weights))
            fact(f"ct.{group}.weights.type", getattr(scheme.weights.type, "value", scheme.weights.type))
            written = quantization["config_groups"][group]["weights"]
            check(
                f"ct.{group}.grid_survives_parsing",
                all(grid_of(scheme.weights)[field] == written[field] for field in GRID_FIELDS),
            )
        return True

    check("ct.parsed", attempt("ct.parse", parse) is True, "QuantizationConfig.model_validate")


def load_vllm_config(payload: dict[str, Any]) -> tuple[Any, Any]:
    """vLLM's ``CompressedTensorsConfig`` of the payload, with the model class's fused mapping and name mapper
    applied when the class can be imported without a GPU, and that mapper (or ``None``)."""
    section("vllm.CompressedTensorsConfig.from_config")
    module = attempt("vllm.import", lambda: importlib.import_module(f"{CT_PACKAGE}.compressed_tensors"))
    if module is None:
        check("vllm.from_config", False, "compressed_tensors module did not import")
        return None, None
    config = attempt(
        "vllm.from_config",
        lambda: module.CompressedTensorsConfig.from_config(copy.deepcopy(payload["quantization_config"])),
    )
    check("vllm.from_config", config is not None)
    if config is None:
        return None, None
    fact("vllm.quant_format", config.quant_format)
    fact("vllm.target_scheme_map.targets", list(config.target_scheme_map))
    fact("vllm.ignore_entries", len(config.ignore))
    for target, scheme in config.target_scheme_map.items():
        fact(f"vllm.target[{target}].weights", grid_of(scheme["weights"]))
        fact(f"vllm.target[{target}].format", scheme.get("format"))

    def model_class() -> Any:
        from vllm.model_executor.models.registry import ModelRegistry  # noqa: PLC0415

        return ModelRegistry.models[MODEL_CLASS].load_model_cls()

    model = attempt("vllm.model_class", model_class)
    mapping = getattr(model, "packed_modules_mapping", None)
    fact("vllm.model_class", getattr(model, "__name__", None))
    fact("vllm.model.packed_modules_mapping", mapping)
    fact("payload.packed_modules_mapping", payload["packed_modules_mapping"])
    if mapping is not None:
        fused = {served: members for served, members in mapping.items() if served in payload["packed_modules_mapping"]}
        check("vllm.fused_members_as_assumed", fused == payload["packed_modules_mapping"], fused)
    config.packed_modules_mapping = dict(mapping or payload["packed_modules_mapping"])
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    fact("vllm.model.hf_to_vllm_mapper", mapper)
    if mapper is not None and attempt("vllm.apply_vllm_mapper", lambda: config.apply_vllm_mapper(mapper) or True):
        fact("vllm.ignore_entries_after_mapping", len(config.ignore))
        fact("vllm.ignore_sample_after_mapping", config.ignore[:3])
    else:
        mapper = None
    for name in ("get_scheme", "get_scheme_dict", "_get_scheme_from_parts", "_is_wNa16_group_channel"):
        show(f"CompressedTensorsConfig.{name}", getattr(module.CompressedTensorsConfig, name, None))
    return config, mapper


def served_names(members: list[str], label: str, mapper: Any) -> dict[str, list[str]]:
    """Per naming (the checkpoint's, and vLLM's when the mapper is known): the members' names and, last, the name
    of the module vLLM serves them as."""
    namings = {"hf": list(members)}
    if mapper is not None:
        mapped = attempt("mapper._map_name", lambda: [mapper._map_name(f"{path}.weight") for path in members])
        if mapped and all(mapped):
            namings["vllm"] = [name.removesuffix(".weight") for name in mapped]
    return {
        naming: [*names, names[0].rsplit(".", 1)[0] + f".{label}" if len(names) > 1 else names[0]]
        for naming, names in namings.items()
    }


def probe_scheme(config: Any, utils: Any, probe: dict[str, Any], names: list[str], key: str) -> Optional[dict]:
    """Resolve one served module under one naming and check it against what the payload expects: every member
    and the served module itself must reach the same single target, unignored, on the expected grid."""
    expected = probe["expected"]
    targets = list(config.target_scheme_map)
    *members, served = names
    fact(f"{key}.served_name", served)
    unfused = stand_in("Linear" if "kernel" in expected else probe["vllm_class"])
    matched = set()
    for name in members:
        target = attempt(
            f"{key}.member_target",
            lambda name=name: utils.find_matched_target(
                layer_name=name, module=unfused, targets=targets, fused_mapping=config.packed_modules_mapping
            ),
        )
        fact(f"{key}.member[{name.rsplit('.', 1)[-1]}].target", target)
        matched.add(target)
    check(f"{key}.members_reach_one_target", len(matched) == 1 and None not in matched, sorted(map(str, matched)))
    layer = stand_in(probe["vllm_class"])
    ignored = attempt(
        f"{key}.should_ignore_layer",
        lambda: utils.should_ignore_layer(served, ignore=config.ignore, fused_mapping=config.packed_modules_mapping),
    )
    check(f"{key}.not_ignored", ignored is False, f"should_ignore_layer={ignored}")
    target = attempt(
        f"{key}.served_target",
        lambda: utils.find_matched_target(
            layer_name=served, module=layer, targets=targets, fused_mapping=config.packed_modules_mapping
        ),
    )
    fact(f"{key}.served_target", target)
    check(f"{key}.served_target_is_the_members'", {target} == matched, target)
    scheme_dict = attempt(f"{key}.get_scheme_dict", lambda: config.get_scheme_dict(layer, layer_name=served))
    weights = (scheme_dict or {}).get("weights")
    if weights is None:
        check(f"{key}.grid", False, "no weights scheme resolved")
        return None
    grid = grid_of(weights)
    fact(f"{key}.weights", grid)
    check(f"{key}.grid", all(grid[field] == expected[field] for field in GRID_FIELDS), f"expected {expected}")
    return scheme_dict


def probe_linear_method(config: Any, scheme_dict: dict[str, Any], probe: dict[str, Any], key: str) -> None:
    """The scheme class vLLM builds for a linear and, per CUDA kernel in its order, whether it says it can
    implement the layer: that verdict needs CUDA for some kernels, so it is printed and not checked."""
    import torch  # noqa: PLC0415

    def build_scheme() -> Any:
        accepted = inspect.signature(config._get_scheme_from_parts).parameters
        offered = {
            "weight_quant": scheme_dict.get("weights"), "input_quant": scheme_dict.get("input_activations"),
            "output_quant": scheme_dict.get("output_activations"), "format": scheme_dict.get("format"),
            "layer_name": key,
        }  # fmt: skip
        return config._get_scheme_from_parts(**{name: value for name, value in offered.items() if name in accepted})

    scheme = attempt(f"{key}.scheme", build_scheme)
    if scheme is None:
        check(f"{key}.scheme_built", False, "_get_scheme_from_parts raised: read its source above")
        return
    fact(f"{key}.scheme_class", type(scheme).__name__)
    for name in ("num_bits", "quant_type", "symmetric", "group_size", "strategy", "pack_factor"):
        fact(f"{key}.scheme.{name}", getattr(scheme, name, "<absent>"))
    expected = probe["expected"]
    check(
        f"{key}.scheme_built",
        getattr(scheme, "symmetric", None) == expected["symmetric"]
        and getattr(scheme, "group_size", None) == expected["group_size"]
        and getattr(getattr(scheme, "quant_type", None), "size_bits", None) == expected["num_bits"],
        type(scheme).__name__,
    )

    def kernels() -> None:
        from vllm.platforms.interface import PlatformEnum  # noqa: PLC0415

        linear = importlib.import_module(KERNEL_PACKAGE)
        layer_config = linear.MPLinearLayerConfig(
            full_weight_shape=(probe["in_features"], probe["out_features"]),
            partition_weight_shape=(probe["in_features"], probe["out_features"]),
            weight_type=scheme.quant_type, act_type=torch.bfloat16, group_size=scheme.group_size,
            zero_points=not scheme.symmetric,
        )  # fmt: skip
        fact(f"{key}.mp_linear_layer_config", layer_config)
        order = linear._POSSIBLE_KERNELS[PlatformEnum.CUDA]
        fact(f"{key}.cuda_kernel_order", [kernel.__name__ for kernel in order])
        for kernel in order:
            verdict = attempt(
                f"{key}.can_implement.{kernel.__name__}", lambda kernel=kernel: kernel.can_implement(layer_config)
            )
            fact(f"{key}.can_implement.{kernel.__name__}", f"{verdict} min_capability={kernel.get_min_capability()}")
        fact(f"{key}.expected_kernel", expected["kernel"])

    attempt(f"{key}.kernels", kernels)


def probe_embedding_method(config: Any, scheme_dict: dict[str, Any], probe: dict[str, Any], key: str) -> None:
    weights = scheme_dict["weights"]
    supported = attempt(f"{key}.wna16", lambda: config._is_wNa16_group_channel(weights, None))
    kind = getattr(weights.type, "value", weights.type)
    fact(f"{key}.is_wNa16_group_channel", supported)
    fact(f"{key}.weights.type", kind)
    check(f"{key}.embedding_method", bool(supported) and kind == "int", probe["expected"]["method"])


def report_coverage(payload: dict[str, Any], config: Any, utils: Any) -> None:
    """Every decoder linear of the checkpoint must be claimed by exactly one group and not be ignored."""
    section("coverage of the decoder linears")
    quantization = payload["quantization_config"]
    paths = payload["decoder_paths"]
    counts: dict[str, int] = {}
    bad = []
    for path in paths:
        claimed = own_claims(quantization, path, "Linear")
        if len(claimed) != 1 or path in quantization["ignore"]:
            bad.append(path)
        for group in claimed:
            counts[group] = counts.get(group, 0) + 1
    fact("coverage.decoder_linears", len(paths))
    fact("coverage.linears_per_group", counts)
    check("coverage.each_linear_in_one_group", not bad, bad[:5])
    if config is None or utils is None:
        return

    def through_vllm() -> dict[str, int]:
        linear, reached = stand_in("Linear"), {}
        for path in paths:
            if utils.should_ignore_layer(path, ignore=config.ignore, fused_mapping=config.packed_modules_mapping):
                reached["<ignored>"] = reached.get("<ignored>", 0) + 1
                continue
            target = utils.find_matched_target(
                layer_name=path, module=linear, targets=list(config.target_scheme_map),
                fused_mapping=config.packed_modules_mapping,
            )  # fmt: skip
            reached[target] = reached.get(target, 0) + 1
        return reached

    reached = attempt("coverage.vllm", through_vllm)
    fact("coverage.vllm.linears_per_target", reached)
    clean = bool(reached) and "<ignored>" not in reached and None not in reached
    check("coverage.vllm.none_ignored_or_unmatched", clean)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    payload = read_payload(parser.parse_args(argv).config)
    fact("payload.target", payload["target"])
    fact("payload.expected_kernel_histogram", payload["expected_kernel_histogram"])
    report_versions()
    parse_with_compressed_tensors(payload["quantization_config"])
    config, mapper = load_vllm_config(payload)
    utils = attempt("vllm.utils", lambda: importlib.import_module(f"{CT_PACKAGE}.utils"))
    section("target matching: sources")
    for name in ("find_matched_target", "_find_first_match", "_match_fused_layer", "should_ignore_layer"):
        show(name, getattr(utils, name, None))
    section("kernel selection: sources")
    linear = attempt("vllm.kernels", lambda: importlib.import_module(KERNEL_PACKAGE))
    for name in ("choose_mp_linear_kernel", "_resolve_backend_kernels", "prioritize_humming"):
        show(name, getattr(linear, name, None))
    for name in ("HummingLinearKernel", "MarlinLinearKernel"):
        show(f"{name}.can_implement", getattr(getattr(linear, name, None), "can_implement", None))
    for probe in payload["probes"]:
        label = probe["label"]
        section(f"probe {label}")
        for group in own_claims(payload["quantization_config"], probe["members"][0], "Linear"):
            fact(f"probe.{label}.group_by_own_matching", group)
        claims = {path: own_claims(payload["quantization_config"], path, "Linear") for path in probe["members"]}
        check(
            f"probe.{label}.one_group_by_own_matching",
            all(groups == probe["expected"]["groups"] for groups in claims.values()),
            f"expected {probe['expected']['groups']}, got {sorted(map(str, claims.values()))}",
        )
        if config is None or utils is None:
            check(f"probe.{label}.resolved_by_vllm", False, "vLLM's config did not load")
            continue
        for naming, names in served_names(probe["members"], label, mapper).items():
            key = f"probe.{label}.{naming}"
            scheme_dict = probe_scheme(config, utils, probe, names, key)
            if scheme_dict is None:
                continue
            if "kernel" in probe["expected"]:
                probe_linear_method(config, scheme_dict, probe, key)
            else:
                probe_embedding_method(config, scheme_dict, probe, key)
    report_coverage(payload, config, utils)
    section("verdict")
    fact("preflight.failed_checks", failures)
    fact("preflight.passed", not failures)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
