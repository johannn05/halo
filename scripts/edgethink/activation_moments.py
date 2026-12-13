"""Mean squared input of every decoder linear on token rows: the channel weights of the ``act`` calibration.

    python3 scripts/edgethink/activation_moments.py --model <stock> --rows calibration_rows.jsonl --out /tmp/moments

Runs the BF16 model in ``--model`` over the rows of ``calibration_rows.py`` one at a time, with a forward pre-hook
on each of the 258 decoder linears, and writes ``a_i = E[x_i^2]`` per input channel over every token position
(``activation_moments.safetensors``, with ``moments_report.json``). A diagnostic: nothing here trains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import torch
import transformers
from safetensors.torch import save_file
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: E402
from quantization.mixed_precision import DIAGNOSTIC_GROUP_SIZES, MOMENT_SUFFIX, module_kind  # noqa: E402
from quantization.ste import TARGET_MODULES  # noqa: E402

DEFAULT_MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
MOMENTS_NAME = "activation_moments.safetensors"
TEXT_ATTENTION = "sdpa"


def collect_second_moments(
    model: nn.Module, target_paths: Sequence[str], batches: Iterable[Any], forward: Callable[[Any], Any]
) -> tuple[dict[str, Tensor], int]:
    """The mean squared input of each channel of each module of ``target_paths`` (float64), and the positions.

    ``forward`` is called on every batch under ``no_grad`` with a forward pre-hook on each module; a position is
    one vector along the input's last dimension, so a batch must hold no padding. The hooks are removed before
    returning. Raises ``ValueError`` for a path the model lacks, when no module saw a position and when the
    modules did not all see the same number of them.
    """
    sums: dict[str, Tensor] = {}
    positions = {path: 0 for path in target_paths}

    def hook_for(path: str) -> Callable[[nn.Module, tuple[Any, ...]], None]:
        def hook(_: nn.Module, arguments: tuple[Any, ...]) -> None:
            inputs = arguments[0].detach()
            squares = inputs.to(torch.float32).square().reshape(-1, inputs.shape[-1]).sum(dim=0, dtype=torch.float64)
            sums[path] = sums[path] + squares if path in sums else squares
            positions[path] += inputs.numel() // inputs.shape[-1]

        return hook

    handles = []
    try:
        for path in target_paths:
            try:
                module = model.get_submodule(path)
            except AttributeError as error:
                raise ValueError(f"the model has no module {path}") from error
            handles.append(module.register_forward_pre_hook(hook_for(path)))
        with torch.no_grad():
            for batch in batches:
                forward(batch)
    finally:
        for handle in handles:
            handle.remove()
    count = max(positions.values(), default=0)
    if count == 0:
        raise ValueError("no module saw a position: there is nothing to average")
    uneven = {path: seen for path, seen in positions.items() if seen != count}
    if uneven:
        raise ValueError(
            f"{len(uneven)} modules saw fewer than the {count} positions of the others, e.g. "
            f"{dict(list(uneven.items())[:3])}"
        )
    return {path: (sums[path] / count).cpu() for path in target_paths}, count


def participation(moments: Tensor, group_size: int) -> float:
    """The mean over groups of ``(sum a)^2 / (n * sum a^2)``: 1 when a group's channels weigh the same, ``1 / n``
    when one channel holds all the weight. A group of zeros counts as 1."""
    grouped = moments.to(torch.float64).unflatten(0, (-1, group_size))
    total, squares = grouped.sum(dim=-1), grouped.square().sum(dim=-1)
    ratio = torch.where(squares > 0, total.square() / (group_size * squares.clamp_min(1e-300)), 1.0)
    return float(ratio.mean())


def describe_moments(moments: Mapping[str, Tensor]) -> dict[str, Any]:
    """Per module kind: channels, channels never active, the spread of the moments and how even groups are."""
    by_kind: dict[str, list[Tensor]] = {}
    for path, values in moments.items():
        by_kind.setdefault(module_kind(path), []).append(values.to(torch.float64))
    described = {}
    for kind in TARGET_MODULES:
        layers = by_kind.get(kind, [])
        if not layers:
            continue
        medians = [float(layer.median()) for layer in layers]
        described[kind] = {
            "layers": len(layers),
            "channels_per_layer": sorted({layer.numel() for layer in layers}),
            "channels_never_active": sum(int((layer == 0).sum()) for layer in layers),
            "mean_of_layer_medians": sum(medians) / len(medians),
            "mean_of_layer_max_over_median": sum(
                float(layer.max()) / median if median else float("inf") for layer, median in zip(layers, medians)
            ) / len(layers),
            "mean_participation_by_group_size": {
                str(size): sum(participation(layer, size) for layer in layers) / len(layers)
                for size in sorted(DIAGNOSTIC_GROUP_SIZES)
                if all(layer.numel() % size == 0 for layer in layers)
            },
        }
    return described


def save_moments(moments: Mapping[str, Tensor], out: Path, description: Mapping[str, Any]) -> dict[str, Any]:
    """Write the moments as float32 to ``out/activation_moments.safetensors`` and read the file's digest back."""
    out.mkdir(parents=True, exist_ok=True)
    file = out / MOMENTS_NAME
    tensors = {f"{path}{MOMENT_SUFFIX}": values.to(torch.float32) for path, values in moments.items()}
    if any(not bool(torch.isfinite(values).all()) or bool((values < 0).any()) for values in tensors.values()):
        raise ValueError("a moment is negative or not finite")
    save_file(tensors, str(file), metadata={"description": json.dumps(description, sort_keys=True)})
    return {"file": file.name, "bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def collect(model_path: str, rows_path: Path, out: Path, module_manifest: Path, device: str) -> dict[str, Any]:
    """Load the model in BF16, read every row alone, and write the moments with a report of them."""
    started = time.monotonic()
    with open(rows_path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    modules = json.loads(module_manifest.read_text(encoding="utf-8"))["modules"]
    targets = [module["path"] for module in modules if module.get("quantized")]
    config = transformers.AutoConfig.from_pretrained(model_path)
    attention = gemma4_attn_implementation(config, TEXT_ATTENTION)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, attn_implementation=attention, dtype=torch.bfloat16
    )
    model.to(device).eval()
    loaded = time.monotonic()

    def forward(row: Mapping[str, Any]) -> None:
        ids = torch.tensor([list(row["input_ids"])], dtype=torch.int64, device=device)
        model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)

    moments, positions = collect_second_moments(model, targets, rows, forward)
    tokens = sum(len(row["input_ids"]) for row in rows)
    if positions != tokens:
        raise ValueError(f"the hooks saw {positions} positions, the rows hold {tokens} tokens")
    description = {
        "what": "E[x_i^2] of the input of each decoder linear, over every token position of the rows",
        "model": model_path,
        "rows": len(rows),
        "positions": positions,
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
    }
    report = {
        **description,
        **save_moments(moments, out, description),
        "layers": len(moments),
        "by_kind": describe_moments(moments),
        "attn_implementation": attention,
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "load_seconds": round(loaded - started, 1),
        "forward_seconds": round(time.monotonic() - loaded, 1),
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device != "cpu" else None,
    }
    (out / "moments_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="directory of the BF16 model")
    parser.add_argument("--rows", type=Path, required=True, help="JSONL of rows with input_ids")
    parser.add_argument("--out", type=Path, required=True, help="a directory")
    parser.add_argument("--module-manifest", type=Path, default=DEFAULT_MODULE_MANIFEST)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    args = parser.parse_args(argv)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    report = collect(args.model, args.rows, args.out, args.module_manifest, device)
    print(json.dumps({key: value for key, value in report.items() if key != "by_kind"}, indent=2))
    print(json.dumps({"by_kind": report["by_kind"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
