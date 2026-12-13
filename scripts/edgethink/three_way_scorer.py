"""Three sets of weights on the same token prefixes: exact full-vocabulary divergences at every scored position.

    python3 scripts/edgethink/three_way_scorer.py --teacher <stock> --master <master weights> \
        --student <snapped checkpoint> --rows rows.jsonl --out /tmp/three_way

``pT`` is the BF16 teacher, ``pM`` the unsnapped master weights of a run and ``pQ`` the same weights snapped to the
active grid. A row of ``--rows`` holds ``input_ids`` and the spans of it that are scored: position ``t`` of a span
is the prediction of ``input_ids[t]`` from everything before it; ``--requests`` with ``--completions`` scores
every token a server sampled after each request's ``prompt_ids`` instead. One model is held at a time; it reads
each row once and leaves the hidden state of every scored position. The three next-token distributions come from the
native output path of ``objectives.chunked_lm`` (each model's own LM head, the soft cap in the model's dtype, a
float32 ``log_softmax`` over the whole vocabulary), a few hundred positions at a time. No top-k cut enters a
divergence, and every divergence is in nats.

Writes ``positions.pt`` (the fields of :data:`FLOAT_FIELDS` and :data:`INT_FIELDS` per scored position, with its
row, its index among the row's scored positions and its token) and ``scorer_report.json`` (the snap check, each
model's forward check, memory and timings). A diagnostic: nothing here trains or changes a grid.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
import transformers
from safetensors import safe_open
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402
from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: E402
from objectives.chunked_lm import apply_logit_softcapping, project_hidden_to_logits  # noqa: E402
from quantization.ste import snap_weight  # noqa: E402

DEFAULT_MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
SUPPORT_SIZES = (16, 32)  # K of the support-overlap masses; 16 is the primary one
CHUNK_POSITIONS = 256  # scored positions whose three full-vocabulary distributions are held at once
FORWARD_CHECK_TOKENS = 512  # tokens of the first row on which the native path is compared with the model's own
FORWARD_CHECK_MAX_MEAN_DIFFERENCE = 0.05  # logits; a missing or doubled soft cap or norm is far above it
TEXT_ATTENTION = "sdpa"
FLOAT_FIELDS = (
    "kl_teacher_master", "js_master_student", "kl_teacher_student", "js_teacher_student",
    "entropy_teacher", "entropy_master", "entropy_student",
    *(f"{model}_mass_top{size}" for size in SUPPORT_SIZES for model in ("teacher", "master", "student")),
    "logp_teacher_token", "logp_master_token", "logp_student_token", "logp_master_alt", "logp_student_alt",
)  # fmt: skip
INT_FIELDS = ("argmax_teacher", "argmax_master", "argmax_student", "rank_teacher_token", "rank_student_token")
MODELS = ("teacher", "master", "student")


def lowest_index_argmax(values: Tensor) -> Tensor:
    """The index of each row's largest entry, the lowest index among equal ones."""
    largest = values.amax(dim=-1, keepdim=True)
    indices = torch.arange(values.shape[-1], device=values.device).expand_as(values)
    return torch.where(values == largest, indices, values.shape[-1]).amin(dim=-1)


def top_k_mask(values: Tensor, k: int) -> Tensor:
    """A boolean mask of each row's ``k`` largest entries; among entries equal to the k-th, the lowest indices.

    Raises ``ValueError`` when ``k`` is not in ``[1, width]``.
    """
    if not 1 <= k <= values.shape[-1]:
        raise ValueError(f"k must lie in [1, {values.shape[-1]}], got {k}")
    kth = values.topk(k, dim=-1).values[..., -1:]
    above, equal = values > kth, values == kth
    room = k - above.sum(dim=-1, keepdim=True)
    return above | (equal & (equal.cumsum(dim=-1, dtype=torch.int32) <= room))


def _kl(p: Tensor, log_p: Tensor, log_q: Tensor) -> Tensor:
    return (p * (log_p - log_q)).sum(dim=-1, dtype=torch.float64).clamp_min(0.0)


def _js(p: Tensor, log_p: Tensor, q: Tensor, log_q: Tensor) -> Tensor:
    log_mixture = torch.logaddexp(log_p, log_q) - math.log(2.0)
    return 0.5 * (_kl(p, log_p, log_mixture) + _kl(q, log_q, log_mixture))


def position_statistics(teacher: Tensor, master: Tensor, student: Tensor, tokens: Tensor) -> dict[str, Tensor]:
    """The fields of one block of positions from three ``[positions, vocab]`` logit tensors and the true tokens.

    Probabilities are a float32 ``log_softmax`` of the logits over the whole vocabulary. ``kl_a_b`` is
    ``KL(p_a || p_b)``, ``js_a_b`` the Jensen-Shannon divergence (at most ``ln 2``), both in nats and summed in
    float64. ``<model>_mass_topK`` is the model's probability, not renormalized, on the student's ``K`` most
    likely tokens (:func:`top_k_mask`). ``alt`` is the master's most likely token; a ``rank`` counts the tokens a
    model holds strictly more likely than the true one. Raises ``ValueError`` on a logit that is not finite.
    """
    log_p, p = {}, {}
    for name, logits in zip(MODELS, (teacher, master, student)):
        if not bool(torch.isfinite(logits).all()):
            raise ValueError(f"the {name} logits hold a value that is not finite")
        log_p[name] = torch.log_softmax(logits.to(torch.float32), dim=-1)
        p[name] = log_p[name].exp()
    tokens = tokens.to(torch.int64).unsqueeze(-1)
    out: dict[str, Tensor] = {
        "kl_teacher_master": _kl(p["teacher"], log_p["teacher"], log_p["master"]),
        "js_master_student": _js(p["master"], log_p["master"], p["student"], log_p["student"]),
        "kl_teacher_student": _kl(p["teacher"], log_p["teacher"], log_p["student"]),
        "js_teacher_student": _js(p["teacher"], log_p["teacher"], p["student"], log_p["student"]),
    }
    for name in MODELS:
        out[f"entropy_{name}"] = -(p[name] * log_p[name]).sum(dim=-1, dtype=torch.float64)
        out[f"argmax_{name}"] = lowest_index_argmax(log_p[name])
        out[f"logp_{name}_token"] = log_p[name].gather(-1, tokens).squeeze(-1)
    for size in SUPPORT_SIZES:
        support = top_k_mask(log_p["student"], size)
        for name in MODELS:
            out[f"{name}_mass_top{size}"] = torch.where(support, p[name], 0.0).sum(dim=-1, dtype=torch.float64)
    alt = out["argmax_master"].unsqueeze(-1)
    out["logp_master_alt"] = log_p["master"].gather(-1, alt).squeeze(-1)
    out["logp_student_alt"] = log_p["student"].gather(-1, alt).squeeze(-1)
    for name in ("teacher", "student"):
        out[f"rank_{name}_token"] = (log_p[name] > log_p[name].gather(-1, tokens)).sum(dim=-1)
    return {
        **{key: out[key].to(torch.float32) for key in FLOAT_FIELDS},
        **{key: out[key].to(torch.int32) for key in INT_FIELDS},
    }


@dataclass
class ModelTrace:
    """What one model leaves behind: the hidden state of every scored position of every row, and its output path."""

    name: str
    hidden: list[Tensor]
    head: nn.Module
    softcap: Optional[float]
    notes: dict[str, Any] = field(default_factory=dict)


def validate_row(row: Mapping[str, Any]) -> Tensor:
    """The scored positions of a row, ascending. Raises ``ValueError`` on a span outside ``[1, len(input_ids)]``,
    an empty or overlapping span, and a row that scores nothing."""
    length, positions, last = len(row["input_ids"]), [], 1
    for start, end in row["spans"]:
        if not last <= start < end <= length:
            raise ValueError(f"row {row['id']}: span [{start}, {end}) does not fit after {last} in {length} tokens")
        positions.extend(range(start, end))
        last = end
    if not positions:
        raise ValueError(f"row {row['id']} scores no position")
    return torch.tensor(positions, dtype=torch.int64)


def scored_hidden(backbone: Any, input_ids: Sequence[int], positions: Tensor, device: str) -> Tensor:
    """``[len(positions), width]``: the backbone's last hidden state before each scored position.

    The row is read alone and without its tokens after the last scored one, so nothing is padded.
    """
    ids = torch.tensor([list(input_ids[: int(positions[-1])])], dtype=torch.int64, device=device)
    hidden = backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
    return hidden[0, positions.to(device) - 1]


def score_traces(
    traces: Sequence[ModelTrace], tokens: Sequence[Tensor], *, chunk: int = CHUNK_POSITIONS
) -> dict[str, Tensor]:
    """The fields of every scored position, rows concatenated, from the three traces (teacher, master, student).

    ``tokens[row]`` are the true tokens of the row's scored positions. Adds ``row`` and ``position`` (the index
    among the row's scored positions). Raises ``ValueError`` unless the traces are the three models in order with
    one hidden tensor per row.
    """
    if [trace.name for trace in traces] != list(MODELS):
        raise ValueError(f"traces must be {MODELS} in this order, got {[trace.name for trace in traces]}")
    if any(len(trace.hidden) != len(tokens) for trace in traces):
        raise ValueError("every trace needs one hidden tensor per row")
    parts: list[dict[str, Tensor]] = []
    with torch.inference_mode():
        for row, row_tokens in enumerate(tokens):
            for start in range(0, len(row_tokens), chunk):
                block = slice(start, start + chunk)
                logits = [
                    project_hidden_to_logits(trace.hidden[row][block], trace.head, None, trace.softcap)
                    for trace in traces
                ]
                part = position_statistics(*logits, row_tokens[block].to(logits[0].device))
                count = len(part["argmax_teacher"])
                part["row"] = torch.full((count,), row, dtype=torch.int32)
                part["position"] = torch.arange(start, start + count, dtype=torch.int32)
                part["token"] = row_tokens[block].to(torch.int32)
                parts.append({key: value.cpu() for key, value in part.items()})
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


def forward_check(model: Any, backbone: Any, head: nn.Module, softcap: Optional[float], ids: Tensor) -> dict[str, Any]:
    """How the native output path compares with the model's own ``logits`` on one prefix.

    Raises ``RuntimeError`` when the output of this path (the head, then the soft cap when the model has one) is
    not within ``FORWARD_CHECK_MAX_MEAN_DIFFERENCE`` of them on average: either the hidden states are not what
    the head reads, or the model's own logits are uncapped and every divergence here would describe another
    distribution than the one it samples from.
    """
    own = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0].to(torch.float32)
    hidden = backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0]
    uncapped = head(hidden)
    differences = {
        "soft_capped": float((apply_logit_softcapping(uncapped, softcap).to(torch.float32) - own).abs().mean()),
        "uncapped": float((uncapped.to(torch.float32) - own).abs().mean()),
    }
    closest = "uncapped" if softcap is None else min(differences, key=differences.get)
    scored = "uncapped" if softcap is None else "soft_capped"
    if differences[scored] > FORWARD_CHECK_MAX_MEAN_DIFFERENCE:
        raise RuntimeError(
            f"the {scored} head output on the backbone's hidden states is not the model's own logits: mean "
            f"absolute differences {differences}"
        )
    return {
        "tokens": int(ids.shape[1]),
        "mean_absolute_difference_from_the_models_own_logits": differences,
        "the_models_own_logits_are": closest,
    }


def trace_model(name: str, path: str, rows: Sequence[Mapping[str, Any]], positions: Sequence[Tensor], device: str):
    """Load the checkpoint at ``path`` in BF16, read every row, and return its :class:`ModelTrace`."""
    started = time.monotonic()
    config = transformers.AutoConfig.from_pretrained(path)
    attention = gemma4_attn_implementation(config, TEXT_ATTENTION)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, attn_implementation=attention, dtype=torch.bfloat16
    )
    model.to(device).eval()
    loaded = time.monotonic()
    backbone, head = model.model, model.get_output_embeddings()
    softcap = getattr(getattr(config, "text_config", config), "final_logit_softcapping", None)
    with torch.inference_mode():
        first = torch.tensor([list(rows[0]["input_ids"][:FORWARD_CHECK_TOKENS])], dtype=torch.int64, device=device)
        check = forward_check(model, backbone, head, softcap, first)
        hidden = [scored_hidden(backbone, row["input_ids"], spans, device) for row, spans in zip(rows, positions)]
    trace = ModelTrace(name, hidden, copy.deepcopy(head), softcap)
    trace.notes = {
        "path": path,
        "model_class": type(model).__name__,
        "backbone_class": type(backbone).__name__,
        "attn_implementation": attention,
        "final_logit_softcapping": softcap,
        "forward_check": check,
        "load_seconds": round(loaded - started, 1),
        "forward_seconds": round(time.monotonic() - loaded, 1),
    }
    return trace


def verify_snapped_files(
    master: Path, student: Path, target_keys: Sequence[str], *, bits: int, group_size: int, device: str = "cpu",
    teacher: Optional[Path] = None,
) -> dict[str, Any]:
    """Check the student's weight files against the master's, tensor by tensor.

    Each tensor of ``target_keys`` must be ``quantization.ste.snap_weight`` of the master's, bit for bit; every
    other tensor must be the master's. Returns the counts and a SHA-256 of the student's target tensors (names and
    bytes, in name order). With ``teacher``, also counts the master tensors that are the teacher's. Raises
    ``ValueError`` on a missing target, a file the student lacks and any tensor that differs from what it must be.
    """
    wanted, seen, wrong = set(target_keys), set(), []
    others = same_as_teacher = targets_same_as_teacher = 0
    digests: dict[str, bytes] = {}
    stock: dict[str, Any] = {}
    for file in sorted(Path(teacher).glob("*.safetensors")) if teacher else []:
        handle = safe_open(str(file), framework="pt")
        stock.update({key: handle for key in handle.keys()})
    files = sorted(Path(master).glob("*.safetensors"))
    if not files:
        raise ValueError(f"{master} holds no .safetensors file")
    for file in files:
        if not (Path(student) / file.name).exists():
            raise ValueError(f"{student} has no {file.name}")
        with safe_open(str(file), framework="pt") as source, safe_open(
            str(Path(student) / file.name), framework="pt"
        ) as snapped:
            if sorted(source.keys()) != sorted(snapped.keys()):
                raise ValueError(f"{file.name}: the student does not hold the master's tensors")
            for key in sorted(source.keys()):
                original, written = source.get_tensor(key).to(device), snapped.get_tensor(key).to(device)
                if key in wanted:
                    seen.add(key)
                    expected = snap_weight(original, bits, group_size).snapped_weight
                    raw = written.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                    digests[key] = hashlib.sha256(raw).digest()
                else:
                    others, expected = others + 1, original
                if expected.dtype != written.dtype or not torch.equal(expected, written):
                    wrong.append(key)
                if key in stock:
                    same = torch.equal(stock[key].get_tensor(key).to(device), original)
                    same_as_teacher += int(same and key not in wanted)
                    targets_same_as_teacher += int(same and key in wanted)
    missing = sorted(wanted - seen)
    if missing:
        raise ValueError(f"{len(missing)} decoder linears are in no weight file of {master}, e.g. {missing[0]}")
    if wrong:
        raise ValueError(f"{len(wrong)} tensors of {student} are not what the snap of {master} gives, e.g. {wrong[0]}")
    digest = hashlib.sha256()
    for key in sorted(digests):
        digest.update(key.encode("utf-8") + digests[key])
    report = {
        "decoder_linears_equal_to_snap_weight_of_the_master": len(seen),
        "other_tensors_identical_to_the_master": others,
        "bits": bits,
        "group_size": group_size,
        "student_decoder_linear_sha256": digest.hexdigest(),
    }
    if teacher:
        report["other_master_tensors_identical_to_the_teacher"] = same_as_teacher
        report["master_decoder_linears_identical_to_the_teacher"] = targets_same_as_teacher
    return report


def read_rows(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completion_rows(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]], *, set_name: str
) -> list[dict[str, Any]]:
    """One row per request: its prompt followed by the tokens the server sampled, every sampled token scored.

    A request carries ``prompt_ids``; its completion is the record of the same ``id``. Raises ``ValueError`` on a
    missing, failed or empty completion and on one whose server counted another prompt length.
    """
    by_id = {completion["id"]: completion for completion in completions}
    rows = []
    for request in requests:
        completion = by_id.get(request["id"])
        if completion is None or "error" in completion or not completion.get("token_ids"):
            raise ValueError(f"request {request['id']} has no usable completion")
        prompt = [int(token) for token in request["prompt_ids"]]
        if completion.get("prompt_tokens") != len(prompt):
            found = completion.get("prompt_tokens")
            raise ValueError(f"request {request['id']}: the server read {found} prompt tokens, not {len(prompt)}")
        sampled = [int(token) for token in completion["token_ids"]]
        rows.append(
            {
                "id": request["id"],
                "set": set_name,
                "group": "completion",
                "input_ids": prompt + sampled,
                "spans": [[len(prompt), len(prompt) + len(sampled)]],
            }
        )
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", required=True, help="directory of the BF16 teacher")
    parser.add_argument("--master", required=True, help="directory of the run's BF16 master weights")
    parser.add_argument("--student", required=True, help="directory of the same weights snapped to the active grid")
    parser.add_argument("--rows", type=Path, default=None, help="JSONL of id, input_ids and spans")
    parser.add_argument("--requests", type=Path, default=None, help="in place of --rows: JSONL with prompt_ids")
    parser.add_argument("--completions", type=Path, default=None, help="with --requests: the sampled completions")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=CHUNK_POSITIONS)
    parser.add_argument("--module-manifest", type=Path, default=DEFAULT_MODULE_MANIFEST)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    args = parser.parse_args(argv)
    if (args.rows is None) == (args.requests is None) or (args.requests is None) != (args.completions is None):
        parser.error("give --rows, or --requests with --completions")
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rows is not None:
        rows = read_rows(args.rows)
    else:
        rows = completion_rows(read_rows(args.requests), read_rows(args.completions), set_name="completions")
    positions = [validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    modules = json.loads(args.module_manifest.read_text(encoding="utf-8"))["modules"]
    targets = [f"{module['path']}.weight" for module in modules if module.get("quantized")]
    report: dict[str, Any] = {
        "rows": len(rows),
        "scored_positions": int(sum(len(spans) for spans in positions)),
        "chunk_positions": args.chunk,
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "units": "nats",
    }
    report["snap_check"] = verify_snapped_files(
        Path(args.master), Path(args.student), targets, bits=common.QUANTIZER["bits"],
        group_size=common.QUANTIZER["group_size"], device=device, teacher=Path(args.teacher),
    )  # fmt: skip
    print(json.dumps({"snap_check": report["snap_check"]}, indent=2), flush=True)
    traces = []
    for name, path in zip(MODELS, (args.teacher, args.master, args.student)):
        traces.append(trace_model(name, path, rows, positions, device))
        print(json.dumps({name: traces[-1].notes}, indent=2, default=str), flush=True)
        if device != "cpu":
            torch.cuda.empty_cache()
    scoring = time.monotonic()
    fields = score_traces(traces, tokens, chunk=args.chunk)
    torch.save(fields, args.out / "positions.pt")
    report |= {
        "models": {trace.name: trace.notes for trace in traces},
        "row_ids": [row["id"] for row in rows],
        "scoring_seconds": round(time.monotonic() - scoring, 1),
        "seconds": round(time.monotonic() - started, 1),
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device != "cpu" else None,
    }
    (args.out / "scorer_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"scored {report['scored_positions']:,} positions of {len(rows)} rows in {report['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
