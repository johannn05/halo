"""GRPO on the recovered W3 student: the correctness-only control and the efficiency-aware flagship (Gates 5-6).

    python scripts/edgethink/train_grpo.py RECIPE --arm flagship --path a --dry-run-config
    python scripts/edgethink/train_grpo.py RECIPE --arm control --path a --check-parity OTHER_RECIPE --dry-run-config
    python scripts/edgethink/train_grpo.py RECIPE --arm flagship --path a --gate2-report probe_sync.json
    python scripts/edgethink/train_grpo.py RECIPE --arm flagship --path b --rollouts rollouts.jsonl
    python scripts/edgethink/train_grpo.py RECIPE --arm flagship --path a --readiness-gate-only \
        --rollouts rollouts.jsonl

The two arms differ in the reward and in nothing else. ``--arm control`` scores 1 for a correct, well-formed
answer (``objectives.make_trl_correctness_only_reward_fn``); ``--arm flagship`` subtracts the excess-length penalty
from a correct answer (``objectives.make_trl_efficiency_reward_fn``). Both read the token length from the
completion ids, with ``pad_token_id`` removed, and rebuild the text with special tokens kept. Every other
hyperparameter is fixed by this launcher and a recipe that sets another value is refused; ``--check-parity``
compares two recipes key by key.

``--path a`` is online GRPO: Halo's ``scripts/training/grpo/online.py`` and ``DistributedOnlineGRPOTrainer``, with
the student wrapped to W3 after its load, our reward in place of the configured reward terms, dense Gemma 4 weight
sync enabled at runtime and every push sent snapped (``integrations.halo``). It refuses to start without a
``probe-sync`` report that passed.

``--path b`` is offline GRPO: Halo's ``scripts/training/grpo/offline.py`` and ``OfflineGRPOTrainer`` on stored
rollouts scored by the arm's reward. Halo recomputes advantages per group at tokenization (``quantile_norm``,
``z_norm``, ...), which stretches a group of near-tied length rewards to full scale; here that function is replaced
at runtime by the batch-scaled, floored advantage of ``objectives.batch_normalized_grpo_advantages``. Halo computes
advantages inside its tokenization map, so the recipe keeps that map in this process (``dataset_num_proc: 1``),
and before the first step the launcher compares the advantages in the trainer's datasets with its own
(``verify_offline_advantages``). ``--preflight-data`` runs Halo's row rendering and tokenization on the rollouts
on a CPU, with no model.

A path B recipe may name an exploratory quantizer (``edgethink.exploratory_quantizer``, a file of
``configs/edgethink/exploratory/``) with the checkpoint of that quantizer it starts from (``start_checkpoint``, which
is ``model_name_or_path``) and that checkpoint's snap digest (``start_snap_sha256``). The student is then wrapped as
``train_qad.py --exploratory-quantizer`` wraps it, the start checkpoint's sidecar must record the same quantizer,
and before any step the wrapped model must snap to that digest. On every path B run the KL reference is Halo's
run-start sweep of the wrapped policy itself: a separately loaded reference, which would hold unsnapped weights, is
refused, and the trainer's datasets must carry the swept reference column before the first step.

``--readiness-gate-only`` computes the Day-5 learning-signal diagnostics on sampled rollouts and exits non-zero if
the gate fails. Nothing under ``halo/`` is edited. Path B has run two steps on the real model (a smoke run on
three sampled groups); Path A has not been run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import grpo_telemetry  # noqa: E402
import launcher_common as common  # noqa: E402

PER_TOWER_ATTENTION_PATCH = common.PER_TOWER_ATTENTION_PATCH

ARMS = ("control", "flagship")
PATHS = ("a", "b")
ONLINE_SCRIPT = "scripts/training/grpo/online.py"
OFFLINE_SCRIPT = "scripts/training/grpo/offline.py"
GROUP_ROWS_MODULE = "halo.trainers.grpo.offline.group_rows"
DEFAULT_KL_BETA = 0.02
STD_FLOOR = 0.05
STD_EPS = 1e-4
MIN_NUM_GENERATIONS = 4
READINESS_FAILED_EXIT = 3
# Keys that may differ between the two arms' recipes: where the run writes and what it is called.
ARM_SPECIFIC_KEYS = ("output_dir", "run_name")


def _positive(value: Any) -> bool:
    """must be a number above zero (a KL term to the reference model)"""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _at_least_four(value: Any) -> bool:
    """must be an integer of at least 4"""
    return isinstance(value, int) and not isinstance(value, bool) and value >= MIN_NUM_GENERATIONS


# Identical for both arms. Path A: TRL's GRPOConfig and Halo's online script arguments.
SHARED_ONLINE = {
    "scale_rewards": "batch",
    "scale_rewards_std_floor": STD_FLOOR,
    "drop_degenerate_groups": True,
    "beta": _positive,
    "use_chunked_grpo_logprobs": True,
    "entropy_coef": 0.0,
    "use_maxrl": False,
    "use_rlrr": False,
    "remove_unused_columns": False,
    "num_generations": _at_least_four,
    "use_vllm": True,
    "vllm_mode": "server",
}
# Path B: Halo's OfflineGRPOConfig. advantage_method is still parsed by Halo, then replaced at runtime.
SHARED_OFFLINE = {
    "kl_beta": _positive,
    "drop_degenerate_groups": True,
    "use_chunked_grpo_logprobs": True,
    "best_completion_emphasis": 0.0,
    "remove_unused_columns": False,
    # Halo computes the advantages inside its tokenization map. With one worker that map runs in this process, where
    # the replaced advantage function is installed; a worker process started fresh would import Halo's own.
    "dataset_num_proc": 1,
}
# Every message of the offline dataset carries the same keys. `datasets` 5 types a column whose objects differ in
# their keys as free-form JSON, and Halo's map then stores each rendered completion one character at a time.
OFFLINE_PROMPT_KEYS = ("role", "content")
OFFLINE_COMPLETION_KEYS = ("role", "content", "reasoning_content")
ADVANTAGE_KEY_DECIMALS = 6


def validate_grpo_recipe(halo: Mapping[str, Any], edge: Mapping[str, Any], arm: str, path: str) -> dict[str, Any]:
    """Check a GRPO recipe and return the plan. Raises :class:`launcher_common.RecipeError` listing every problem."""
    problems = []
    if arm not in ARMS:
        problems.append(f"arm is {arm!r}, expected one of {list(ARMS)}")
    if path not in PATHS:
        problems.append(f"path is {path!r}, expected one of {list(PATHS)}")
    if edge.get("stage") != "grpo":
        problems.append(f"edgethink.stage is {edge.get('stage')!r}, this launcher runs stage 'grpo'")
    if edge.get("arm") not in (None, arm):
        problems.append(f"the recipe is written for arm {edge.get('arm')!r}, the command asks for {arm!r}")
    if edge.get("path") not in (None, path):
        problems.append(f"the recipe is written for path {edge.get('path')!r}, the command asks for {path!r}")
    try:
        quantizer = common.quantizer_settings(edge)
    except common.RecipeError as error:
        problems += error.problems
        quantizer = dict(common.QUANTIZER)
    for key in ("model_name_or_path", "output_dir"):
        if not halo.get(key):
            problems.append(f"{key} is not set")
    if halo.get("use_peft"):
        problems.append("use_peft is set: GRPO trains the master weights of the wrapped linears, not an adapter")
    problems += common.check_values(halo, SHARED_ONLINE if path == "a" else SHARED_OFFLINE)
    if path == "b" and (edge.get("offline_advantage") or {}) != {"scale": "batch", "std_floor": STD_FLOOR}:
        problems.append(f"edgethink.offline_advantage must be {{scale: batch, std_floor: {STD_FLOOR}}}")
    start = common.start_settings(halo, edge, problems)
    if start and path != "b":
        problems.append("an exploratory quantizer is run on path b only")
    if problems:
        raise common.RecipeError(problems)
    return {
        "stage": "grpo",
        "arm": arm,
        "path": path,
        "reward": (
            "objectives.make_trl_efficiency_reward_fn"
            if arm == "flagship"
            else "objectives.make_trl_correctness_only_reward_fn"
        ),
        "quantizer": quantizer,
        "student": halo["model_name_or_path"],
        "output_dir": halo["output_dir"],
        "halo_script": ONLINE_SCRIPT if path == "a" else OFFLINE_SCRIPT,
        "shared_settings": {key: halo[key] for key in (SHARED_ONLINE if path == "a" else SHARED_OFFLINE)},
        "runtime_patches": (
            [
                "enable_dense_gemma4_sync",
                PER_TOWER_ATTENTION_PATCH,
                "load_model_and_tokenizer -> wrap_decoder_linears",
                "build_trl_reward_functions -> the arm's reward",
                "run_trainer -> install_snapping_weight_sync",
            ]
            if path == "a"
            else [
                PER_TOWER_ATTENTION_PATCH,
                "load_model_and_tokenizer -> wrap_decoder_linears"
                + (", the exploratory quantizer and the start snap check" if start else ""),
                "_load_kl_reference -> refuse a separately loaded reference",
                f"{GROUP_ROWS_MODULE}.compute_group_advantages -> batch-scaled floored advantages",
                *(["compute_loss, _record_sign_metrics -> per-step telemetry"] if edge.get("telemetry") else []),
            ]
        ),
        "telemetry": bool(edge.get("telemetry")),
        **start,
    }


def refuse_separate_reference(load_reference: Callable[..., Any], state: dict[str, Any]) -> Callable[..., Any]:
    """Halo's ``_load_kl_reference``, refusing a reference model loaded beside the policy.

    Such a model comes from ``model_name_or_path`` unwrapped, so KL to it would measure the snap, not the update.
    """

    def load(*args: Any, **kwargs: Any) -> Any:
        reference = load_reference(*args, **kwargs)
        state["separate_reference_loaded"] = reference is not None
        if reference is not None:
            raise RuntimeError(
                "Halo loaded a separate KL reference model: it would hold unsnapped weights. Path B needs the "
                "run-start sweep of the wrapped policy (a full fine-tune with kl_beta > 0, no PEFT, no expert LoRA)"
            )
        return reference

    return load


def verify_run_start_reference(trainer: Any, column: str) -> dict[str, Any]:
    """Raises unless the trainer swept its KL reference from the policy before any update and stored it in
    ``column`` of its training rows."""
    if getattr(trainer, "_precompute_reference", None) is not True:
        raise RuntimeError("the trainer does not sweep a run-start reference: its KL would not be to the start policy")
    if getattr(trainer, "ref_model", None) is not None:
        raise RuntimeError("the trainer still holds a reference model after its run-start sweep")
    missing = [
        name for name in ("train_dataset", "eval_dataset")
        if getattr(trainer, name, None) is not None and column not in getattr(trainer, name).column_names
    ]  # fmt: skip
    if missing:
        raise RuntimeError(f"{missing} carry no {column!r}: the run-start reference was not swept")
    return {
        "mode": "run-start sweep of the wrapped policy",
        "column": column,
        "training_rows": len(trainer.train_dataset),
    }


def assert_arm_parity(
    first: tuple[Mapping[str, Any], Mapping[str, Any]], second: tuple[Mapping[str, Any], Mapping[str, Any]]
) -> None:
    """Raise unless two recipes are identical apart from the arm, the output directory and the run name."""
    (halo_a, edge_a), (halo_b, edge_b) = first, second
    differences = []
    for key in sorted(set(halo_a) | set(halo_b)):
        if key not in ARM_SPECIFIC_KEYS and halo_a.get(key, "<unset>") != halo_b.get(key, "<unset>"):
            differences.append(f"{key}: {halo_a.get(key, '<unset>')!r} vs {halo_b.get(key, '<unset>')!r}")
    for key in sorted(set(edge_a) | set(edge_b)):
        if key != "arm" and edge_a.get(key, "<unset>") != edge_b.get(key, "<unset>"):
            differences.append(f"edgethink.{key}: {edge_a.get(key, '<unset>')!r} vs {edge_b.get(key, '<unset>')!r}")
    if {edge_a.get("arm"), edge_b.get("arm")} != set(ARMS):
        arms = (edge_a.get("arm"), edge_b.get("arm"))
        differences.append(f"the two recipes must be one control and one flagship, got {arms[0]!r} and {arms[1]!r}")
    if differences:
        raise common.RecipeError([f"the arms differ beyond the reward: {difference}" for difference in differences])


def build_reward_fn(arm: str, tokenizer: Any) -> Callable[..., list[float]]:
    """The arm's TRL reward function, reading lengths from completion ids and text with special tokens kept."""
    from objectives import make_trl_correctness_only_reward_fn, make_trl_efficiency_reward_fn  # noqa: PLC0415

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {list(ARMS)}, got {arm!r}")
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError(
            "the tokenizer has no pad_token_id; token lengths could not be read from padded completion ids"
        )

    def decode_fn(ids: Sequence[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False)

    build = make_trl_efficiency_reward_fn if arm == "flagship" else make_trl_correctness_only_reward_fn
    reward_fn = build(pad_token_id=pad_token_id, decode_fn=decode_fn)
    reward_fn.__name__ = f"edgethink_{arm}_reward"
    return reward_fn


# ---------------------------------------------------------------------------
# Rollouts: the readiness gate and the offline dataset
# ---------------------------------------------------------------------------


def read_rollouts(path: Path) -> list[dict[str, Any]]:
    """Rollout groups, one JSON object per prompt: ``{"prompt", "answer", "completions": [{"text", "num_tokens",
    "truncated"}, ...]}`` with at least four completions and the same number in every group."""
    with open(path, encoding="utf-8") as handle:
        groups = [json.loads(line) for line in handle if line.strip()]
    sizes = {len(group.get("completions") or ()) for group in groups}
    if not groups or len(sizes) != 1 or min(sizes) < MIN_NUM_GENERATIONS:
        raise ValueError(
            f"{path}: every group needs the same number of completions, at least {MIN_NUM_GENERATIONS}; "
            f"got sizes {sorted(sizes)}"
        )
    return groups


def score_rollouts(groups: Sequence[Mapping[str, Any]], arm: str) -> list[list[dict[str, Any]]]:
    """Per-completion score records, with ``reward`` set to the arm's reward."""
    from objectives import score_correctness_gated_length_reward  # noqa: PLC0415

    scored = []
    for group in groups:
        records = []
        for completion in group["completions"]:
            tokens = int(completion["num_tokens"])
            record = score_correctness_gated_length_reward(completion["text"], group["answer"], tokens)
            if arm == "control":  # the same gate without the length term
                record["reward"] = 1.0 if record["is_correct"] and record["valid_format"] else 0.0
            record["truncated"] = bool(completion.get("truncated", False))
            records.append(record)
        scored.append(records)
    return scored


def readiness_from_rollouts(groups: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    """Day-5 diagnostics and the gate decision for one arm's reward on sampled rollouts."""
    from objectives import compute_grpo_group_diagnostics, evaluate_day5_grpo_readiness_gate  # noqa: PLC0415

    scored = score_rollouts(groups, arm)

    def table(key: str) -> list[list[Any]]:
        return [[record[key] for record in records] for records in scored]

    diagnostics = compute_grpo_group_diagnostics(
        table("reward"),
        table("is_correct"),
        table("valid_format"),
        table("token_length"),
        table("truncated"),
        max_penalty_saturated=table("max_penalty_saturated"),
    )
    gate = evaluate_day5_grpo_readiness_gate(diagnostics)
    return {
        "arm": arm,
        "num_groups": len(groups),
        "group_size": len(scored[0]),
        "diagnostics": diagnostics,
        "gate": gate,
    }


def build_offline_rows(groups: Sequence[Mapping[str, Any]], arm: str) -> list[dict[str, Any]]:
    """Rows for Halo's offline GRPO with the arm's reward, in the schema its loader reads
    (``halo/trainers/grpo/offline/group_rows.py``): ``prompt`` is a list of chat messages, ``completions`` one
    message list per completion, ``rewards`` one number per completion.

    The prompt is the group's own ``messages`` when it carries them, otherwise the problem asked the way evaluation
    asks it. Each completion becomes the assistant message that renders back to the sampled text
    (``assistant_message_from_generated``): the thought channel as ``reasoning_content``, the rest as ``content``.
    A completion without a thought carries ``reasoning_content: None``, which the template renders as no channel,
    so that every message of a column has the same keys (:func:`require_uniform_messages`).
    """
    from evaluation.gemma4_tokenizer import (  # noqa: PLC0415
        CHANNEL_END,
        THOUGHT_PREFIX,
        assistant_message_from_generated,
    )
    from evaluation.prompting import math_messages  # noqa: PLC0415

    def completion_message(text: str) -> dict[str, Any]:
        if text.startswith(THOUGHT_PREFIX) and CHANNEL_END not in text:
            # Cut by the token limit inside its thought: as content the template would drop the whole thought and
            # train on an empty turn. As reasoning it renders as sampled, and the closing tokens the template adds
            # fall past max_completion_length.
            return {"role": "assistant", "content": "", "reasoning_content": text[len(THOUGHT_PREFIX) :]}
        message = assistant_message_from_generated(text)
        return {key: message.get(key) for key in OFFLINE_COMPLETION_KEYS}

    scored = score_rollouts(groups, arm)
    rows = [
        {
            "prompt": [dict(message) for message in group.get("messages") or math_messages(group["prompt"])],
            "completions": [[completion_message(completion["text"])] for completion in group["completions"]],
            "rewards": [float(record["reward"]) for record in records],
        }
        for group, records in zip(groups, scored)
    ]
    require_uniform_messages(rows)
    return rows


def require_uniform_messages(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise unless every prompt message has exactly ``role`` and ``content`` as text, and every completion message
    exactly ``role``, ``content`` and ``reasoning_content`` (text, or ``None`` for a completion without a thought).

    Halo loads the dataset with ``datasets``, which infers one type per column. Objects with differing keys make
    ``datasets`` 5 fall back to a free-form JSON type; Halo's chat-template map keeps that type, and a rendered
    completion written into it is stored as a list of single characters. The first offline GRPO smoke run on the
    real model failed in Halo's tokenizer for this reason.
    """
    problems = []
    for index, row in enumerate(rows):
        for column, keys, lists in (
            ("prompt", OFFLINE_PROMPT_KEYS, [row["prompt"]]),
            ("completions", OFFLINE_COMPLETION_KEYS, row["completions"]),
        ):
            for messages in lists:
                for message in messages:
                    if set(message) != set(keys):
                        problems.append(f"row {index}: a {column} message has keys {list(message)}, not {list(keys)}")
                    elif not isinstance(message["role"], str) or not isinstance(message["content"], str):
                        problems.append(f"row {index}: a {column} message's role and content must be text")
                    elif not isinstance(message.get("reasoning_content"), (str, type(None))):
                        problems.append(f"row {index}: reasoning_content must be text or None")
    if problems:
        raise ValueError(f"{len(problems)} messages do not fit the offline dataset, first: {problems[0]}")


def verify_offline_advantages(
    splits: Sequence[Any], rows: Sequence[Mapping[str, Any]], calculator: "BatchScaledGroupAdvantages"
) -> dict[str, Any]:
    """Check that the advantages Halo stored at tokenization are the batch-scaled ones, and say how many were checked.

    ``splits`` are Halo's tokenized datasets (training and evaluation), one row per completion with the columns
    ``group_id``, ``group_size`` and ``advantage``. Every tokenized group must carry, in order, the advantages
    ``calculator`` gives for the rewards of one row of ``rows``; each row is matched at most once. Rows Halo
    dropped (``drop_degenerate_groups``) are counted, not required. A mismatch means Halo's own per-group function
    ran, or a cached tokenization of other rewards was read back, and raises.
    """
    import collections  # noqa: PLC0415

    def key(values: Sequence[float]) -> tuple[float, ...]:
        return tuple(round(float(value), ADVANTAGE_KEY_DECIMALS) + 0.0 for value in values)

    scale = BatchScaledGroupAdvantages(
        calculator.divisor, batch_std=calculator.batch_std, std_floor=calculator.std_floor, std_eps=calculator.std_eps
    )
    expected = collections.Counter(key(scale(row["rewards"])) for row in rows)
    degenerate = sum(1 for row in rows if max(row["rewards"]) == min(row["rewards"]))
    groups_checked = rows_checked = 0
    for split_index, split in enumerate(splits):
        missing = [name for name in ("group_id", "group_size", "advantage") if name not in split.column_names]
        if missing:
            raise RuntimeError(f"Halo's tokenized offline dataset has no {missing}: the advantages cannot be checked")
        by_group: dict[Any, list[float]] = {}
        sizes: dict[Any, int] = {}
        columns = (list(split["group_id"]), list(split["group_size"]), list(split["advantage"]))
        for group_id, group_size, advantage in zip(*columns):
            by_group.setdefault(group_id, []).append(float(advantage))
            sizes[group_id] = int(group_size)
        for group_id, advantages in by_group.items():
            if len(advantages) != sizes[group_id]:
                raise RuntimeError(
                    f"split {split_index}, group {group_id}: {len(advantages)} rows for a group of {sizes[group_id]}"
                )
            if expected[key(advantages)] <= 0:
                raise RuntimeError(
                    f"split {split_index}, group {group_id}: the stored advantages {advantages} are not the "
                    f"batch-scaled advantages of any group of this dataset (divisor {calculator.divisor:.6f}); "
                    "Path B's replacement of Halo's per-group advantage function did not apply"
                )
            expected[key(advantages)] -= 1
            groups_checked += 1
            rows_checked += len(advantages)
    if groups_checked == 0:
        raise RuntimeError("Halo's tokenized offline dataset holds no group: nothing to train on")
    return {
        "groups_in_dataset": len(rows),
        "groups_with_equal_rewards": degenerate,
        "groups_checked": groups_checked,
        "rows_checked": rows_checked,
        "groups_not_tokenized": len(rows) - groups_checked,
        "divisor": calculator.divisor,
        "batch_std": calculator.batch_std,
    }


# ---------------------------------------------------------------------------
# Path B: batch-scaled advantages in place of Halo's per-group methods
# ---------------------------------------------------------------------------


class BatchScaledGroupAdvantages:
    """Stands in for ``halo.trainers.grpo.objective.advantages.compute_group_advantages`` in the offline tokenizer.

    Halo calls that function once per group and normalizes inside the group. This object holds one divisor for the
    whole dataset, ``max(std of all rewards, std_floor) + std_eps``, and returns
    ``(reward - group mean) / divisor``: the advantage of ``objectives.batch_normalized_grpo_advantages`` with the
    dataset as the batch. A group whose rewards differ in the fourth decimal keeps advantages of that size.

    It is a plain picklable object, as the tokenization may run in worker processes.
    """

    def __init__(self, divisor: float, *, batch_std: float, std_floor: float = STD_FLOOR, std_eps: float = STD_EPS):
        if not divisor > 0:
            raise ValueError("the divisor must be positive")
        self.divisor, self.batch_std = float(divisor), float(batch_std)
        self.calls = 0  # groups this object was asked about, in this process
        self.std_floor, self.std_eps = std_floor, std_eps

    @classmethod
    def from_reward_groups(
        cls, groups: Sequence[Sequence[float]], *, std_floor: float = STD_FLOOR, std_eps: float = STD_EPS
    ) -> "BatchScaledGroupAdvantages":
        import torch  # noqa: PLC0415

        flat = torch.tensor([float(reward) for group in groups for reward in group], dtype=torch.float32)
        if flat.numel() < 2 or not bool(torch.isfinite(flat).all()):
            raise ValueError("the offline dataset needs at least two finite rewards")
        batch_std = flat.std()
        divisor = batch_std.clamp_min(std_floor) + std_eps
        return cls(divisor.item(), batch_std=batch_std.item(), std_floor=std_floor, std_eps=std_eps)

    def __call__(self, rewards: Sequence[float], advantage_method: Any = None, best_completion_emphasis: Any = 0.0):
        import torch  # noqa: PLC0415

        if best_completion_emphasis not in (0, 0.0):
            raise ValueError("best_completion_emphasis must be 0: the batch-scaled advantage is not boosted")
        if len(rewards) < MIN_NUM_GENERATIONS:
            raise ValueError(f"a group of {len(rewards)} completions; both arms use at least {MIN_NUM_GENERATIONS}")
        self.calls += 1
        values = torch.tensor([float(reward) for reward in rewards], dtype=torch.float32)
        divisor = torch.tensor(self.divisor, dtype=torch.float32)
        return ((values - values.mean()) / divisor).tolist()


def install_offline_batch_advantages(group_rows_module: Any, calculator: BatchScaledGroupAdvantages) -> Any:
    """Replace the per-group advantage function the offline tokenizer calls. Returns the function it replaced."""
    if not hasattr(group_rows_module, "compute_group_advantages"):
        raise RuntimeError(
            f"{GROUP_ROWS_MODULE} no longer imports compute_group_advantages: the Path B patch does not fit this Halo"
        )
    original = group_rows_module.compute_group_advantages
    group_rows_module.compute_group_advantages = calculator
    return original


# ---------------------------------------------------------------------------
# Runs (inside the Halo image)
# ---------------------------------------------------------------------------


def require_gate2_pass(report_path: Optional[Path]) -> dict[str, Any]:
    """Path A starts only on a ``probe-sync`` report that passed: the dense Gemma 4 sync is enabled on that
    evidence."""
    if report_path is None:
        raise SystemExit(
            "--path a needs --gate2-report: the JSON report of a gate12_probe.py probe-sync run that passed"
        )
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report.get("command") != "probe-sync" or report.get("passed") is not True:
        raise SystemExit(f"{report_path} is not a passing probe-sync report; Path A does not start without one")
    if str(report.get("model", "")).startswith("cpu-toy"):
        raise SystemExit(f"{report_path} is a --cpu-toy report; Path A needs the live vLLM run")
    return report


def run_path_a(
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    overrides: Sequence[str],
    *,
    module: Any = None,
    enable_sync: Optional[Callable[[], Any]] = None,
    enable_attn: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Online GRPO through Halo's script. ``module`` is that script, ``enable_sync`` the dense-sync switch and
    ``enable_attn`` the per-tower attention switch; tests pass stand-ins, a real run uses Halo's own."""
    from integrations.halo import enable_dense_gemma4_sync, install_snapping_weight_sync  # noqa: PLC0415

    state: dict[str, Any] = {"sync": (enable_sync or enable_dense_gemma4_sync)()}
    common.enable_per_tower_attention(state, enable_attn)
    if module is None:
        module = common.load_script_module(common.halo_script(ONLINE_SCRIPT), "edgethink_halo_online_grpo")

    def reward_builder(original: Callable[..., Any]) -> Callable[..., Any]:
        def build(*args: Any, **kwargs: Any) -> tuple[list[Callable[..., list[float]]], list[float]]:
            state["reward_fn"] = build_reward_fn(plan["arm"], state["tokenizer"])
            return [state["reward_fn"]], [1.0]

        return build

    def trainer_runner(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            install_snapping_weight_sync(trainer)
            state["trainer"] = trainer
            return original(trainer, *args, **kwargs)

        return run

    sidecar = (Path(plan["output_dir"]), {"stage": "grpo", "arm": plan["arm"]})  # written once the model is loaded
    common.run_patched_script(
        module,
        [str(common.write_halo_config(halo)), *overrides],
        {
            "load_model_and_tokenizer": lambda original: common.wrapping_loader(
                original, plan["quantizer"], state, sidecar
            ),
            "build_trl_reward_functions": reward_builder,
            "run_trainer": trainer_runner,
        },
        script_name=ONLINE_SCRIPT,
    )
    return state


def run_path_b(
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    rollouts: Path,
    overrides: Sequence[str],
    *,
    module: Any = None,
    group_rows: Any = None,
    enable_attn: Optional[Callable[[], Any]] = None,
    smoke_metrics: Optional[Path] = None,
    reference_column: Optional[str] = None,
    stop_at_step: Optional[int] = None,
) -> dict[str, Any]:
    """Offline GRPO through Halo's script. ``module`` is that script, ``group_rows`` Halo's offline tokenizer
    module, ``enable_attn`` the per-tower attention switch and ``reference_column`` the name of the swept reference
    column; tests pass stand-ins, a real run uses Halo's own."""
    import importlib  # noqa: PLC0415

    groups = read_rollouts(rollouts)
    rows = build_offline_rows(groups, plan["arm"])
    # Beside the output directory, not in it: Halo starts a run only in an empty output directory.
    output_dir = Path(plan["output_dir"])
    dataset = write_offline_dataset(
        rows, output_dir.with_name(output_dir.name + "_data") / f"offline_grpo_{plan['arm']}.jsonl"
    )
    calculator = BatchScaledGroupAdvantages.from_reward_groups([row["rewards"] for row in rows])
    state: dict[str, Any] = {"advantages": calculator, "dataset": str(dataset)}
    common.enable_per_tower_attention(state, enable_attn)
    spec = None
    if plan.get("exploratory_quantizer"):
        from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

        spec = load_exploratory_quantizer(Path(plan["exploratory_quantizer"]))
    if group_rows is None:
        group_rows = importlib.import_module(GROUP_ROWS_MODULE)
    original = install_offline_batch_advantages(group_rows, calculator)
    if module is None:
        module = common.load_script_module(common.halo_script(OFFLINE_SCRIPT), "edgethink_halo_offline_grpo")
    sidecar = (output_dir, {"stage": "grpo", "arm": plan["arm"]})  # written once the model is loaded

    def trainer_runner(run_trainer: Callable[..., Any]) -> Callable[..., Any]:
        """Before the first step: the advantages in the trainer's datasets must be the batch-scaled ones."""

        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            column = reference_column
            if column is None:
                from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN as column  # noqa: PLC0415

            splits = [getattr(trainer, name, None) for name in ("train_dataset", "eval_dataset")]
            state["advantages_check"] = verify_offline_advantages(
                [split for split in splits if split is not None], rows, calculator
            )
            state["reference_check"] = verify_run_start_reference(trainer, column)
            if plan.get("telemetry"):
                state["min_log_prob_schedule"] = require_min_log_prob_schedule(trainer, halo)
                telemetry = dataset.parent / f"telemetry_{plan['arm']}.csv"
                grpo_telemetry.TelemetryRecorder(telemetry, trainer.args.max_grad_norm).install(trainer)
                state["telemetry"] = str(telemetry)
            return run_trainer(trainer, *args, **kwargs)

        if smoke_metrics is None:
            return run
        return common.smoke_recorder(Path(smoke_metrics), state)(run)  # the record is written if the check raises

    try:
        common.run_patched_script(
            module,
            [str(common.write_halo_config({**halo, "dataset": [str(dataset)]})), *overrides],
            {
                "load_model_and_tokenizer": lambda loader: policy_loader(loader, halo, plan, spec, state, sidecar),
                "_load_kl_reference": lambda load_reference: refuse_separate_reference(load_reference, state),
                "run_trainer": lambda original: trainer_runner(common.staged_runner(state, stop_at_step)(original)),
            },
            script_name=OFFLINE_SCRIPT,
        )
    finally:
        group_rows.compute_group_advantages = original
    return state


def require_min_log_prob_schedule(trainer: Any, halo: Mapping[str, Any]) -> dict[str, Any]:
    """The trainer's ``min_log_prob`` ramp, which must run from the recipe's ``initial_min_log_prob`` to its
    ``min_log_prob`` when the recipe schedules one, and not run otherwise."""
    schedule = grpo_telemetry.min_log_prob_schedule(trainer)
    initial, final = halo.get("initial_min_log_prob"), halo.get("min_log_prob")
    wanted = (initial is not None and final is not None, initial, final)
    found = (schedule["scheduled"], schedule["initial"], schedule["final"])
    if wanted[0] != found[0] or (wanted[0] and (float(initial), float(final)) != (found[1], found[2])):
        raise RuntimeError(
            f"the trainer's min_log_prob schedule {found} is not the recipe's {wanted}: Halo adds the ramp only when "
            "initial_min_log_prob and min_log_prob are both set"
        )
    return schedule


def policy_loader(
    loader: Callable[..., Any],
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    spec: Optional[Mapping[str, Any]],
    state: dict[str, Any],
    sidecar: tuple[Path, Mapping[str, Any]],
) -> Callable[..., Any]:
    """Halo's loader wrapped to the recipe's grid; with an exploratory quantizer (``spec``), moved to it from the
    start checkpoint and checked against that checkpoint's snap. The locked grid refuses a model or a resume whose
    sidecar records an exploratory quantizer."""
    resume_from = halo.get("resume_from_checkpoint")
    if spec is None:
        for checkpoint in filter(None, (halo.get("model_name_or_path"), resume_from)):
            common.reject_exploratory_checkpoint(Path(str(checkpoint)))
        return common.wrapping_loader(loader, plan["quantizer"], state, sidecar)
    return common.start_checkpoint_loader(loader, plan["quantizer"], spec, state, sidecar, plan, resume_from)


def write_offline_dataset(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


ALIGNMENT_CLASSES = ("exact", "retokenized", "closed_thought", "whitespace", "structural")
ALIGNMENT_FAILING = ("structural",)
CLOSING_TEXTS = ("", "<turn|>", "<eos>", "<turn|><eos>")


def _no_space(text: str) -> str:
    return "".join(text.split())


def classify_completion_tokens(
    halo_ids: Sequence[int],
    engine_ids: Sequence[int],
    header_ids: Sequence[int],
    *,
    finished: bool,
    decode: Callable[[Sequence[int]], str],
) -> str:
    """How Halo's training tokens for a completion relate to the tokens the engine sampled.

    ``halo_ids`` are the model-turn ``header_ids``, then the rendered completion, closed and cut at
    ``max_completion_length``. ``exact``: after the header, the sampled ids, then for a finished completion only
    closing tokens (whitespace, turn end, end of sequence), for a cut one nothing. ``retokenized``: the same text
    split into other tokens. ``closed_thought``: a completion that stopped inside its thought, rendered with the
    ``<channel|>`` the template adds before the turn end. ``whitespace``: the same text but for whitespace the
    template trims around the thought. ``structural``: sampled text missing from the training row.
    """
    header, halo, sampled = list(header_ids), list(halo_ids), list(engine_ids)
    if halo[: len(header)] != header:
        return "structural"
    body = halo[len(header) :]
    if not finished:
        if body == sampled[: len(body)] and len(body) >= len(sampled) - len(header) - 2:
            return "exact"
        cut_text, sampled_text = decode(body)[:-8], decode(sampled)
        if cut_text and sampled_text.startswith(cut_text):
            return "retokenized"
        return "whitespace" if cut_text and _no_space(sampled_text).startswith(_no_space(cut_text)) else "structural"
    if body[: len(sampled)] == sampled and decode(body[len(sampled) :]).strip() in CLOSING_TEXTS:
        return "exact"
    rendered, sampled_text = decode(body), decode(sampled).removesuffix("<turn|>")
    if rendered.startswith(sampled_text):
        rest = rendered[len(sampled_text) :].strip()
        if rest in CLOSING_TEXTS:
            return "retokenized"
        if rest.startswith("<channel|>") and rest[len("<channel|>") :].strip() in CLOSING_TEXTS:
            return "closed_thought"
    squeezed, sampled_squeezed = _no_space(rendered), _no_space(sampled_text)
    if squeezed.startswith(sampled_squeezed):
        rest = squeezed[len(sampled_squeezed) :].removeprefix("<channel|>")
        if rest in {_no_space(text) for text in CLOSING_TEXTS}:
            return "whitespace"
    return "structural"


def token_alignment(
    halo: Mapping[str, Any], plan: Mapping[str, Any], rollouts: Path, completions: Sequence[Path]
) -> dict[str, Any]:
    """Every completion of ``rollouts`` rendered and tokenized as Halo's offline trainer does, against the token ids
    the engine sampled (``completions``, records with ``id``, ``token_ids`` and ``finish_reason``). Inside the Halo
    image. ``passed`` is false when any completion is ``structural``."""
    import collections  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from functools import partial  # noqa: PLC0415

    import yaml  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    from halo.data.pipeline.prompt_completion import tokenize_prompt_completions  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    groups = read_rollouts(rollouts)
    rows = build_offline_rows(groups, plan["arm"])
    engine = {}
    for path in completions:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                engine[record["id"]] = (record.get("token_ids") or [], record.get("finish_reason") == "stop")
    config = yaml.safe_load(common.write_halo_config(dict(halo), Path(tempfile.mkdtemp())).read_text(encoding="utf-8"))
    model, revision = halo["model_name_or_path"], halo.get("model_revision")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    if config.get("chat_template"):
        tokenizer.chat_template = Path(config["chat_template"]).read_bytes().decode("utf-8")
    script = common.load_script_module(common.halo_script(OFFLINE_SCRIPT), "edgethink_halo_offline_alignment")
    render = partial(
        script.render_offline_grpo_row, tokenizer=tokenizer, tools_field=None, reasoning_effort_field=None
    )
    eos_token_ids = resolve_eos_token_ids(
        tokenizer, AutoConfig.from_pretrained(model, revision=revision),
        GenerationConfig.from_pretrained(model, revision=revision),
    )  # fmt: skip
    header = tokenizer("<|turn>model\n", add_special_tokens=False)["input_ids"]
    counts: collections.Counter = collections.Counter()
    examples: dict[str, list[str]] = collections.defaultdict(list)
    for group, row in zip(groups, rows):
        rendered = render(dict(row))
        _, completion_ids = tokenize_prompt_completions(
            rendered["prompt"], rendered["completions"], tokenizer,
            max_prompt_length=halo.get("max_prompt_length"), max_completion_length=halo.get("max_completion_length"),
            truncation_mode="keep_end", joint_boundary=False, eos_token_ids=eos_token_ids,
        )  # fmt: skip
        for index, ids in enumerate(completion_ids):
            sampled, finished = engine[f"{group['id']}/g{index}"]
            kind = classify_completion_tokens(ids, sampled, header, finished=finished, decode=tokenizer.decode)
            counts[(kind, "finished" if finished else "cut")] += 1
            if kind in ALIGNMENT_FAILING or (kind != "exact" and len(examples[kind]) < 5):
                examples[kind].append(f"{group['id']}/g{index}")
    total = sum(counts.values())
    report = {
        "command": "token-alignment", "groups": len(groups), "completions": total,
        "by_class": {f"{kind}/{ending}": number for (kind, ending), number in sorted(counts.items())},
        "share_exact": sum(n for (kind, _), n in counts.items() if kind == "exact") / total,
        "examples": dict(examples),
    }  # fmt: skip
    report["passed"] = not any(kind in ALIGNMENT_FAILING for kind, _ in counts)
    return report


def preflight_path_b(
    halo: Mapping[str, Any], plan: Mapping[str, Any], rollouts: Path, report_path: Optional[Path] = None
) -> dict[str, Any]:
    """Path B's data path on a CPU, inside the Halo image: no model is loaded and nothing is trained.

    The rollouts are scored and written as ``run_path_b`` writes them, loaded with the image's ``datasets``, rendered
    by the ``render_offline_grpo_row`` of Halo's offline script with the recipe's tokenizer and pinned template, and
    tokenized by Halo's ``tokenize_offline_grpo_rows`` with the batch-scaled advantage function installed. The
    report says what types the columns have at each stage, how many completions render back to exactly the sampled
    text, and whether the stored advantages are ours. ``passed`` is false when a column is not what Halo's
    tokenizer reads or an advantage is not the batch-scaled one.

    Not covered: Halo's train/test split, its map cache, the model and the trainer. The run itself checks the
    advantages of the trainer's datasets again before the first step.
    """
    import importlib  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from functools import partial  # noqa: PLC0415

    import datasets  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    directory = Path(tempfile.mkdtemp(prefix="edgethink_preflight_"))
    groups = read_rollouts(rollouts)
    rows = build_offline_rows(groups, plan["arm"])
    dataset = write_offline_dataset(rows, directory / f"offline_grpo_{plan['arm']}.jsonl")
    calculator = BatchScaledGroupAdvantages.from_reward_groups([row["rewards"] for row in rows])
    config = yaml.safe_load(common.write_halo_config(dict(halo), directory).read_text(encoding="utf-8"))
    model, revision = halo["model_name_or_path"], halo.get("model_revision")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    if config.get("chat_template"):
        tokenizer.chat_template = Path(config["chat_template"]).read_bytes().decode("utf-8")

    report: dict[str, Any] = {"command": "preflight-path-b", "arm": plan["arm"], "passed": False, "problems": []}
    report["versions"] = {"datasets": datasets.__version__}
    report["groups"], report["group_size"] = len(rows), len(rows[0]["rewards"])
    try:
        loaded = datasets.load_dataset("json", data_files=str(dataset), split="train")
        report["loaded_features"] = {name: str(feature) for name, feature in loaded.features.items()}

        script = common.load_script_module(common.halo_script(OFFLINE_SCRIPT), "edgethink_halo_offline_preflight")
        render = partial(
            script.render_offline_grpo_row,
            tokenizer=tokenizer,
            tools_field=halo.get("tools_field"),
            reasoning_effort_field=halo.get("reasoning_effort_field"),
        )
        rendered = loaded.map(render, desc="Applying chat templates")
        report["rendered_features"] = {name: str(feature) for name, feature in rendered.features.items()}
        texts_are_text = all(
            isinstance(row["prompt"], str) and all(isinstance(text, str) for text in row["completions"])
            for row in rendered
        )
        if not texts_are_text:
            report["problems"].append("after Halo's chat-template map a prompt or a completion is not a string")
        else:
            turn = "<|turn>model\n"
            sampled = [[turn + completion["text"] for completion in group["completions"]] for group in groups]
            pairs = [
                (text, expected)
                for row, group in zip(rendered, sampled)
                for text, expected in zip(row["completions"], group)
            ]
            report["completions"] = len(pairs)
            report["completions_starting_the_model_turn"] = sum(text.startswith(turn) for text, _ in pairs)
            # The template closes a finished turn after the sampled text.
            report["completions_rendering_back_to_the_sampled_text"] = sum(
                text.startswith(expected) and text[len(expected) :].strip() in ("", "<turn|>")
                for text, expected in pairs
            )
            if report["completions_starting_the_model_turn"] != len(pairs):
                report["problems"].append("a rendered completion does not start with the model turn")

            from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

            group_rows = importlib.import_module(GROUP_ROWS_MODULE)
            eos_token_ids = resolve_eos_token_ids(
                tokenizer,
                AutoConfig.from_pretrained(model, revision=revision),
                GenerationConfig.from_pretrained(model, revision=revision),
            )
            original = install_offline_batch_advantages(group_rows, calculator)
            try:
                tokenized = rendered.map(
                    group_rows.tokenize_offline_grpo_rows,
                    batched=True,
                    batch_size=32,
                    with_indices=True,
                    remove_columns=rendered.column_names,
                    desc="Tokenizing and expanding",
                    fn_kwargs={
                        "processing_class": tokenizer,
                        "max_prompt_length": halo.get("max_prompt_length"),
                        "max_completion_length": halo.get("max_completion_length"),
                        "advantage_method": halo.get("advantage_method", "z_norm"),
                        "best_completion_emphasis": halo.get("best_completion_emphasis", 0.0),
                        "eos_token_ids": eos_token_ids,
                        "drop_degenerate_groups": bool(halo.get("drop_degenerate_groups")),
                    },
                )
            finally:
                group_rows.compute_group_advantages = original
            report["tokenized_features"] = {name: str(feature) for name, feature in tokenized.features.items()}
            report["tokenized_rows"] = len(tokenized)
            report["advantage_calls_in_this_process"] = calculator.calls
            report["advantages_check"] = verify_offline_advantages([tokenized], rows, calculator)
            lengths = [len(ids) for ids in tokenized["completion_input_ids"]]
            report["completion_tokens"] = {"min": min(lengths), "max": max(lengths), "total": sum(lengths)}
            report["prompt_tokens_max"] = max(len(ids) for ids in tokenized["prompt_input_ids"])
            if calculator.calls == 0:
                report["problems"].append("the batch-scaled advantage function was not called in this process")
    except Exception as error:  # noqa: BLE001 - the report states what stopped the preflight
        report["problems"].append(f"{type(error).__name__}: {error}"[:2000])
    report["passed"] = not report["problems"]
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--path", choices=PATHS, required=True)
    parser.add_argument("--dry-run-config", action="store_true", help="validate the recipe and print the plan")
    parser.add_argument("--check-parity", type=Path, default=None, help="the other arm's recipe")
    parser.add_argument("--readiness-gate-only", action="store_true", help="Day-5 gate on --rollouts, then exit")
    parser.add_argument("--rollouts", type=Path, default=None, help="sampled rollout groups (JSONL)")
    parser.add_argument("--gate2-report", type=Path, default=None, help="path a: a passing probe-sync report")
    parser.add_argument("--set", action="append", default=[], help="key=value (YAML) changing the recipe's Halo part")
    parser.add_argument("--smoke-metrics", type=Path, default=None, help="measure the run and write a JSON record")
    parser.add_argument("--stop-at-step", type=int, default=None, help="path b: end on the checkpoint of this step")
    parser.add_argument(
        "--token-alignment", type=Path, nargs="+", default=None,
        help="path b: compare Halo's completion tokens with the engine's in these completion files, then exit",
    )  # fmt: skip
    parser.add_argument(
        "--preflight-data", action="store_true",
        help="path b: run Halo's own row rendering and tokenization on --rollouts, on a CPU and with no model",
    )  # fmt: skip
    parser.add_argument("overrides", nargs="*", help="after --: overrides handed to Halo's script")
    args = parser.parse_args(argv)

    halo, edge = common.load_recipe(args.recipe)
    try:
        common.apply_sets(halo, args.set)
    except common.RecipeError as error:
        for problem in error.problems:
            print(f"recipe problem: {problem}")
        return 2
    if args.path == "b" and halo.get("output_dir"):
        # One recipe serves both offline arms; each writes under its own directory.
        halo["output_dir"] = f"{halo['output_dir']}-{args.arm}"
    try:
        plan = validate_grpo_recipe(halo, edge, args.arm, args.path)
        if args.check_parity is not None:
            assert_arm_parity((halo, edge), common.load_recipe(args.check_parity))
            plan["arm_parity_checked_against"] = str(args.check_parity)
    except common.RecipeError as error:
        for problem in error.problems:
            print(f"recipe problem: {problem}")
        return 2

    if args.readiness_gate_only:
        if args.rollouts is None:
            raise SystemExit("--readiness-gate-only needs --rollouts")
        result = readiness_from_rollouts(read_rollouts(args.rollouts), args.arm)
        print(json.dumps(result, indent=2, default=str))
        ready = bool(result["gate"]["ready"])
        verdict = "PASS, GRPO may start" if ready else f"FAIL: {result['gate']['failed_checks']}"
        print(f"Day-5 readiness gate: {verdict}")
        return 0 if ready else READINESS_FAILED_EXIT

    print(json.dumps(plan, indent=2))
    if args.dry_run_config:
        print("dry run: the recipe is valid; nothing was loaded")
        return 0
    if args.path == "a":
        require_gate2_pass(args.gate2_report)
        state = run_path_a(halo, plan, args.overrides)
        pushes = getattr(state.get("trainer"), "snapped_weight_pushes", 0)
        print(f"path a finished: {pushes} verified snapped pushes")
    else:
        if args.rollouts is None:
            raise SystemExit("--path b needs --rollouts: the stored rollout groups to train on")
        if args.token_alignment:
            report = token_alignment(halo, plan, args.rollouts, args.token_alignment)
            text = json.dumps(report, indent=2, default=str)
            print(text)
            if args.smoke_metrics is not None:
                args.smoke_metrics.parent.mkdir(parents=True, exist_ok=True)
                args.smoke_metrics.write_text(text + "\n", encoding="utf-8")
            return 0 if report["passed"] else 1
        if args.preflight_data:
            report = preflight_path_b(halo, plan, args.rollouts, args.smoke_metrics)
            print(json.dumps(report, indent=2, default=str))
            print(f"path b data preflight: {'PASS' if report['passed'] else 'FAIL: ' + '; '.join(report['problems'])}")
            return 0 if report["passed"] else 1
        state = run_path_b(
            halo, plan, args.rollouts, args.overrides, smoke_metrics=args.smoke_metrics, stop_at_step=args.stop_at_step
        )
        scale = state["advantages"]
        if state.get("aborted"):
            print(f"ABORTED at {state['aborted']}")
            return 1
        print(f"path b finished: batch std {scale.batch_std:.4f}, divisor {scale.divisor:.4f}")
        stopped = state.get("stopped_at_step")
        print(f"stopped at step {stopped} by --stop-at-step" if stopped else f"ran to step {state.get('final_step')}")
        print(f"final checkpoint: {state.get('final_checkpoint')}")
        if state.get("stopped_without_checkpoint"):
            print("the trainer wrote no checkpoint at the stop step")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
