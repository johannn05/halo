"""Runnable EdgeThink adaptive inference CLI supporting fast|balanced|deep and v2|v3a.

Reuses the frozen B1-R controller in ``edgethink_live_runner.py`` without altering any frozen
files:
  - ``--verifier v2`` delegates verbatim to ``edgethink_live_runner.run_item_mode``
    (``fast_verified`` / ``balanced_verified`` / ``deep_verified``), preserving historical V2
    behavior byte-for-byte.
  - ``--verifier v3a`` reuses the exact same candidate generation, structural repair, routing,
    confirmation/falsification gating, and frozen selector while invoking
    ``verifier_v3.verify_candidates_v3`` with its applicability guards.

Every output explicitly distinguishes operationally runnable modes that have live GPU timing
measurements (``balanced`` + ``v2`` on S1/S1-R) from modes that are operationally runnable
but have only replay/validation measurements (never implying unmeasured live performance).

Example launch commands:
  # Live vLLM server (H3-QAT-4 on localhost:8000), Balanced + V2 (live-measured configuration)
  python scripts/edgethink/adaptive_infer_cli.py \\
      --mode balanced --verifier v2 --backend vllm \\
      --server-url http://127.0.0.1:8000 \\
      --model johannn05/edgethink-gemma4-e4b-h3-qat-4 \\
      --domain math --prompt "Compute 17 * 23 and put the answer in \\boxed{}."

  # Live vLLM server, Balanced + V3-A (runnable; replay-validated on 120-item set, not live-timed)
  python scripts/edgethink/adaptive_infer_cli.py \\
      --mode balanced --verifier v3a --backend vllm \\
      --server-url http://127.0.0.1:8000 \\
      --model johannn05/edgethink-gemma4-e4b-h3-qat-4 \\
      --domain stem --prompt "Calculate the pH of a solution formed by mixing 50 mL of 0.1 M HCl with 50 mL of 0.1 M NaOH at 25 C."

  # Offline deterministic CPU mock smoke run (zero GPU, zero network)
  python scripts/edgethink/adaptive_infer_cli.py \\
      --mode balanced --verifier v3a --backend mock \\
      --domain math --prompt "What is 2 + 2?"
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as live_runner  # noqa: E402
import verified_solver as vs  # noqa: E402
import verifier_v3 as v3  # noqa: E402
from evaluation import gemma4_tokenizer as gemma4_tok  # noqa: E402

SCHEMA_VERSION = "edgethink.adaptive_infer_cli.v1"
DEFAULT_MODEL = "johannn05/edgethink-gemma4-e4b-h3-qat-4"
DEFAULT_MODEL_REVISION = "eaad65b60fe31dfd12a1c01374808e6a6cc85571"
DEFAULT_TOKENIZER_MODEL = gemma4_tok.GEMMA4_MODEL_ID
DEFAULT_TOKENIZER_REVISION = gemma4_tok.GEMMA4_MODEL_REVISION
PINNED_TOKENIZER_REVISIONS: dict[str, str] = {
    gemma4_tok.GEMMA4_MODEL_ID: gemma4_tok.GEMMA4_MODEL_REVISION,
    DEFAULT_MODEL: DEFAULT_MODEL_REVISION,
    "google/gemma-4-E4B-it-qat-w4a16-ct": "6cd26aaa2357fb2bad8c51699a7558a4d1a965bb",
}
_PRETEMPLATED_MARKERS: tuple[str, ...] = (
    gemma4_tok.BOS,
    f"{gemma4_tok.TURN_START}user",
    f"{gemma4_tok.TURN_START}model",
    f"{gemma4_tok.TURN_START}system",
)
DEFAULT_POLICY_PATH = (
    REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
)
VALID_MODES = ("fast", "balanced", "deep")
VALID_VERIFIERS = ("v2", "v3a")
VALID_DOMAINS = ("math", "stem", "ifeval", "tool")

MEASUREMENT_STATUS_MATRIX: dict[tuple[str, str], dict[str, Any]] = {
    ("fast", "v2"): {
        "operationally_runnable": True,
        "live_performance_measured": False,
        "measurement_classification": "RUNNABLE_REPLAY_MEASURED_ONLY",
        "evidence_note": (
            "Operationally runnable via this CLI (delegates to frozen fast_verified). "
            "Final-300 measurements used archived replay pools; standalone live end-to-end "
            "fast_verified latency has NOT been measured on GPU."
        ),
    },
    ("balanced", "v2"): {
        "operationally_runnable": True,
        "live_performance_measured": True,
        "measurement_classification": "LIVE_MEASURED_AND_RUNNABLE",
        "evidence_note": (
            "Operationally runnable and live-measured in S1 / S1-R on RTX PRO 6000 "
            "(240 Final-300 roots: H3-QAT-4 95.42%, +7.08 pp vs standalone, median 16.43 s/item)."
        ),
    },
    ("deep", "v2"): {
        "operationally_runnable": True,
        "live_performance_measured": False,
        "measurement_classification": "RUNNABLE_REPLAY_MEASURED_ONLY",
        "evidence_note": (
            "Operationally runnable via this CLI (delegates to frozen deep_verified, K=5). "
            "Final-300 accuracy (95.42%) was measured via trajectory replay; live GPU wall-clock "
            "latency for deep_verified has NOT been measured."
        ),
    },
    ("fast", "v3a"): {
        "operationally_runnable": True,
        "live_performance_measured": False,
        "measurement_classification": "RUNNABLE_UNMEASURED_LIVE_REPLAY_ONLY_FOR_BALANCED",
        "evidence_note": (
            "Operationally runnable with V3-A applicability guards. Live GPU performance has NOT "
            "been measured; V3-A has only been validated via balanced replay on the 120-item targeted set."
        ),
    },
    ("balanced", "v3a"): {
        "operationally_runnable": True,
        "live_performance_measured": False,
        "measurement_classification": "RUNNABLE_REPLAY_VALIDATED_ONLY_NOT_LIVE_MEASURED",
        "evidence_note": (
            "Operationally runnable with V3-A applicability guards. Evaluated ONLY via replay over "
            "an identical K=3 pool on the separate 120-item targeted validation set (0 false confirmations "
            "vs 7 in V2 on H3-QAT-4). Live GPU timing and Final-300 live evaluation have NOT been run."
        ),
    },
    ("deep", "v3a"): {
        "operationally_runnable": True,
        "live_performance_measured": False,
        "measurement_classification": "RUNNABLE_UNMEASURED_LIVE_REPLAY_ONLY_FOR_BALANCED",
        "evidence_note": (
            "Operationally runnable with V3-A applicability guards across K=5 candidates. "
            "Neither live GPU timing nor K=5 replay accuracy under V3-A has been measured."
        ),
    },
}


def assert_messages_not_pretemplated(messages: Sequence[Mapping[str, Any]]) -> None:
    """Refuse pre-templated user/system message strings to prevent double chat-templating."""
    for idx, msg in enumerate(messages):
        content = str(msg.get("content") or "")
        for marker in _PRETEMPLATED_MARKERS:
            if marker in content:
                raise ValueError(
                    f"Message {idx} (role={msg.get('role')!r}) already contains Gemma-4 template marker "
                    f"{marker!r}; refusing to double-template."
                )


def validate_rendered_gemma4_prompt(
    rendered: str,
    *,
    messages: Sequence[Mapping[str, Any]],
    thinking: bool,
) -> dict[str, Any]:
    """Verify canonical Gemma-4 chat-template special tokens, thinking marker, generation prompt, and no double-BOS."""
    bos_count = rendered.count(gemma4_tok.BOS)
    user_turn_count = rendered.count(f"{gemma4_tok.TURN_START}user\n")
    model_turn_count = rendered.count(gemma4_tok.MODEL_TURN_PREFIX)
    expected_user_turns = sum(1 for m in messages if m.get("role") == "user")
    expected_model_turns = sum(1 for m in messages if m.get("role") == "assistant") + 1
    has_think_marker = gemma4_tok.THINK_MARKER in rendered
    ends_with_gen = rendered.endswith(gemma4_tok.MODEL_TURN_PREFIX)

    if not rendered.startswith(gemma4_tok.BOS) or bos_count != 1:
        raise ValueError(f"Canonical Gemma-4 prompt must start with exactly one <bos> (found {bos_count}).")
    if user_turn_count != expected_user_turns:
        raise ValueError(
            f"Canonical Gemma-4 prompt user-turn mismatch: found {user_turn_count}, expected {expected_user_turns}."
        )
    if model_turn_count != expected_model_turns or not ends_with_gen:
        raise ValueError(
            f"Canonical Gemma-4 prompt generation-turn mismatch: found {model_turn_count} model turns "
            f"(expected {expected_model_turns}), ends_with_model_turn={ends_with_gen}."
        )
    if has_think_marker != bool(thinking):
        raise ValueError(
            f"Canonical Gemma-4 thinking marker mismatch: has_think_marker={has_think_marker}, thinking={bool(thinking)}."
        )
    return {
        "canonical_renderer": "edgethink_live_runner._render_base_prompt",
        "thinking_enabled": bool(thinking),
        "bos_count": bos_count,
        "user_turn_count": user_turn_count,
        "model_turn_count": model_turn_count,
        "has_think_marker": has_think_marker,
        "ends_with_generation_prompt": ends_with_gen,
        "no_double_templating_verified": True,
    }


def load_canonical_gemma4_tokenizer(
    tokenizer_ref: str,
    *,
    revision: Optional[str] = None,
    local_files_only: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load the canonical Gemma-4 tokenizer matching S1 (``AutoTokenizer`` in Halo, ``LocalGemma4Tokenizer`` on CPU)."""
    local_path = Path(tokenizer_ref)
    if local_path.is_dir():
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415

            tok = AutoTokenizer.from_pretrained(str(local_path), local_files_only=True)
            return tok, {
                "tokenizer_source": str(local_path),
                "tokenizer_revision": "local_dir",
                "tokenizer_class": type(tok).__name__,
            }
        except Exception:  # transformers < 5 on local CPU dev machines
            tok_file = local_path / "tokenizer.json"
            tpl_file = local_path / "chat_template.jinja"
            if not (tok_file.is_file() and tpl_file.is_file()):
                raise FileNotFoundError(
                    f"Local tokenizer directory {local_path} missing tokenizer.json or chat_template.jinja."
                )
            tok = gemma4_tok.LocalGemma4Tokenizer(tok_file, tpl_file.read_text(encoding="utf-8"))
            return tok, {
                "tokenizer_source": str(local_path),
                "tokenizer_revision": "local_dir",
                "tokenizer_class": type(tok).__name__,
            }

    resolved_rev = revision or PINNED_TOKENIZER_REVISIONS.get(tokenizer_ref)
    if not resolved_rev:
        raise ValueError(
            f"Unpinned tokenizer repo {tokenizer_ref!r}: pass an explicit --tokenizer-revision commit SHA "
            f"or a local snapshot directory."
        )
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(
            tokenizer_ref,
            revision=resolved_rev,
            token=False,
            local_files_only=local_files_only,
        )
    except Exception:  # transformers < 5 cannot parse Gemma-4 tokenizer_config.json
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        fetch = {"revision": resolved_rev, "local_files_only": local_files_only, "token": False}
        tpl = Path(hf_hub_download(tokenizer_ref, "chat_template.jinja", **fetch)).read_text(encoding="utf-8")
        tok_path = hf_hub_download(tokenizer_ref, "tokenizer.json", **fetch)
        tok = gemma4_tok.LocalGemma4Tokenizer(tok_path, tpl)

    return tok, {
        "tokenizer_source": tokenizer_ref,
        "tokenizer_revision": resolved_rev,
        "tokenizer_class": type(tok).__name__,
    }


def load_controller_policy(policy_path: Path, *, verify_sha: bool = True) -> live_runner.ControllerPolicy:
    """Load a frozen B1-R ``ControllerPolicy`` JSON and optionally verify its embedded SHA-256."""
    if not policy_path.is_file():
        raise FileNotFoundError(f"Policy JSON not found: {policy_path}")
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    expected_sha = raw.get("policy_sha256")
    fields = {f.name for f in dataclasses.fields(live_runner.ControllerPolicy)}
    kwargs = {k: v for k, v in raw.items() if k in fields}
    policy = live_runner.ControllerPolicy(**kwargs)
    if verify_sha and expected_sha is not None:
        actual_sha = policy.policy_sha256()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Policy SHA-256 mismatch for {policy_path}: expected {expected_sha}, got {actual_sha}"
            )
    return policy


def _merge_v3_meta(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    dst["verifier_calls"] += int(src.get("verifier_calls", 0))
    dst["verifier_exec_ok"] += int(src.get("verifier_exec_ok", 0))
    dst["verifier_confirmed"] += int(src.get("verifier_confirmed", 0))
    dst["verifier_confirmed_final"] += int(src.get("verifier_confirmed_final", 0))
    dst["verifier_confirmed_partial"] += int(src.get("verifier_confirmed_partial", 0))
    dst["verifier_falsified"] += int(src.get("verifier_falsified", 0))
    dst["verifier_inconclusive"] += int(src.get("verifier_inconclusive", 0))
    dst["verifier_covered"] = bool(dst["verifier_covered"] or src.get("verifier_covered"))
    dst["verifier_overhead_seconds"] = round(
        float(dst["verifier_overhead_seconds"]) + float(src.get("verifier_overhead_seconds", 0.0)), 4
    )
    dst["sandbox_cpu_seconds"] = round(
        float(dst["sandbox_cpu_seconds"]) + float(src.get("sandbox_cpu_seconds", 0.0)), 4
    )
    for key in ("tool_counts", "rule_counts"):
        c = Counter(dst.get(key) or {})
        c.update(src.get(key) or {})
        dst[key] = dict(c)


def _run_item_v3a(
    *,
    blind_item: Mapping[str, Any],
    mode: str,
    backend: live_runner.CompletionBackend,
    policy: live_runner.ControllerPolicy,
    executor: vs.ToolExecutor,
    max_tokens: int,
    base_seed: int,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Run ``fast|balanced|deep`` using ``verifier_v3.verify_candidates_v3`` and frozen routing."""
    eval_suite.assert_inference_item_blind(blind_item)
    domain = str(blind_item["domain"])
    prompt = live_runner._render_base_prompt(blind_item, tokenizer=tokenizer)
    t_start = time.monotonic()

    candidates: list[live_runner.CandidateTrace] = []
    retry_tokens = 0
    retry_prefill = 0
    retry_gpu_s = 0.0
    structural_retry_triggered = False
    verifier_retry_triggered = False
    verifier_meta: dict[str, Any] = {
        "verifier_version": v3.VERIFIER_VERSION,
        "verifier_calls": 0,
        "verifier_exec_ok": 0,
        "verifier_confirmed": 0,
        "verifier_confirmed_final": 0,
        "verifier_confirmed_partial": 0,
        "verifier_falsified": 0,
        "verifier_inconclusive": 0,
        "verifier_covered": False,
        "verifier_overhead_seconds": 0.0,
        "sandbox_cpu_seconds": 0.0,
        "tool_counts": {},
        "rule_counts": {},
    }

    def _gen(attempt_idx: int, *, two_stage: bool = False) -> live_runner.CandidateTrace:
        return live_runner._generate_one_attempt(
            prompt=prompt,
            domain=domain,
            attempt_idx=attempt_idx,
            seed=base_seed + attempt_idx * 1009,
            max_tokens=max_tokens,
            backend=backend,
            policy=policy,
            enable_two_stage_abort=two_stage,
            force_abort_decision=None,
        )

    # IF / tool domains: exact frozen prompt-visible structural validation + 1 retry
    if domain in ("ifeval", "tool"):
        rec = live_runner.run_item_mode(
            blind_item=blind_item,
            mode="fast_core",
            backend=backend,
            policy=policy,
            executor=None,
            max_tokens=max_tokens,
            base_seed=base_seed,
            tokenizer=tokenizer,
        )
        rec["mode"] = f"{mode}_verified_v3a"
        rec["verifier_meta"]["verifier_version"] = v3.VERIFIER_VERSION
        rec["verifier_meta"]["verifier_inconclusive"] = 0
        rec["verifier_meta"]["rule_counts"] = {}
        return rec

    if mode == "fast":
        c0 = _gen(0)
        candidates.append(c0)
        chosen = c0
        _merge_v3_meta(verifier_meta, v3.verify_candidates_v3(blind_item=blind_item, candidates=[c0], executor=executor))
        if c0.verifier_status == v3.VERDICT_FALSIFIED:
            verifier_retry_triggered = True
            repair_user = (
                f"{blind_item['prompt']}\n\nAn independent deterministic check falsified the candidate value "
                f"{c0.extracted_key}. Re-derive carefully and put the corrected answer in \\boxed{{}}."
            )
            repair_prompt = live_runner._render_base_prompt(
                {
                    "messages": [{"role": "user", "content": repair_user}],
                    "thinking": bool(blind_item.get("thinking", True)),
                    "tools": None,
                },
                tokenizer=tokenizer,
            )
            rep = backend.complete(repair_prompt, max_tokens=max_tokens, seed=base_seed + 888, logprobs=1)
            retry_tokens += rep.completion_tokens
            retry_prefill += rep.prompt_tokens
            retry_gpu_s += rep.gpu_seconds
            k_rep, v_rep = live_runner.extract_candidate_key(rep.text, domain)
            c_rep = live_runner.CandidateTrace(
                attempt_idx=1,
                seed=base_seed + 888,
                text=rep.text,
                completion_tokens=rep.completion_tokens,
                prompt_tokens_initial=rep.prompt_tokens,
                prompt_tokens_continuation=0,
                finish_reason=rep.finish_reason,
                truncated=rep.finish_reason == "length",
                aborted_early=False,
                discarded_tokens=0,
                two_stage_continued=False,
                mean_logprob=rep.mean_logprob,
                wall_seconds=rep.wall_seconds,
                gpu_seconds=rep.gpu_seconds,
                extracted_key=k_rep,
                valid_format=v_rep,
            )
            candidates.append(c_rep)
            _merge_v3_meta(
                verifier_meta,
                v3.verify_candidates_v3(blind_item=blind_item, candidates=[c_rep], executor=executor),
            )
            chosen = c_rep
        sel_meta = {
            "strategy": "fast_verified_v3a",
            "has_disagreement": False,
            "distinct_valid_answers": int(chosen.extracted_key is not None),
        }

    elif mode == "balanced":
        use_two_stage = policy.use_two_stage_p3072 is not False
        c0 = _gen(0, two_stage=use_two_stage)
        candidates.append(c0)
        long_c0_escalate = (
            policy.escalate_to_k2_on_long_or_unboxed
            and c0.completion_tokens >= int(policy.checkpoint_p * 1.15)
            and (c0.two_stage_continued if use_two_stage else True)
        )
        _merge_v3_meta(verifier_meta, v3.verify_candidates_v3(blind_item=blind_item, candidates=[c0], executor=executor))
        if not live_runner.is_sufficient_final_confirmation(c0):
            need_k2 = (
                (c0.verifier_status == v3.VERDICT_FALSIFIED)
                or c0.aborted_early
                or c0.truncated
                or (not c0.valid_format)
                or long_c0_escalate
            )
            if need_k2:
                c1 = _gen(1)
                candidates.append(c1)
                _merge_v3_meta(
                    verifier_meta,
                    v3.verify_candidates_v3(blind_item=blind_item, candidates=[c1], executor=executor),
                )
                if not live_runner.is_sufficient_final_confirmation(c1):
                    disagree = (
                        (c0.verifier_status == v3.VERDICT_FALSIFIED)
                        or c0.aborted_early
                        or (not c1.valid_format)
                        or (
                            c0.extracted_key is not None
                            and c1.extracted_key is not None
                            and not live_runner._keys_equivalent(c0.extracted_key, c1.extracted_key, domain)
                        )
                    )
                    if policy.escalate_to_k3_on_disagreement and disagree:
                        c2 = _gen(2)
                        candidates.append(c2)
                        _merge_v3_meta(
                            verifier_meta,
                            v3.verify_candidates_v3(blind_item=blind_item, candidates=[c2], executor=executor),
                        )
        chosen, sel_meta = live_runner.select_candidate(candidates, domain=domain, strategy=policy.selector)

    elif mode == "deep":
        for k_i in range(5):
            candidates.append(_gen(k_i))
        _merge_v3_meta(
            verifier_meta,
            v3.verify_candidates_v3(blind_item=blind_item, candidates=candidates, executor=executor),
        )
        chosen, sel_meta = live_runner.select_candidate(candidates, domain=domain, strategy=policy.selector)

    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    gen_kept = sum(c.completion_tokens for c in candidates if not c.aborted_early)
    gen_discarded = sum(c.discarded_tokens for c in candidates if c.aborted_early)
    prefill_init = sum(c.prompt_tokens_initial for c in candidates) + retry_prefill
    prefill_cont = sum(c.prompt_tokens_continuation for c in candidates)
    total_gen_tokens = gen_kept + gen_discarded + retry_tokens
    gpu_s = sum(c.gpu_seconds for c in candidates) + retry_gpu_s
    wall_s = round(time.monotonic() - t_start, 4)

    return {
        "id": str(blind_item["id"]),
        "domain": domain,
        "family": str(blind_item["family"]),
        "root_id": str(blind_item["root_id"]),
        "is_robustness_variant": bool(blind_item.get("is_robustness_variant", False)),
        "mode": f"{mode}_verified_v3a",
        "chosen_text": chosen.text,
        "chosen_key": chosen.extracted_key,
        "chosen_attempt_idx": chosen.attempt_idx,
        "num_candidates_generated": len(candidates),
        "early_abort_triggered": any(c.aborted_early for c in candidates),
        "two_stage_continued": any(c.two_stage_continued for c in candidates),
        "structural_retry_triggered": structural_retry_triggered,
        "verifier_retry_triggered": verifier_retry_triggered,
        "self_critique_triggered": False,
        "selection_meta": sel_meta,
        "verifier_meta": verifier_meta,
        "tokens": {
            "generated_kept": gen_kept,
            "discarded_aborted": gen_discarded,
            "prefill_initial": prefill_init,
            "prefill_continuation": prefill_cont,
            "retry_tokens": retry_tokens,
            "self_critique_tokens": 0,
            "total_generated_billed": total_gen_tokens,
        },
        "gpu_seconds": round(gpu_s, 4),
        "wall_seconds": wall_s,
        "sandbox_cpu_seconds": float(verifier_meta["sandbox_cpu_seconds"]),
        "candidates": [dataclasses.asdict(c) for c in candidates],
    }


def run_adaptive_item(
    *,
    blind_item: Mapping[str, Any],
    mode: str,
    verifier: str,
    backend: live_runner.CompletionBackend,
    policy: live_runner.ControllerPolicy,
    executor: vs.ToolExecutor,
    max_tokens: int = 8192,
    base_seed: int = 0,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Run one blind item under ``--mode fast|balanced|deep`` and ``--verifier v2|v3a``."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
    if verifier not in VALID_VERIFIERS:
        raise ValueError(f"Unsupported verifier {verifier!r}; expected one of {VALID_VERIFIERS}")
    if "gold_answer" in blind_item:
        raise ValueError("Forbidden key 'gold_answer' leaked into blind inference item.")
    eval_suite.assert_inference_item_blind(blind_item)
    assert_messages_not_pretemplated(blind_item["messages"])

    backend_kind = getattr(backend, "backend_kind", type(backend).__name__)
    if backend_kind == "live_vllm_gpu" and tokenizer is None:
        raise ValueError(
            "Live vLLM /v1/completions backend requires a loaded Gemma-4 tokenizer for canonical chat-template "
            "rendering; tokenizer=None is refused to prevent untemplated prompt degradation."
        )

    prompt_rendering: dict[str, Any]
    if tokenizer is not None:
        rendered_check = live_runner._render_base_prompt(blind_item, tokenizer=tokenizer)
        prompt_rendering = validate_rendered_gemma4_prompt(
            rendered_check,
            messages=blind_item["messages"],
            thinking=bool(blind_item.get("thinking", True)),
        )
    else:
        prompt_rendering = {
            "canonical_renderer": "untemplated_cpu_mock_only",
            "thinking_enabled": bool(blind_item.get("thinking", True)),
            "no_double_templating_verified": True,
        }

    if verifier == "v2":
        v2_mode = f"{mode}_verified"
        rec = live_runner.run_item_mode(
            blind_item=blind_item,
            mode=v2_mode,
            backend=backend,
            policy=policy,
            executor=executor,
            max_tokens=max_tokens,
            base_seed=base_seed,
            tokenizer=tokenizer,
        )
        rec["verifier_meta"]["verifier_version"] = "v2"
    else:
        rec = _run_item_v3a(
            blind_item=blind_item,
            mode=mode,
            backend=backend,
            policy=policy,
            executor=executor,
            max_tokens=max_tokens,
            base_seed=base_seed,
            tokenizer=tokenizer,
        )

    rec["cli_mode"] = mode
    rec["verifier"] = verifier
    rec["policy_sha256"] = policy.policy_sha256()
    rec["backend_kind"] = backend_kind
    rec["executor_backend"] = getattr(executor, "backend_name", type(executor).__name__)
    rec["prompt_rendering"] = prompt_rendering
    rec["operational_status"] = dict(MEASUREMENT_STATUS_MATRIX[(mode, verifier)])
    return rec


def build_blind_item_from_prompt(
    *,
    prompt: str,
    domain: str,
    item_id: str = "cli-item-0",
    family: str = "cli_interactive",
    thinking: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
    public_if_constraints: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Construct a schema-valid blind evaluation item from a single CLI prompt."""
    clean = prompt.strip()
    if not clean:
        raise ValueError("Prompt must be non-empty.")
    if domain not in VALID_DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {VALID_DOMAINS}")
    item: dict[str, Any] = {
        "id": item_id,
        "domain": domain,
        "family": family,
        "root_id": item_id,
        "is_robustness_variant": False,
        "prompt": clean,
        "messages": [{"role": "user", "content": clean}],
        "thinking": bool(thinking),
    }
    if tools is not None:
        item["tools"] = tools
    if public_if_constraints is not None:
        item["public_if_constraints"] = public_if_constraints
    eval_suite.assert_inference_item_blind(item)
    assert_messages_not_pretemplated(item["messages"])
    return item


def build_scripted_mock_backend(scripted: Optional[Sequence[Mapping[str, Any]]] = None) -> live_runner.MockCompletionBackend:
    """Create a deterministic offline CPU mock backend for smoke/integration testing."""
    idx_box = {"i": 0}
    entries = list(scripted) if scripted else [
        {
            "text": "<|channel>thought\nComputing deterministically.<channel|>The answer is \\boxed{4}.",
            "completion_tokens": 24,
            "prompt_tokens": 32,
            "finish_reason": "stop",
            "mean_logprob": -0.12,
        }
    ]

    def _respond(_prompt: str, _max_tokens: int, _seed: int) -> live_runner.CompletionReply:
        cur = entries[min(idx_box["i"], len(entries) - 1)]
        idx_box["i"] += 1
        if cur.get("raise_error"):
            raise RuntimeError(str(cur["raise_error"]))
        return live_runner.CompletionReply(
            text=str(cur["text"]),
            prompt_tokens=int(cur.get("prompt_tokens", 32)),
            completion_tokens=int(cur.get("completion_tokens", 32)),
            finish_reason=str(cur.get("finish_reason", "stop")),
            mean_logprob=cur.get("mean_logprob", -0.15),
            wall_seconds=float(cur.get("wall_seconds", 0.001)),
            gpu_seconds=float(cur.get("gpu_seconds", 0.001)),
        )

    return live_runner.MockCompletionBackend(_respond)


def build_executor(sandbox_kind: str, *, max_cost_usd: float = 0.25) -> vs.ToolExecutor:
    """Instantiate a bounded deterministic tool executor (caller must close in ``try/finally``)."""
    if sandbox_kind == "local":
        return vs.LocalBoundedToolExecutor()
    if sandbox_kind == "baseten":
        return vs.BasetenBoundedToolExecutor(max_cost_usd=max_cost_usd)
    raise ValueError(f"Unsupported sandbox kind: {sandbox_kind!r}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EdgeThink runnable adaptive inference CLI (--mode fast|balanced|deep --verifier v2|v3a)."
    )
    p.add_argument("--mode", choices=VALID_MODES, required=True, help="Adaptive compute budget mode.")
    p.add_argument("--verifier", choices=VALID_VERIFIERS, required=True, help="Deterministic verifier version.")
    p.add_argument("--backend", choices=("vllm", "mock"), default="vllm", help="Model completion backend.")
    p.add_argument("--server-url", default="http://127.0.0.1:8000", help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Served model name for vLLM /v1/completions.")
    p.add_argument(
        "--tokenizer",
        default=None,
        help=(
            "Gemma-4 tokenizer repo ID or local snapshot directory for canonical chat-template rendering. "
            "Required (auto-defaults to pinned google/gemma-4-E4B-it) when --backend vllm."
        ),
    )
    p.add_argument(
        "--tokenizer-revision",
        default=None,
        help="Pinned HuggingFace commit SHA for --tokenizer (auto-resolved for pinned Gemma-4 repos).",
    )
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load tokenizer strictly from local disk/cache without network requests.",
    )
    p.add_argument("--policy-json", type=Path, default=DEFAULT_POLICY_PATH, help="Frozen ControllerPolicy JSON.")
    p.add_argument("--no-verify-policy-sha", action="store_true", help="Skip SHA-256 verification on custom policy JSON.")
    p.add_argument("--sandbox", choices=("local", "baseten"), default="local", help="Bounded deterministic verifier executor.")
    p.add_argument("--sandbox-max-cost-usd", type=float, default=0.25, help="Hard USD budget cap for Baseten sandbox.")
    p.add_argument("--prompt", default=None, help="Single prompt string to run.")
    p.add_argument("--input-jsonl", type=Path, default=None, help="Blind JSONL batch input file.")
    p.add_argument("--domain", choices=VALID_DOMAINS, default="math", help="Domain for --prompt mode.")
    p.add_argument("--item-id", default="cli-item-0", help="Item ID for --prompt mode.")
    p.add_argument("--no-thinking", action="store_true", help="Disable thinking mode for --prompt mode.")
    p.add_argument("--mock-responses-json", type=Path, default=None, help="Optional JSON list of scripted mock responses.")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--continue-on-error", action="store_true", help="Capture per-item errors instead of aborting batch.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional path to write full JSON output.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if (args.prompt is None) == (args.input_jsonl is None):
        raise SystemExit("Provide exactly one of --prompt or --input-jsonl.")

    policy = load_controller_policy(args.policy_json, verify_sha=not args.no_verify_policy_sha)

    if args.input_jsonl is not None:
        if not args.input_jsonl.is_file():
            raise SystemExit(f"Input JSONL not found: {args.input_jsonl}")
        items = [json.loads(ln) for ln in args.input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not items:
            raise SystemExit(f"Input JSONL is empty: {args.input_jsonl}")
        for it in items:
            eval_suite.assert_inference_item_blind(it)
    else:
        items = [
            build_blind_item_from_prompt(
                prompt=str(args.prompt),
                domain=args.domain,
                item_id=args.item_id,
                thinking=not args.no_thinking,
            )
        ]

    tokenizer: Optional[Any] = None
    tokenizer_meta: Optional[dict[str, Any]] = None
    if args.backend == "vllm":
        tok_ref = args.tokenizer or (
            args.model if (Path(args.model).is_dir() or args.model in PINNED_TOKENIZER_REVISIONS) else DEFAULT_TOKENIZER_MODEL
        )
        tokenizer, tokenizer_meta = load_canonical_gemma4_tokenizer(
            tok_ref,
            revision=args.tokenizer_revision,
            local_files_only=args.local_files_only,
        )
        backend: live_runner.CompletionBackend = live_runner.LiveVLLMCompletionBackend(
            base_url=args.server_url,
            served_model_name=args.model,
            sampling={"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k},
            timeout=args.timeout,
        )
    else:
        if args.tokenizer is not None:
            tokenizer, tokenizer_meta = load_canonical_gemma4_tokenizer(
                args.tokenizer,
                revision=args.tokenizer_revision,
                local_files_only=args.local_files_only,
            )
        scripted = None
        if args.mock_responses_json is not None:
            scripted = json.loads(args.mock_responses_json.read_text(encoding="utf-8"))
        backend = build_scripted_mock_backend(scripted)

    executor = build_executor(args.sandbox, max_cost_usd=args.sandbox_max_cost_usd)
    records: list[dict[str, Any]] = []
    errors = 0
    try:
        for idx, item in enumerate(items):
            try:
                rec = run_adaptive_item(
                    blind_item=item,
                    mode=args.mode,
                    verifier=args.verifier,
                    backend=backend,
                    policy=policy,
                    executor=executor,
                    max_tokens=args.max_tokens,
                    base_seed=args.seed + idx * 10007,
                    tokenizer=tokenizer,
                )
                if tokenizer_meta is not None:
                    rec["prompt_rendering"] = {**rec["prompt_rendering"], **tokenizer_meta}
                records.append(rec)
            except Exception as exc:  # noqa: BLE001
                if not args.continue_on_error:
                    raise
                errors += 1
                records.append(
                    {
                        "id": str(item.get("id", f"item-{idx}")),
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:400],
                        "cli_mode": args.mode,
                        "verifier": args.verifier,
                    }
                )
    finally:
        executor.close()

    payload = {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cli_config": {
            "mode": args.mode,
            "verifier": args.verifier,
            "backend": args.backend,
            "model": args.model,
            "tokenizer": tokenizer_meta,
            "policy_sha256": policy.policy_sha256(),
            "sandbox": args.sandbox,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
        "operational_status": dict(MEASUREMENT_STATUS_MATRIX[(args.mode, args.verifier)]),
        "n_items": len(records),
        "n_errors": errors,
        "records": records,
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="", flush=True)
    return 1 if errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
