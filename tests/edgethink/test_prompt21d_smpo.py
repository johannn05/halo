"""Unit tests for Prompt #21D bounded SMPO polish from immutable Arm B-350.

Verifies on CPU (no GPU / no Halo container required):
1. Recipe binding, immutable Arm B-350 checks, and AST verification that every Halo key in ``smpo_arm_b_21d.yaml`` is
   declared by Halo's SMPO argument dataclasses.
2. Stratified largest-remainder quota allocation, wire-form ``tool_calls`` Arrow roundtrip without ``None`` key
   pollution, and thinking-on / ``NO_THINK_SENTINEL`` thinking-off row formatting.
3. Exact dual-pathway leading 3-token ``<|turn>model\\n`` (``[105, 4368, 107]``) prefix shift + autograd proof on real
   Gemma 4 tokens (thinking-on math WITH synthetic mid-completion ``[105, 4368, 107]`` AND thinking-off replay, ``B=1``
   and ``B=2``): bit-identical ``input_ids``/``attention_mask``, exact ``0.0`` grad on leading 3 tokens in BOTH
   ``chosen_sft_loss`` and ``margin_loss``, strictly nonzero grad on mid-completion ``[105, 4368, 107]``.
4. Exact ``ReplayAwareSMPOObjective`` autograd proof against Halo's real ``SMPOObjective`` + ``next_token_logprobs``
   source: demonstrates the unmodified asymmetric-clipping bug on ``chosen == rejected`` rows, proves ``margin_loss ==
   0.0`` and exact ``0.0`` rejected-branch grad with the wrapper, and proves math-pair gradients stay intact in mixed
   batches.
5. ``smpo_21d_observer`` integration with a mock trainer + ``WorldMetrics`` conditional means.
6. ``modal_smpo_21d.py`` command builders, app name ``edgethink-21d-smpo``, explicit timeouts <= 35m, and dual code-flip
   checks (from Arm B-350 and from B1-600).
7. Strict + relaxed ``tokens/correct`` paired bootstrap and duplicate-header enrichment.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import datasets
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import launcher_common as common  # noqa: E402
import modal_smpo_21d as m21d  # noqa: E402
import smpo_21d_data as s21d  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    BOS,
    CHANNEL_END,
    EDGETHINK_TRAIN_TEMPLATE,
    EOS,
    MODEL_TURN_PREFIX,
    NO_THINK_SENTINEL,
    THOUGHT_PREFIX,
    TURN_END,
    compile_chat_template,
    load_gemma4_tokenizer,
)


# --- Direct loader for pure-PyTorch Halo modules on Windows without triggering Linux-only halo/__init__.py ------


def _load_halo_logprobs_and_objective():
    """Load Halo's real ``halo/kernels/logprobs.py`` and ``halo/trainers/preference/smpo_objective.py`` directly."""
    lp_spec = importlib.util.spec_from_file_location("_halo_logprobs_test", REPO_ROOT / "halo/kernels/logprobs.py")
    lp_mod = importlib.util.module_from_spec(lp_spec)
    assert lp_spec and lp_spec.loader
    lp_spec.loader.exec_module(lp_mod)

    # Stub only the CP all-reduce helper imported at top level by smpo_objective.py (unused when cp_config=None).
    stub_pkg = "halo.distributed.context_parallel.sequence_chunks"
    saved = {}
    for name in (
        "halo",
        "halo.distributed",
        "halo.distributed.context_parallel",
        stub_pkg,
    ):
        saved[name] = sys.modules.get(name)
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == stub_pkg:
                mod.cp_sum_rows = lambda x, cfg: x  # type: ignore[attr-defined]
            sys.modules[name] = mod
    try:
        obj_spec = importlib.util.spec_from_file_location(
            "_halo_smpo_objective_test", REPO_ROOT / "halo/trainers/preference/smpo_objective.py"
        )
        obj_mod = importlib.util.module_from_spec(obj_spec)
        assert obj_spec and obj_spec.loader
        obj_spec.loader.exec_module(obj_mod)
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
    return lp_mod, obj_mod


def _concatenate_pairs_mirror(batch: dict[str, torch.Tensor], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Exact pure-PyTorch mirror of ``halo.data.collators.smpo.concatenate_pairs(..., cp_size=1)``."""
    max_comp = max(batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1])

    def _pad(t: torch.Tensor, fill: int) -> torch.Tensor:
        return F.pad(t, (0, max_comp - t.shape[1]), value=fill)

    c_ids = _pad(batch["chosen_input_ids"], pad_token_id)
    r_ids = _pad(batch["rejected_input_ids"], pad_token_id)
    c_mask = _pad(batch["chosen_attention_mask"], 0)
    r_mask = _pad(batch["rejected_attention_mask"], 0)

    c_full_ids = torch.cat([batch["prompt_input_ids"], c_ids], dim=1)
    r_full_ids = torch.cat([batch["prompt_input_ids"], r_ids], dim=1)
    c_full_mask = torch.cat([batch["prompt_attention_mask"], c_mask], dim=1)
    r_full_mask = torch.cat([batch["prompt_attention_mask"], r_mask], dim=1)

    c_lbl = torch.cat(
        [torch.full_like(batch["prompt_input_ids"], -100), torch.where(c_mask.bool(), c_ids, -100)], dim=1
    )
    r_lbl = torch.cat(
        [torch.full_like(batch["prompt_input_ids"], -100), torch.where(r_mask.bool(), r_ids, -100)], dim=1
    )

    input_ids = torch.cat([c_full_ids, r_full_ids], dim=0)
    attn_mask = torch.cat([c_full_mask, r_full_mask], dim=0)
    labels = torch.cat([c_lbl, r_lbl], dim=0)
    # _flush_rows_left: roll each row left by leading-pad count
    width = attn_mask.size(1)
    leading = (attn_mask.cumsum(dim=1) == 0).sum(dim=1, keepdim=True)
    idx = (torch.arange(width) + leading) % width
    return {
        "input_ids": input_ids.gather(1, idx),
        "attention_mask": attn_mask.gather(1, idx),
        "labels": labels.gather(1, idx),
    }


def _collate_smpo_mirror(rows: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Exact pure-PyTorch mirror of ``DataCollatorForSMPO`` (left-pad prompt, right-pad completions)."""
    max_p = max(len(r["prompt_input_ids"]) for r in rows)
    max_c = max(len(r["chosen_input_ids"]) for r in rows)
    max_r = max(len(r["rejected_input_ids"]) for r in rows)
    p_ids, p_mask, c_ids, c_mask, r_ids, r_mask = [], [], [], [], [], []
    for r in rows:
        lp, lc, lr = len(r["prompt_input_ids"]), len(r["chosen_input_ids"]), len(r["rejected_input_ids"])
        p_ids.append([pad_token_id] * (max_p - lp) + list(r["prompt_input_ids"]))
        p_mask.append([0] * (max_p - lp) + [1] * lp)
        c_ids.append(list(r["chosen_input_ids"]) + [pad_token_id] * (max_c - lc))
        c_mask.append([1] * lc + [0] * (max_c - lc))
        r_ids.append(list(r["rejected_input_ids"]) + [pad_token_id] * (max_r - lr))
        r_mask.append([1] * lr + [0] * (max_r - lr))
    return {
        "prompt_input_ids": torch.tensor(p_ids, dtype=torch.long),
        "prompt_attention_mask": torch.tensor(p_mask, dtype=torch.long),
        "chosen_input_ids": torch.tensor(c_ids, dtype=torch.long),
        "chosen_attention_mask": torch.tensor(c_mask, dtype=torch.long),
        "rejected_input_ids": torch.tensor(r_ids, dtype=torch.long),
        "rejected_attention_mask": torch.tensor(r_mask, dtype=torch.long),
    }


def _declared_halo_smpo_fields() -> set[str]:
    """Collect every dataclass field declared in Halo's SMPO config files + HF TrainingArguments + trl.ModelConfig."""
    import transformers  # noqa: PLC0415

    declared = set(transformers.TrainingArguments.__dataclass_fields__.keys())
    try:
        from trl import ModelConfig  # noqa: PLC0415

        declared |= set(ModelConfig.__dataclass_fields__.keys())
    except ImportError:
        declared |= {"model_name_or_path", "model_revision", "attn_implementation", "torch_dtype", "trust_remote_code", "use_peft"}
    config_files = (
        REPO_ROOT / "halo/configs/preference.py",
        REPO_ROOT / "halo/configs/script_arguments.py",
        REPO_ROOT / "halo/configs/parallelism_arguments.py",
        REPO_ROOT / "halo/configs/base_training_config.py",
        REPO_ROOT / "halo/configs/distributed_mixin.py",
    )
    for path in config_files:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        declared.add(stmt.target.id)
    return declared


# --- 1. Recipe & Launcher Validation Tests ----------------------------------------------------------------------


def test_smpo_21d_recipe_valid_and_keys_declared():
    halo, edge = common.load_recipe(s21d.SMPO_21D_RECIPE)
    plan = s21d.validate_smpo_21d_recipe(halo, edge)
    assert plan["stage"] == "smpo"
    assert plan["halo_script"] == "scripts/training/preference/smpo.py"
    assert plan["start_checkpoint"] == s21d.ARM_B_PINNED_CKPT
    assert plan["start_snap_sha256"] == s21d.ARM_B_START_SNAP_SHA256
    assert halo["chosen_sft_ratio"] == 1.0
    assert halo["beta"] == 2.0
    assert halo["initial_margin"] == 0.05
    assert halo["target_margin"] == 0.20
    assert halo["tools_field"] == "tools"
    assert halo["max_steps"] == 150
    assert halo["per_device_train_batch_size"] * halo["gradient_accumulation_steps"] == 8
    assert halo["max_length"] == 9216
    assert halo["max_prompt_length"] == 1024
    assert halo["max_completion_length"] == 8192
    assert halo["eval_on_start"] is True
    assert halo["save_only_model"] is False
    assert halo["report_to"] == "none"

    declared = _declared_halo_smpo_fields()
    unknown = sorted(set(halo.keys()) - declared)
    assert unknown == [], f"undeclared Halo keys in smpo_arm_b_21d.yaml: {unknown}"


def test_smpo_21d_recipe_rejects_wrong_start_or_sft_ratio():
    halo, edge = common.load_recipe(s21d.SMPO_21D_RECIPE)
    bad_halo = {**halo, "chosen_sft_ratio": 0.5}
    with pytest.raises(common.RecipeError, match="chosen_sft_ratio"):
        s21d.validate_smpo_21d_recipe(bad_halo, edge)

    bad_edge = {**edge, "start_checkpoint": "/mnt/halo/runs/wrong/checkpoint-350"}
    with pytest.raises(common.RecipeError, match="start_checkpoint"):
        s21d.validate_smpo_21d_recipe(halo, bad_edge)

    assert s21d.main(["train", str(s21d.SMPO_21D_RECIPE), "--dry-run-config"]) == 0


# --- 2. Dataset Formatting, Quotas & Arrow Tool-Call Roundtrip Tests --------------------------------------------


def test_largest_remainder_quotas_exact_sum():
    counts = {
        ("tool_calling", True): 1431,
        ("instruction_following", False): 640,
        ("general_qa", False): 505,
        ("instruction_following", True): 311,
        ("general_qa", True): 294,
    }
    quotas = s21d._largest_remainder_quotas(counts, 470)
    assert sum(quotas.values()) == 470
    total = sum(counts.values())
    for k, q in quotas.items():
        assert abs(q / 470 - counts[k] / total) < 0.005


def test_wire_tool_calls_arrow_roundtrip_has_no_none_keys(tmp_path: Path):
    """Heterogeneous tool_calls dicts must roundtrip through Arrow as JSON strings without unioning keys to None."""
    rows = [
        s21d._sft_row_to_replay_pair(
            {
                "id": "tc/1",
                "category": "tool_calling",
                "tools": json.dumps([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]),
                "messages": json.dumps([
                    {"role": "user", "content": "Weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Call get_weather.",
                        "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
                    },
                ]),
            },
            row_kind="general_replay",
        ),
        s21d._sft_row_to_replay_pair(
            {
                "id": "tc/2",
                "category": "tool_calling",
                "tools": json.dumps([{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]),
                "messages": json.dumps([
                    {"role": "user", "content": "Add 2 and 3."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Call add.",
                        "tool_calls": [{"type": "function", "function": {"name": "add", "arguments": {"a": 2, "b": 3}}}],
                    },
                ]),
            },
            row_kind="general_replay",
        ),
        s21d._sft_row_to_replay_pair(
            {
                "id": "if/nothink",
                "category": "instruction_following",
                "tools": None,
                "messages": json.dumps([
                    {"role": "system", "content": NO_THINK_SENTINEL},
                    {"role": "user", "content": "Say hello in three words."},
                    {"role": "assistant", "content": "Hello there friend."},
                ]),
            },
            row_kind="general_replay",
        ),
    ]
    ds = datasets.Dataset.from_list(rows)
    out = tmp_path / "ds"
    ds.save_to_disk(str(out))
    reloaded = datasets.load_from_disk(str(out))

    tc0 = reloaded[0]["chosen"][0]["tool_calls"][0]["function"]["arguments"]
    tc1 = reloaded[1]["chosen"][0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(tc0) == {"city": "Paris"}
    assert json.loads(tc1) == {"a": 2, "b": 3}
    assert reloaded[2]["thinking"] is False
    assert reloaded[2]["chosen"] == reloaded[2]["rejected"]


# --- 3. Exact Dual-Pathway 3-Token Header Prefix Shift + Autograd Proof on Real Gemma 4 Tokens ------------------


def test_dual_pathway_header_prefix_shift_and_autograd_on_real_gemma4_tokens():
    """Verify exact 3-token leading <|turn>model\\n shift on BOTH thinking-on math (with synthetic mid-completion
    <|turn>model\\n) AND thinking-off NO_THINK_SENTINEL replay row, for B=1 and mixed B=2 batches."""
    lp_mod, obj_mod = _load_halo_logprobs_and_objective()
    tokenizer = load_gemma4_tokenizer()
    template_text = EDGETHINK_TRAIN_TEMPLATE.read_text(encoding="utf-8").replace("\r\n", "\n")
    compiled = compile_chat_template(template_text)

    assert tuple(tokenizer.encode(MODEL_TURN_PREFIX, add_special_tokens=False)) == s21d.MODEL_HEADER_IDS

    math_row = s21d._math_pair_to_uniform_row({
        "id": "math/syn",
        "prompt": [{"role": "user", "content": "What is 6 * 7?"}],
        "chosen": [{
            "role": "assistant",
            "reasoning_content": "6 * 7 = 42.",
            "content": "The answer is \\boxed{42}.",
        }],
        "rejected": [{
            "role": "assistant",
            "reasoning_content": "Let me compute 6 * 7 carefully. 6 * 5 = 30. 6 * 2 = 12. 30 + 12 = 42. Let me double check: 42 / 6 = 7.",
            "content": "Therefore, the answer is \\boxed{42}.",
        }],
    })
    nothink_row = s21d._sft_row_to_replay_pair(
        {
            "id": "if/nothink_syn",
            "category": "instruction_following",
            "tools": None,
            "messages": json.dumps([
                {"role": "system", "content": NO_THINK_SENTINEL},
                {"role": "user", "content": "Reply with one word: blue."},
                {"role": "assistant", "content": "blue"},
            ]),
        },
        row_kind="general_replay",
    )

    tok_math = s21d.render_pair_tokens_local(math_row, tokenizer, compiled)
    tok_nothink = s21d.render_pair_tokens_local(nothink_row, tokenizer, compiled)

    # Verify thinking-off rendered without <|think|> or <|channel>thought\n and still starts with [105, 4368, 107].
    assert "<|think|>" not in tok_nothink["prompt_text"]
    assert THOUGHT_PREFIX not in tok_nothink["chosen_text"]
    assert tuple(tok_nothink["chosen_input_ids"][:3]) == s21d.MODEL_HEADER_IDS
    assert tuple(tok_math["chosen_input_ids"][:3]) == s21d.MODEL_HEADER_IDS
    assert tuple(tok_math["rejected_input_ids"][:3]) == s21d.MODEL_HEADER_IDS

    # Inject a synthetic mid-completion <|turn>model\n ([105, 4368, 107]) inside math chosen & rejected.
    inject_at = 6
    tok_math_mid = {
        "prompt_input_ids": list(tok_math["prompt_input_ids"]),
        "chosen_input_ids": tok_math["chosen_input_ids"][:inject_at] + list(s21d.MODEL_HEADER_IDS) + tok_math["chosen_input_ids"][inject_at:],
        "rejected_input_ids": tok_math["rejected_input_ids"][:inject_at] + list(s21d.MODEL_HEADER_IDS) + tok_math["rejected_input_ids"][inject_at:],
    }

    sh_math = s21d.shift_model_header_prefix_row(tok_math_mid)
    sh_nothink = s21d.shift_model_header_prefix_row(tok_nothink)

    # Leading 3 tokens shifted to prompt tail; mid-completion [105, 4368, 107] preserved untouched.
    assert sh_math["prompt_input_ids"][-3:] == list(s21d.MODEL_HEADER_IDS)
    assert sh_math["chosen_input_ids"][inject_at - 3 : inject_at] == list(s21d.MODEL_HEADER_IDS)
    assert sh_nothink["prompt_input_ids"][-3:] == list(s21d.MODEL_HEADER_IDS)
    assert sh_nothink["chosen_input_ids"] == sh_nothink["rejected_input_ids"]

    # Check bit-identical input_ids & attention_mask for BOTH B=1 and B=2!
    pad_id = 0
    for raw_list, sh_list in (([tok_math_mid], [sh_math]), ([tok_nothink], [sh_nothink]), ([tok_math_mid, tok_nothink], [sh_math, sh_nothink])):
        b_raw = _collate_smpo_mirror(raw_list, pad_id)
        b_sh = _collate_smpo_mirror(sh_list, pad_id)
        c_raw = _concatenate_pairs_mirror(b_raw, pad_id)
        c_sh = _concatenate_pairs_mirror(b_sh, pad_id)
        assert torch.equal(c_raw["input_ids"], c_sh["input_ids"])
        assert torch.equal(c_raw["attention_mask"], c_sh["attention_mask"])

    # Autograd proof on small remapped vocab (exact token positions & real Halo next_token_logprobs + SMPOObjective).
    objective = obj_mod.SMPOObjective(
        beta=1.2,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=1.0,
        lower_clip_percentile=0.05,
        upper_clip_percentile=0.95,
        min_log_prob=-50.0,
    )
    wrapper = s21d.ReplayAwareSMPOObjective(objective)

    for raw_row, sh_row, is_replay in ((tok_math_mid, sh_math, False), (tok_nothink, sh_nothink, True)):
        b_sh = _collate_smpo_mirror([sh_row], pad_id)
        c_sh = _concatenate_pairs_mirror(b_sh, pad_id)
        # Compact vocab preserving exact token identity (so logits tensor stays tiny on CPU).
        uniq = sorted(set(c_sh["input_ids"].flatten().tolist()))
        remap = {tid: idx for idx, tid in enumerate(uniq)}
        V = len(uniq)
        labels = c_sh["labels"].clone()
        for orig, compact in remap.items():
            labels[c_sh["labels"] == orig] = compact

        torch.manual_seed(7)
        logits = torch.randn(2, labels.size(1), V, dtype=torch.float32, requires_grad=True)
        per_tok_logps, loss_mask = lp_mod.next_token_logprobs(logits, labels, 0)
        per_tok_logps = per_tok_logps.masked_fill(~loss_mask, 0)
        per_tok_nll = -per_tok_logps
        is_chosen = torch.tensor([[True], [False]])
        clipped = objective.clip_log_probs(per_tok_logps, loss_mask, is_chosen, None)
        seq_logps = obj_mod.cp_global_mean(clipped.sum(dim=-1), loss_mask.sum(dim=-1), None)

        flags = s21d.detect_replay_rows(b_sh)
        assert flags == [is_replay]
        wrapper.set_active_replay_flags(flags)
        margin_losses, _, _ = wrapper.margin_loss(seq_logps[:1], seq_logps[1:], target_margin=5.0)
        wrapper.set_active_replay_flags(None)
        chosen_sft_loss = obj_mod.cp_global_mean(per_tok_nll[:1].sum(), loss_mask[:1].sum(), None)

        (g_sft,) = torch.autograd.grad(chosen_sft_loss, logits, retain_graph=True)
        (g_margin,) = torch.autograd.grad(margin_losses.mean(), logits)

        p_orig = len(raw_row["prompt_input_ids"])
        # Leading 3-token header sits at input_ids[:, p_orig : p_orig + 3], predicted at positions [p_orig-1, p_orig, p_orig+1].
        hdr_slice = slice(p_orig - 1, p_orig + 2)
        assert not loss_mask[:, hdr_slice].any().item(), "leading 3-token header must be masked in loss_mask"
        assert g_sft[:, hdr_slice].abs().max().item() == 0.0, "leading 3-token header must get 0.0 chosen_sft grad"
        assert g_margin[:, hdr_slice].abs().max().item() == 0.0, "leading 3-token header must get 0.0 margin grad"
        # First post-header completion token MUST be supervised.
        assert loss_mask[0, p_orig + 2].item() is True
        assert g_sft[0, p_orig + 2].abs().sum().item() > 0.0

        if not is_replay:
            # Mid-completion [105, 4368, 107] at p_orig + inject_at MUST remain unmasked with nonzero grads!
            mid_pos = p_orig + inject_at
            mid_slice = slice(mid_pos - 1, mid_pos + 2)
            assert c_sh["input_ids"][0, mid_pos : mid_pos + 3].tolist() == list(s21d.MODEL_HEADER_IDS)
            assert loss_mask[0, mid_slice].all().item() is True
            assert (g_sft[0, mid_slice].abs().sum(dim=-1) > 0.0).all().item()
            assert g_margin[0, mid_slice].abs().sum().item() > 0.0
            # Trailing <turn|> token in chosen must be supervised.
            turn_end_id = tokenizer.encode(TURN_END, add_special_tokens=False)[0]
            turn_positions = (c_sh["input_ids"][0] == turn_end_id).nonzero(as_tuple=True)[0].tolist()
            assert loss_mask[0, turn_positions[-1] - 1].item() is True
        else:
            # Replay row: exact 0.0 margin loss and 0.0 gradient on rejected branch!
            assert margin_losses.item() == 0.0
            assert g_margin.abs().max().item() == 0.0


def test_header_prefix_shift_fails_loud_on_bad_header_or_empty_tail():
    with pytest.raises(ValueError, match="chosen_input_ids"):
        s21d.shift_model_header_prefix_row({
            "prompt_input_ids": [2, 10],
            "chosen_input_ids": [999, 10, 11, 12],
            "rejected_input_ids": [105, 4368, 107, 12],
        })
    with pytest.raises(ValueError, match="rejected_input_ids"):
        s21d.shift_model_header_prefix_row({
            "prompt_input_ids": [2, 10],
            "chosen_input_ids": [105, 4368, 107, 12],
            "rejected_input_ids": [105, 4368, 107],  # empty after shift
        })


# --- 4. Replay Asymmetric-Clipping Bug Reproduction & Mixed-Batch Autograd Proof --------------------------------


def test_replay_aware_objective_fixes_asymmetric_clipping_bug_and_preserves_math_in_mixed_batch():
    lp_mod, obj_mod = _load_halo_logprobs_and_objective()
    objective = obj_mod.SMPOObjective(
        beta=1.2,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=1.0,
        lower_clip_percentile=0.05,
        upper_clip_percentile=0.95,
        min_log_prob=-50.0,
    )
    wrapper = s21d.ReplayAwareSMPOObjective(objective)

    # Mixed B=2 batch: row 0 = math pair (different lengths), row 1 = general replay (chosen == rejected, shorter).
    rows = [
        {"prompt_input_ids": [2, 3, 4], "chosen_input_ids": [10, 11, 12, 13, 14, 15, 16, 17], "rejected_input_ids": [10, 18, 19, 12, 13, 14, 15, 16, 17, 18, 19, 12]},
        {"prompt_input_ids": [2, 5], "chosen_input_ids": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29], "rejected_input_ids": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]},
    ]
    batch = _collate_smpo_mirror(rows, pad_token_id=0)
    assert s21d.detect_replay_rows(batch) == [False, True]
    concat = _concatenate_pairs_mirror(batch, pad_token_id=0)

    V = 35
    torch.manual_seed(123)
    # Construct logits where row 1 chosen (index 1) and row 1 rejected (index 3) share identical logits (as a real
    # deterministic model forward produces for identical input_ids!).
    logits_base = torch.randn(4, concat["labels"].size(1), V, dtype=torch.float32)
    logits_base[3] = logits_base[1].clone()
    logits = logits_base.clone().requires_grad_(True)

    per_tok_logps, loss_mask = lp_mod.next_token_logprobs(logits, concat["labels"], 0)
    per_tok_logps = per_tok_logps.masked_fill(~loss_mask, 0)
    per_tok_nll = -per_tok_logps
    is_chosen = torch.tensor([[True], [True], [False], [False]])
    clipped = objective.clip_log_probs(per_tok_logps, loss_mask, is_chosen, None)
    seq_logps = obj_mod.cp_global_mean(clipped.sum(dim=-1), loss_mask.sum(dim=-1), None)

    # First prove the BUG on unmodified Halo SMPOObjective: identical replay row gets strictly negative clipped diff
    # and strictly positive spurious margin_loss + nonzero rejected gradient!
    raw_ml, _, _ = objective.margin_loss(seq_logps[:2], seq_logps[2:], target_margin=0.35)
    assert float((seq_logps[1] - seq_logps[3]).item()) < 0.0, "asymmetric clipping must make replay clipped diff negative"
    assert float(raw_ml[1].item()) > 0.0, "unmodified SMPOObjective must produce spurious nonzero replay margin loss"
    (g_bug,) = torch.autograd.grad(raw_ml[1], logits, retain_graph=True)
    assert float(g_bug[3].abs().max().item()) > 0.0, "unmodified SMPOObjective leaks gradient to rejected replay branch"

    # Now prove the FIX with ReplayAwareSMPOObjective:
    wrapper.set_active_replay_flags([False, True])
    fixed_ml, _, _ = wrapper.margin_loss(seq_logps[:2], seq_logps[2:], target_margin=5.0)
    wrapper.set_active_replay_flags(None)
    chosen_sft = obj_mod.cp_global_mean(per_tok_nll[:2].sum(), loss_mask[:2].sum(), None)
    total_loss = fixed_ml.mean() + chosen_sft

    (g_total,) = torch.autograd.grad(total_loss, logits)
    assert float(fixed_ml[1].item()) == 0.0, "replay row masked margin loss must be exact 0.0"
    assert float(fixed_ml[0].item()) > 0.0, "math row active margin loss must be strictly positive"
    assert float(g_total[3].abs().max().item()) == 0.0, "replay rejected branch (idx 3) must have exact 0.0 gradient"
    assert float(g_total[1].abs().max().item()) > 0.0, "replay chosen branch (idx 1) must still get chosen SFT gradient"
    assert float(g_total[0].abs().max().item()) > 0.0, "math chosen branch (idx 0) must have nonzero gradient"
    assert float(g_total[2].abs().max().item()) > 0.0, "math rejected branch (idx 2) must have nonzero margin gradient"


# --- 5. smpo_21d_observer & WorldMetrics Integration Test -------------------------------------------------------


class _FakeWorldMetrics:
    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.weights: dict[str, float] = {}

    def mean(self, key: str, value: Any, weight: float) -> None:
        if weight == 0:
            return
        v = float(value.item()) if isinstance(value, torch.Tensor) else float(value)
        self.sums[key] = self.sums.get(key, 0.0) + v * weight
        self.weights[key] = self.weights.get(key, 0.0) + weight

    def compute(self) -> dict[str, float]:
        return {k: self.sums[k] / self.weights[k] for k in self.sums}


def test_smpo_21d_observer_shifts_datasets_masks_replay_and_logs_conditional_metrics():
    _, obj_mod = _load_halo_logprobs_and_objective()
    train_ds = datasets.Dataset.from_list([
        {"prompt_input_ids": [2, 10], "chosen_input_ids": [105, 4368, 107, 50, 51], "rejected_input_ids": [105, 4368, 107, 60, 61]},
        {"prompt_input_ids": [2, 11], "chosen_input_ids": [105, 4368, 107, 70, 71], "rejected_input_ids": [105, 4368, 107, 70, 71]},
    ])
    eval_ds = datasets.Dataset.from_list([
        {"prompt_input_ids": [2, 12], "chosen_input_ids": [105, 4368, 107, 80, 81], "rejected_input_ids": [105, 4368, 107, 80, 81]},
    ])

    class _FakeTrainer:
        def __init__(self):
            self.train_dataset = train_ds
            self.eval_dataset = eval_ds
            self.objective = obj_mod.SMPOObjective(
                beta=1.2, loss_type="smooth_lower_bound", chosen_sft_ratio=1.0,
                lower_clip_percentile=0.05, upper_clip_percentile=0.95, min_log_prob=-50.0,
            )
            self._stored_metrics = {"train": _FakeWorldMetrics(), "eval": _FakeWorldMetrics()}

        def eval_split_rows(self, n: int) -> int:
            return n

        def get_batch_loss_metrics(self, model, batch, train_eval="train"):
            # Simulate slightly negative clipped logp diff (e.g., -0.05) on both math and replay rows.
            b = batch["prompt_input_ids"].size(0)
            c_lp = torch.full((b,), -0.50)
            r_lp = torch.full((b,), -0.45)
            ml, c_rew, r_rew = self.objective.margin_loss(c_lp, r_lp, 0.35)
            prefix = "eval_" if train_eval == "eval" else ""
            sft_val = torch.tensor(0.42 if train_eval == "train" else 0.55)
            metrics = {f"{prefix}sft_loss/chosen": sft_val}
            return ml.mean() + sft_val, metrics, (c_rew, r_rew)

    trainer = _FakeTrainer()
    record: dict[str, Any] = {}
    state: dict[str, Any] = {}
    finish = s21d.smpo_21d_observer(record)(trainer, state)

    assert record["header_shift"]["train"]["rows_shifted"] == 2
    assert record["header_shift"]["eval"]["rows_shifted"] == 1
    assert trainer.train_dataset[0]["prompt_input_ids"][-3:] == list(s21d.MODEL_HEADER_IDS)
    assert trainer.train_dataset[0]["chosen_input_ids"] == [50, 51]

    # Step 1: pure math row
    b_math = _collate_smpo_mirror([trainer.train_dataset[0]], pad_token_id=0)
    loss_m, metrics_m, _ = trainer.get_batch_loss_metrics(None, b_math, "train")
    assert metrics_m["math_pair_fraction"] == 1.0
    assert metrics_m["replay_row_fraction"] == 0.0
    assert float(loss_m.item()) > 0.42  # active margin + sft

    # Step 2: pure replay row
    b_rep = _collate_smpo_mirror([trainer.train_dataset[1]], pad_token_id=0)
    loss_r, metrics_r, _ = trainer.get_batch_loss_metrics(None, b_rep, "train")
    assert metrics_r["math_pair_fraction"] == 0.0
    assert metrics_r["replay_row_fraction"] == 1.0
    assert abs(float(loss_r.item()) - 0.42) < 1e-6  # exact 0.0 margin + sft!

    # Eval step: pure replay row
    b_eval = _collate_smpo_mirror([trainer.eval_dataset[0]], pad_token_id=0)
    loss_e, metrics_e, _ = trainer.get_batch_loss_metrics(None, b_eval, "eval")
    assert abs(float(loss_e.item()) - 0.55) < 1e-6

    train_wm = trainer._stored_metrics["train"].compute()
    assert train_wm["math_active_margin_rate"] == 1.0
    assert train_wm["math_margin_loss"] > 0.0
    assert abs(train_wm["sft_loss/math"] - 0.42) < 1e-6
    assert abs(train_wm["sft_loss/replay"] - 0.42) < 1e-6
    assert record["runtime_counters"]["max_replay_masked_margin_loss"] == 0.0
    assert record["runtime_counters"]["max_replay_raw_margin_loss"] > 0.0

    finish()
    assert isinstance(trainer.objective, obj_mod.SMPOObjective)


# --- 6. Modal Runner Command Builder & Timeout Guard Tests ------------------------------------------------------


def test_modal_smpo_21d_app_timeouts_and_commands():
    assert m21d.APP_NAME == "edgethink-21d-smpo"
    assert m21d.PREFLIGHT_TIMEOUT_S <= 35 * 60
    assert m21d.TRAIN_LEG_TIMEOUT_S <= 35 * 60
    assert m21d.GATE_TIMEOUT_S <= 35 * 60
    assert m21d.HEALTH_TIMEOUT_S <= 35 * 60

    pf = m21d.preflight_smoke_commands("r1")
    assert len(pf) == 1 and "preflight-smoke" in pf[0]

    leg1 = m21d.smpo_train_commands("r1", stop_at_step=50, run_gate=True)
    assert len(leg1) == 2
    assert "--stop-at-step" in leg1[0] and "50" in leg1[0]
    assert "gate" in leg1[1] and "/mnt/halo/runs/smpo_21d_arm_b_step350/checkpoint-50" in leg1[1]

    leg2 = m21d.smpo_train_commands("r1", resume="runs/smpo_21d_arm_b_step350/checkpoint-50", stop_at_step=100)
    assert len(leg2) == 1
    assert any("resume_from_checkpoint" in tok for tok in leg2[0])

    ph = m21d.pin_and_health_commands("r1", step=150)
    joined = "\n".join(" ".join(c) for c in ph)
    assert "sft_21a_b1_shortest_natural/pinned/checkpoint-350" in joined
    assert "pilot_b1_w4_attn_down_act/pinned/checkpoint-600" in joined
    assert "checkpoints/smpo_21d_arm_b_step150" in joined


# --- 7. Scorer Strict + Relaxed Bootstrap & Duplicate Header Enrichment Tests -----------------------------------


def test_paired_bootstrap_strict_and_relaxed_and_enrichment(tmp_path: Path):
    arm_m = [{
        f"p{i}": {"tokens": 1000, "strict": 1 if i < 6 else 0, "relaxed": 1 if i < 7 else 0, "valid_format": True}
        for i in range(10)
    }]
    base_m = [{
        f"p{i}": {"tokens": 1500, "strict": 1 if i < 6 else 0, "relaxed": 1 if i < 7 else 0, "valid_format": True}
        for i in range(10)
    }]
    strict_res = s21d.paired_bootstrap_tokens_per_correct_field(arm_m, base_m, field="strict", draws=500)
    relaxed_res = s21d.paired_bootstrap_tokens_per_correct_field(arm_m, base_m, field="relaxed", draws=500)
    assert strict_res["arm_pooled"] == pytest.approx(10000 / 6)
    assert strict_res["base_pooled"] == pytest.approx(15000 / 6)
    assert strict_res["relative"] == pytest.approx(-1 / 3)
    assert relaxed_res["arm_pooled"] == pytest.approx(10000 / 7)
    assert relaxed_res["relative"] == pytest.approx(-1 / 3)

    # Enrich seed record test
    run_dir = tmp_path / "seed0"
    run_dir.mkdir()
    comps = [
        {"id": "dev_math::p0", "text": f"{MODEL_TURN_PREFIX}{THOUGHT_PREFIX}ok{CHANNEL_END} \\boxed{{1}}", "truncated": False},
        {"id": "dev_math::p1", "text": f"{THOUGHT_PREFIX}no close", "truncated": False},
        {"id": "ifeval::i0", "text": f"hello {MODEL_TURN_PREFIX}world", "truncated": False},
    ]
    (run_dir / "completions.jsonl").write_text("\n".join(json.dumps(x) for x in comps) + "\n", encoding="utf-8")
    seed_rec = {
        "dir": str(run_dir),
        "metrics": {},
        "per_item": {
            "dev_math": {
                "p0": {"tokens": 100, "strict": 1, "relaxed": 1, "valid_format": True},
                "p1": {"tokens": 200, "strict": 0, "relaxed": 1, "valid_format": False},
            }
        },
    }
    enriched = s21d.enrich_seed_record(seed_rec)
    assert enriched["metrics"]["tokens_per_correct_relaxed"] == pytest.approx(150.0)
    assert enriched["metrics"]["duplicate_model_header_by_suite"] == {"dev_math": 1, "ifeval": 1}
    assert enriched["metrics"]["duplicate_model_header_at_pos0"] == 1
    assert enriched["metrics"]["dev_math_incomplete_reasoning"] == pytest.approx(0.5)
    assert enriched["metrics"]["dev_math_premature_or_unboxed_non_trunc"] == pytest.approx(0.5)
