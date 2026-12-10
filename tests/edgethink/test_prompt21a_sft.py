"""Prompt 21A unit tests: matched SFT recipe parity, declared Halo keys, dry-run validation,
over-length row strictly in (8192, 9216), eval-loss jump/absolute guards, and dedicated Modal runner."""

from __future__ import annotations

import ast
import collections
import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest
import transformers

REPO = Path(__file__).resolve().parents[2]
HALO = REPO / "halo"
RECIPES = REPO / "configs" / "edgethink" / "recipes"
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import gate12_probe as probe  # noqa: E402
import launcher_common as common  # noqa: E402
import modal_sft_21a as modal_21a  # noqa: E402
import sft_21a_gate_and_score as gate21a  # noqa: E402
import train_sft  # noqa: E402

RANDOM_RECIPE = RECIPES / "sft_b1_21a_random_correct.yaml"
SHORTEST_RECIPE = RECIPES / "sft_b1_21a_shortest_natural.yaml"
B1_SNAP_SHA = "33ed86c4f08f85c9de1c6db06a94ca064e2a798bc849fb37476048e99c9bd96f"
B1_CKPT = "/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
TRL_OWNED_KEYS = {"model_name_or_path", "attn_implementation", "max_length", "packing", "padding_free"}


def _declared_fields(*relatives: str) -> set[str]:
    names = set()
    for relative in relatives:
        source = (HALO / relative).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ClassDef):
                names |= {item.target.id for item in node.body if isinstance(item, ast.AnnAssign)}
    return names


def _known_sft_keys() -> set[str]:
    hf = {field.name for field in dataclasses.fields(transformers.TrainingArguments)}
    return _declared_fields("configs/script_arguments.py", "configs/parallelism_arguments.py", "configs/sft.py") | hf | TRL_OWNED_KEYS


def test_the_two_21a_recipes_differ_only_in_dataset_and_output_dir_and_match_locked_contract():
    rand_halo, rand_edge = common.load_recipe(RANDOM_RECIPE)
    short_halo, short_edge = common.load_recipe(SHORTEST_RECIPE)
    assert rand_edge == short_edge
    diff_keys = sorted(k for k in set(rand_halo) | set(short_halo) if rand_halo.get(k) != short_halo.get(k))
    assert diff_keys == ["dataset", "output_dir"]

    known = _known_sft_keys()
    assert sorted(set(rand_halo) - known) == []
    assert sorted(set(short_halo) - known) == []

    assert rand_edge["stage"] == "sft"
    assert rand_edge["start_checkpoint"] == B1_CKPT == rand_halo["model_name_or_path"]
    assert rand_edge["start_snap_sha256"] == B1_SNAP_SHA
    assert rand_edge["exploratory_quantizer"] == "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"

    expected_shared = {
        "attn_implementation": "sdpa",
        "use_liger_kernel": False,
        "train_on_completions_only": True,
        "assistant_message_template": "<|turn>model\n",
        "chat_template": "configs/edgethink/gemma4_edgethink_train.jinja",
        "force_chat_template": True,
        "conversation_field": "messages",
        "tools_field": "tools",
        "max_length": 9216,
        "packing": False,
        "padding_free": False,
        "gradient_checkpointing": True,
        "remove_unused_columns": False,
        "bf16_optimizer": True,
        "save_only_model": False,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_steps": 350,
        "learning_rate": 2.5e-06,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 18,
        "adam_beta2": 0.999,
        "max_grad_norm": 1.0,
        "weight_decay": 0.0,
        "seed": 42,
        "eval_strategy": "steps",
        "eval_steps": 50,
        "eval_on_start": True,
        "per_device_eval_batch_size": 2,
        "save_strategy": "steps",
        "save_steps": 175,
        "save_total_limit": 2,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
    }
    assert {k: rand_halo[k] for k in expected_shared} == expected_shared
    assert rand_halo["dataset"] == ["/mnt/halo/datasets/sft_efficiency_20a/random_correct_sft/dataset"]
    assert short_halo["dataset"] == ["/mnt/halo/datasets/sft_efficiency_20a/shortest_natural_sft/dataset"]
    assert rand_halo["output_dir"] == "/mnt/halo/runs/sft_21a_b1_random_correct"
    assert short_halo["output_dir"] == "/mnt/halo/runs/sft_21a_b1_shortest_natural"


def test_train_sft_dry_run_config_passes_on_both_21a_recipes(capsys):
    for recipe in (RANDOM_RECIPE, SHORTEST_RECIPE):
        assert train_sft.main([str(recipe), "--dry-run-config"]) == 0
        out = capsys.readouterr().out
        assert "dry run: the recipe is valid; nothing was loaded" in out
        assert B1_SNAP_SHA in out


def test_eval_loss_jump_guard_aborts_on_jump_and_persists_baseline_across_resume(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    state: dict = {}

    def run_eval_events(eval_events, *, abort_above=None, abort_jump=None):
        callbacks = []
        trainer = types.SimpleNamespace(
            add_callback=lambda cb: callbacks.append(cb),
            save_model=lambda p: Path(p).mkdir(parents=True, exist_ok=True),
            state=types.SimpleNamespace(global_step=0),
            args=types.SimpleNamespace(output_dir=str(output_dir), save_strategy="steps", save_steps=175),
        )
        run_state: dict = {}

        def fake_original(tr):
            for step, loss in eval_events:
                tr.state.global_step = step
                ctrl = types.SimpleNamespace(should_training_stop=False, should_save=False)
                for cb in callbacks:
                    if hasattr(cb, "on_evaluate"):
                        cb.on_evaluate(tr.args, tr.state, ctrl, metrics={"eval_loss": loss})
                if ctrl.should_training_stop:
                    break

        wrapped = common.staged_runner(
            run_state, abort_above_eval_loss=abort_above, abort_eval_loss_jump=abort_jump
        )(fake_original)
        wrapped(trainer)
        return run_state

    # Leg 1: step 0 = 0.50, step 50 = 0.48 -> healthy, writes edgethink_eval_baseline.json.
    s1 = run_eval_events([(0, 0.50), (50, 0.48)], abort_jump=0.25)
    assert "aborted" not in s1 and s1["step0_eval_loss"] == pytest.approx(0.50)
    assert (output_dir / common.EVAL_BASELINE_FILE).is_file()

    # Leg 2 (resumed): reloads step0 = 0.50 from disk; step 200 = 0.76 (> 0.50 + 0.25) -> aborts!
    s2 = run_eval_events([(175, 0.49), (200, 0.76)], abort_jump=0.25)
    assert s2["step0_eval_loss"] == pytest.approx(0.50)
    assert "jumped above step-0 baseline" in s2["aborted"]

    # Absolute threshold guard mirrors train_qad.py.
    s3 = run_eval_events([(0, 0.50), (50, 0.90)], abort_above=0.80)
    assert "is above 0.8000" in s3["aborted"]


def test_over_length_synthetic_row_builder_lands_strictly_between_8192_and_9216():
    """Closes Prompt #20a's preflight design slip: guarantees a row strictly in (8192, 9216) tokens."""
    from evaluation.gemma4_tokenizer import BOS, EOS, LocalGemma4Tokenizer, compile_chat_template  # noqa: PLC0415

    template = (REPO / "configs" / "edgethink" / "gemma4_edgethink_train.jinja").read_text(encoding="utf-8").replace("\r\n", "\n")
    compiled = compile_chat_template(template)
    tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)

    base_row = {
        "id": "synthetic/1",
        "category": "math",
        "source": "test",
        "messages": json.dumps([
            {"role": "user", "content": "Solve x + 1 = 2."},
            {"role": "assistant", "reasoning_content": "We subtract one from both sides to isolate x cleanly. ", "content": "\\boxed{1}"},
        ]),
        "tools": None,
    }

    def count_tokens(row):
        rendered = compiled.render(
            messages=json.loads(row["messages"]), tools=None, add_generation_prompt=False, bos_token=BOS, eos_token=EOS
        )
        return len(tokenizer.encode(rendered))

    between_row, between_tok = gate21a.build_exact_length_row(
        base_row, count_tokens, low_exclusive=8192, high_inclusive=9216, target=8700
    )
    over_row, over_tok = gate21a.build_exact_length_row(
        base_row, count_tokens, low_exclusive=9216, high_inclusive=11000, target=9700
    )
    assert 8192 < between_tok <= 9216
    assert over_tok > 9216
    assert (between_tok <= 8192) is False and (between_tok <= 9216) is True
    assert (over_tok <= 8192) is False and (over_tok <= 9216) is False


def test_modal_21a_runner_commands_and_explicit_timeouts():
    assert modal_21a.APP_NAME == "edgethink-21a-sft"
    assert modal_21a.TRAIN_LEG_TIMEOUT_S == 30 * 60
    assert modal_21a.PRECHECK_TIMEOUT_S == 15 * 60
    assert modal_21a.HEALTH_TIMEOUT_S == 20 * 60

    cmds_a = modal_21a.sft_train_commands("r1", "random", stop_at_step=175, run_gate175=True)
    assert len(cmds_a) == 2
    assert cmds_a[0][2].endswith("sft_b1_21a_random_correct.yaml")
    assert "--stop-at-step" in cmds_a[0] and "175" in cmds_a[0]
    assert "--abort-if-eval-loss-jump-above" in cmds_a[0] and "0.25" in cmds_a[0]
    assert "gate175" in cmds_a[1]

    cmds_res = modal_21a.sft_train_commands(
        "r2", "shortest", resume="runs/sft_21a_b1_shortest_natural/checkpoint-175", batch_fallback=True
    )
    assert len(cmds_res) == 1
    assert any("checkpoint-175" in arg for arg in cmds_res[0])
    assert any("per_device_train_batch_size=1" in arg for arg in cmds_res[0])

    ph = modal_21a.pin_and_health_commands("r3", "both")
    assert any("sft_21a_b1_random_correct/pinned/checkpoint-350" in " ".join(c) for c in ph)
    assert any("sft_21a_b1_shortest_natural/pinned/checkpoint-350" in " ".join(c) for c in ph)
    assert any("pilot_b1_w4_attn_down_act/pinned/checkpoint-600" in " ".join(c) for c in ph)
