"""Prompt 22E: the SFT launcher's opt-in mask of the assistant turn header.

Halo does not import here: its SFT script is read by AST for the names the patch relies on, and a stand-in script
calls the patched names in Halo's order with a collator that labels rows as Halo's padded completion-only one does.
"""

from __future__ import annotations

import ast
import collections
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
RECIPES = REPO / "configs" / "edgethink" / "recipes"
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import gate12_probe as probe  # noqa: E402
import launcher_common as common  # noqa: E402
import train_qad_21b2 as qad21b2  # noqa: E402
import train_sft  # noqa: E402

SFT_RECIPE = RECIPES / "sft_b1_21a_shortest_natural.yaml"
TOY_QUANTIZER = {**common.QUANTIZER, "expected_wrapped_linears": 24}
HEADER = list(qad21b2.GEMMA4_MODEL_HEADER_IDS)
IGNORE = -100
PAD = 0
VOCAB = 5000


def _row(*turns: tuple[list[int], list[int]]) -> list[int]:
    """``<bos>`` then, per turn, user tokens, the assistant header and the completion with its end of turn."""
    ids = [2]
    for user, completion in turns:
        ids += [105, 2364, 107, *user, 106, 107, *HEADER, *completion, 106, 107]
    return ids


ROWS = [
    _row(([11, 12, 13], [21, 22, 23, 24])),
    _row(([14], [25, 26]), ([15, 16], [27, 28, 29])),          # two assistant turns
    _row(([17, 18], [31, *HEADER, 32])),                        # the header's ids inside a completion
]
SPANS = 4


class DataCollatorForCompletionOnlyLM:
    """Pads to the longest row and supervises each assistant turn from its header on, header included, as Halo's
    collator of this name does under its padded span policy."""

    required_dataset_columns = ("input_ids",)

    def torch_call(self, examples):
        width = max(len(example["input_ids"]) for example in examples)
        input_ids = torch.full((len(examples), width), PAD, dtype=torch.long)
        labels = torch.full((len(examples), width), IGNORE, dtype=torch.long)
        for row, example in enumerate(examples):
            ids = example["input_ids"]
            input_ids[row, : len(ids)] = torch.tensor(ids)
            position = 0
            while position < len(ids):
                opens_turn = ids[position : position + 3] == HEADER and ids[position - 2 : position] == [106, 107]
                if opens_turn:
                    end = position + 3
                    while ids[end] != 106:
                        end += 1
                    labels[row, position : end + 2] = torch.tensor(ids[position : end + 2])
                    position = end + 2
                else:
                    position += 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": (input_ids != PAD).long()}

    def __call__(self, examples, return_tensors=None):
        return self.torch_call(examples)


class _Tokenizer:
    def __init__(self, header=HEADER):
        self.header = list(header)

    def encode(self, text, add_special_tokens=False):
        assert text == train_sft.GEMMA4_MODEL_TURN and add_special_tokens is False
        return list(self.header)


def _toy_loss(batch) -> torch.Tensor:
    """Next-token cross-entropy of a fixed random bigram table over the supervised positions."""
    table = torch.randn((VOCAB, 64), generator=torch.Generator().manual_seed(3))
    logits = table[batch["input_ids"][:, :-1]] @ table[:64].T
    targets = batch["labels"][:, 1:].clone()
    targets[targets >= 64] = targets[targets >= 64] % 64
    return F.cross_entropy(logits.reshape(-1, 64), targets.reshape(-1), ignore_index=IGNORE)


def _stand_in_script(log: dict, tmp_path: Path, *, masks_completions: bool = True, workers: int = 0):
    """A script with the names ``train_sft`` patches, calling them the way Halo's ``sft.py`` does."""
    module = types.ModuleType("fake_sft_script")
    policy_load = collections.namedtuple("PolicyLoad", ["model", "processing_class", "tokenizer", "is_vlm"])
    module.load_policy_model = lambda *a, **k: policy_load(
        probe.build_toy_probe_model(0).model, "proc", log.get("tokenizer", _Tokenizer()), False
    )
    module.with_distributed_teardown = lambda main: main

    def _flat_text_collator(
        args, sft_config, tokenizer, parallelism_config, hf_config, generation_config, *, packs_rows,
        masks_completions,
    ):  # fmt: skip
        log["collator_call"] = (packs_rows, masks_completions)
        log["base"] = log.get("base_factory", DataCollatorForCompletionOnlyLM)()
        return log["base"]

    def run_trainer(trainer, context, **kwargs):
        batch = trainer.data_collator([{"input_ids": ids} for ids in ROWS])
        log["batch"] = batch
        log["loss"] = float(_toy_loss(batch))

    def main():
        policy = module.load_policy_model("context", "config")
        sft_config = types.SimpleNamespace(dataloader_num_workers=workers)
        collator = module._flat_text_collator(
            "args", sft_config, policy.tokenizer, "parallelism", "hf_config", "generation_config",
            packs_rows=False, masks_completions=masks_completions,
        )  # fmt: skip
        log["handed_to_trainer"] = collator
        trainer = types.SimpleNamespace(
            add_callback=lambda callback: None,
            data_collator=collator,
            state=types.SimpleNamespace(global_step=0),
            args=types.SimpleNamespace(output_dir=str(tmp_path / "sft"), save_strategy="steps", save_steps=2),
        )
        module.run_trainer(trainer, "context", method_name="SFT")

    module._flat_text_collator, module.run_trainer, module.main = _flat_text_collator, run_trainer, main
    return module


def _run(log: dict, tmp_path: Path, *, mask: bool, **script) -> dict:
    halo, _ = common.load_recipe(SFT_RECIPE)
    plan = {"stage": "sft", "halo_script": train_sft.SFT_SCRIPT, "quantizer": TOY_QUANTIZER,
            "output_dir": str(tmp_path / "sft")}  # fmt: skip
    if mask:
        plan[train_sft.MASK_HEADER_KEY] = True
    module = _stand_in_script(log, tmp_path, **script)
    log["module"], log["original"] = module, module._flat_text_collator
    return train_sft.run_halo_script(
        {**halo, "model_name_or_path": str(tmp_path / "base")}, plan, [], module=module,
        enable_attn=lambda: {"changed": True},
    )  # fmt: skip


def test_the_recipe_opts_in_with_a_boolean_and_shipped_recipes_stay_unmasked():
    halo, edge = common.load_recipe(SFT_RECIPE)
    plain = train_sft.validate_sft_recipe(halo, edge)
    assert train_sft.MASK_HEADER_KEY not in plain and train_sft.MASK_HEADER_PATCH not in plain["runtime_patches"]
    masked = train_sft.validate_sft_recipe(halo, {**edge, train_sft.MASK_HEADER_KEY: True})
    assert masked[train_sft.MASK_HEADER_KEY] is True
    assert masked["runtime_patches"] == [*plain["runtime_patches"], train_sft.MASK_HEADER_PATCH]
    assert {key: value for key, value in masked.items() if key not in (train_sft.MASK_HEADER_KEY, "runtime_patches")} \
        == {key: value for key, value in plain.items() if key != "runtime_patches"}
    off = train_sft.validate_sft_recipe(halo, {**edge, train_sft.MASK_HEADER_KEY: False})
    assert off == plain
    with pytest.raises(common.RecipeError, match="must be true or false"):
        train_sft.validate_sft_recipe(halo, {**edge, train_sft.MASK_HEADER_KEY: "yes"})
    for recipe in sorted(RECIPES.glob("sft_*.yaml")):
        assert train_sft.MASK_HEADER_KEY not in common.load_recipe(recipe)[1], recipe.name


def test_halos_sft_script_builds_its_text_collator_through_the_name_the_patch_replaces():
    tree = ast.parse((REPO / train_sft.SFT_SCRIPT).read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    builder = functions["_flat_text_collator"]
    assert [arg.arg for arg in builder.args.args][:3] == ["args", "sft_config", "tokenizer"]
    assert "masks_completions" in [arg.arg for arg in builder.args.kwonlyargs]

    def calls(function: ast.FunctionDef, name: str) -> list[ast.Call]:
        return [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
        ]  # fmt: skip

    # The text route reads the module global at call time, so the launcher's replacement is what it calls.
    (text_call,) = calls(functions["_prepare_text_data"], "_flat_text_collator")
    assert [ast.unparse(arg) for arg in text_call.args[:3]] == ["args", "sft_config", "tokenizer"]
    assert "masks_completions" in [keyword.arg for keyword in text_call.keywords]
    (trainer_call,) = calls(functions["main"], "DistributedSFTTrainer")
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in trainer_call.keywords}["data_collator"] == "collator"
    assert calls(functions["main"], "_prepare_text_data")
    # Halo's collator guards test for the packing and flattening classes only; the wrapper is neither.
    rules = (REPO / "halo" / "trainers" / "construction" / "trainer_rules.py").read_text(encoding="utf-8")
    guard = ast.get_source_segment(
        rules, next(n for n in ast.parse(rules).body if getattr(n, "name", "") == "reject_multi_document_collator")
    )
    assert "DataCollatorWithPacking | DataCollatorWithFlattening" in guard and "return" in guard
    assert train_sft.REQUIRED_SFT["packing"] is False and train_sft.REQUIRED_SFT["padding_free"] is False


def test_the_masked_run_ignores_every_turn_header_and_nothing_else(tmp_path):
    plain_log, masked_log = {}, {}
    plain_state = _run(plain_log, tmp_path / "plain", mask=False)
    masked_state = _run(masked_log, tmp_path / "masked", mask=True)

    assert plain_log["handed_to_trainer"] is plain_log["base"] and "header_masking_stats" not in plain_state
    wrapper = masked_log["handed_to_trainer"]
    assert isinstance(wrapper, qad21b2.HeaderMaskingCollator) and wrapper.base_collator is masked_log["base"]
    assert masked_log["collator_call"] == (False, True)
    assert masked_log["module"]._flat_text_collator is masked_log["original"]      # restored after the run
    assert wrapper.required_dataset_columns == ("input_ids",)                        # Halo reads this off the collator

    base, masked = plain_log["batch"], masked_log["batch"]
    assert torch.equal(base["input_ids"], masked["input_ids"])
    assert torch.equal(base["attention_mask"], masked["attention_mask"])
    changed = base["labels"] != masked["labels"]
    assert int(changed.sum()) == 3 * SPANS and bool((masked["labels"][changed] == IGNORE).all())
    for row, ids in enumerate(ROWS):
        starts = [i for i in range(len(ids)) if ids[i : i + 3] == HEADER and ids[i - 2 : i] == [106, 107]]
        for start in starts:
            assert base["labels"][row, start : start + 3].tolist() == HEADER              # Halo supervises it
            assert masked["labels"][row, start : start + 3].tolist() == [IGNORE] * 3
            assert masked["labels"][row, start + 3] == ids[start + 3] != IGNORE           # first completion token
        assert int(changed[row].sum()) == 3 * len(starts)
    # The header's ids inside a completion are content: still supervised.
    inside = ROWS[2].index(31) + 1
    assert masked["labels"][2, inside : inside + 3].tolist() == HEADER
    assert masked_state["header_masking_stats"] == {
        "batches": 1, "spans_checked": SPANS, "headers_masked": SPANS, "tokens_masked": 3 * SPANS,
    }  # fmt: skip
    assert abs(masked_log["loss"] - plain_log["loss"]) > 1e-3                        # the loss sees the mask
    supervised = lambda batch: int((batch["labels"] != IGNORE).sum())  # noqa: E731
    assert supervised(base) - supervised(masked) == 3 * SPANS


def test_the_patch_refuses_what_it_cannot_mask(tmp_path):
    with pytest.raises(RuntimeError, match="needs the completion-only collator"):
        _run({}, tmp_path / "a", mask=True, masks_completions=False)
    with pytest.raises(RuntimeError, match="dataloader_num_workers is 2"):
        _run({}, tmp_path / "b", mask=True, workers=2)
    with pytest.raises(ValueError, match=r"encodes '<\|turn>model\\n' as \[105, 4368\]"):
        _run({"tokenizer": _Tokenizer([105, 4368])}, tmp_path / "c", mask=True)

    class DataCollatorForCompletionOnlyLMWithPacking(DataCollatorForCompletionOnlyLM):
        pass

    with pytest.raises(RuntimeError, match="built DataCollatorForCompletionOnlyLMWithPacking"):
        _run({"base_factory": DataCollatorForCompletionOnlyLMWithPacking}, tmp_path / "d", mask=True)


def test_a_masked_plan_whose_script_never_builds_the_text_collator_raises(tmp_path):
    log: dict = {}
    module = _stand_in_script(log, tmp_path)
    module.main = lambda: module.run_trainer(
        types.SimpleNamespace(
            add_callback=lambda callback: None, data_collator=DataCollatorForCompletionOnlyLM(),
            state=types.SimpleNamespace(global_step=0),
            args=types.SimpleNamespace(output_dir=str(tmp_path / "sft"), save_strategy="steps", save_steps=2),
        ),
        module.load_policy_model("context", "config"),
    )  # fmt: skip
    halo, _ = common.load_recipe(SFT_RECIPE)
    plan = {"stage": "sft", "halo_script": train_sft.SFT_SCRIPT, "quantizer": TOY_QUANTIZER,
            "output_dir": str(tmp_path / "sft"), train_sft.MASK_HEADER_KEY: True}  # fmt: skip
    with pytest.raises(RuntimeError, match="never called _flat_text_collator"):
        train_sft.run_halo_script(
            {**halo, "model_name_or_path": str(tmp_path / "base")}, plan, [], module=module,
            enable_attn=lambda: {"changed": True},
        )  # fmt: skip


@pytest.mark.parametrize(
    "stats, code",
    [
        ({"batches": 2, "spans_checked": 8, "headers_masked": 8, "tokens_masked": 24}, 0),
        ({"batches": 2, "spans_checked": 8, "headers_masked": 7, "tokens_masked": 21}, 1),
        ({"batches": 0, "spans_checked": 0, "headers_masked": 0, "tokens_masked": 0}, 1),
    ],
)
def test_the_run_report_fails_when_a_supervised_span_kept_its_header(stats, code, capsys):
    state = {"manifest": {"wrap": {"num_wrapped_modules": 258}}, "final_step": 2, "final_checkpoint": "ckpt",
             "header_masking_stats": stats}  # fmt: skip
    assert train_sft.report_run(state) == code
    assert "assistant headers masked" in capsys.readouterr().out
    assert train_sft.report_run({key: value for key, value in state.items() if key != "header_masking_stats"}) == 0
