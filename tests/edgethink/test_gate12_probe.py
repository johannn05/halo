"""CPU tests for ``scripts/edgethink/gate12_probe.py``.

The repository checks run against throwaway git repositories; the model, sync,
resume and packing probes run on the script's toy model (``--cpu-toy``). Each
probe is also driven into a failure it is meant to catch.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from integrations.halo import SnappingSender
from quantization import snap_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "edgethink" / "gate12_probe.py"
MANIFEST = REPO_ROOT / "configs" / "edgethink" / "precision_manifest.json"

_spec = importlib.util.spec_from_file_location("gate12_probe", SCRIPT)
probe = importlib.util.module_from_spec(_spec)
sys.modules["gate12_probe"] = probe
_spec.loader.exec_module(probe)

PASS, FAIL, WARN, SKIP = probe.PASS, probe.FAIL, probe.WARN, probe.SKIP


def by_name(checks):
    names = [check.name for check in checks]
    assert len(names) == len(set(names)), "duplicate check names"
    return {check.name: check for check in checks}


def failed(checks):
    return sorted(check.name for check in checks if check.status == FAIL)


# ---------------------------------------------------------------------------
# check-env: repository compliance on a throwaway repository
# ---------------------------------------------------------------------------


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=probe-test", "-c", "user.email=probe@test.invalid",
               "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *args]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A miniature competition checkout: a base commit with Halo's files and its own symlink, then one commit of
    ours that records the base."""
    root = tmp_path / "checkout"
    (root / "competition").mkdir(parents=True)
    git(tmp_path, "init", "-q", str(root))
    for name, text in {
        "AGENTS.md": "rules\n",
        "CLAUDE.md": "rulebook\n",
        "pyproject.toml": '[project]\nname = "halo"\nversion = "1.3.0"\n',
        "uv.lock": "lock\n",
        ".gitignore": "*.log\n",
        "competition/submission.yaml": 'schema: 1\nbase_commit: ""\nfinal_review: false\n',
    }.items():
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    git(root, "add", "-A")
    blob = subprocess.run(
        ["git", "-C", str(root), "hash-object", "-w", "--stdin"], input="../skills", text=True, capture_output=True
    ).stdout.strip()
    git(root, "update-index", "--add", "--cacheinfo", f"120000,{blob},.claude/skills")  # Halo's own symlink
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD")
    (root / "competition" / "submission.yaml").write_text(
        f'schema: 1\nbase_commit: "{base}"\nfinal_review: false\n', encoding="utf-8", newline="\n"
    )
    (root / "ours.py").write_text("print('ours')\n", encoding="utf-8", newline="\n")
    git(root, "add", "competition/submission.yaml", "ours.py")
    git(root, "commit", "-q", "-m", "ours")
    exclude = root / ".git" / "info" / "exclude"
    exclude.write_text(exclude.read_text() + "CLAUDE.local.md\nlogs/\nartifacts/\n")
    return root, base


def test_clean_repository_passes_every_compliance_check(repo):
    root, base = repo
    assert probe.read_base_commit(root) == base
    assert [c.status for c in probe.check_base_commit(root, base)] == [PASS]
    checks = by_name(probe.check_repository_compliance(root, base))
    assert {name: check.status for name, check in checks.items()} == {
        "no_new_symlinks": PASS,
        "no_submodules": PASS,
        "no_nested_git": PASS,
        "no_file_over_10mb": PASS,
        "size_under_100mb": PASS,
        "protected_files_unmodified": PASS,
        "gitignore_unmodified": PASS,
        "local_only_paths": PASS,
        "no_obvious_secrets": PASS,
        "final_review_not_set": PASS,
    }
    assert "1 of Halo's own" in checks["no_new_symlinks"].detail  # the inherited symlink is not ours to remove


def test_base_commit_integrity(repo):
    root, base = repo
    other = git(root, "rev-parse", "HEAD")
    assert probe.check_base_commit(root, other)[0].status == FAIL                 # recorded value differs
    assert "expected" in probe.check_base_commit(root, other)[0].detail
    manifest = root / "competition" / "submission.yaml"
    manifest.write_text(manifest.read_text().replace(base, "0" * 40))
    assert probe.check_base_commit(root, "0" * 40)[0].status == FAIL              # not a commit here
    manifest.write_text("schema: 1\nfinal_review: false\n")
    assert probe.read_base_commit(root) is None
    assert probe.check_base_commit(root, base)[0].status == FAIL                  # line removed
    # A commit that exists but is not an ancestor of HEAD.
    manifest.write_text(f'schema: 1\nbase_commit: "{base}"\nfinal_review: false\n')
    git(root, "checkout", "-q", "--orphan", "elsewhere")
    git(root, "commit", "-q", "-m", "unrelated root")
    assert "not an ancestor" in probe.check_base_commit(root, base)[0].detail


def test_each_compliance_violation_is_caught(repo):
    root, base = repo

    def statuses() -> dict[str, str]:
        return {name: check.status for name, check in by_name(probe.check_repository_compliance(root, base)).items()}

    # Every violation at once, staged or in the working tree.
    blob = git(root, "rev-parse", "HEAD:ours.py")
    git(root, "update-index", "--add", "--cacheinfo", f"120000,{blob},link-to-ours")
    git(root, "update-index", "--add", "--cacheinfo", f"160000,{base},vendored")
    (root / "third_party" / "lib" / ".git").mkdir(parents=True)
    (root / "artifacts" / "clone" / ".git").mkdir(parents=True)          # ignored locally: not a finding
    (root / "weights.bin").write_bytes(bytes(probe.MAX_FILE_BYTES + 1))
    git(root, "add", "weights.bin")
    (root / "pyproject.toml").write_text('[project]\nname = "halo"\nversion = "1.3.0"\nextra = 1\n')
    (root / ".gitignore").write_text("*.log\nlogs/\n")
    (root / "logs").mkdir()
    (root / "logs" / "run.txt").write_text("x")
    git(root, "add", "-f", "logs/run.txt")
    (root / "notes.txt").write_text("token = " + "hf_" + "A" * 34 + "\n")
    git(root, "add", "notes.txt")
    manifest = root / "competition" / "submission.yaml"
    manifest.write_text(manifest.read_text().replace("final_review: false", "final_review: true"))

    checks = by_name(probe.check_repository_compliance(root, base))
    assert {name: check.status for name, check in checks.items()} == {
        "no_new_symlinks": FAIL,
        "no_submodules": FAIL,
        "no_nested_git": FAIL,
        "no_file_over_10mb": FAIL,
        "size_under_100mb": PASS,
        "protected_files_unmodified": FAIL,     # an uncommitted edit counts
        "gitignore_unmodified": FAIL,
        "local_only_paths": FAIL,
        "no_obvious_secrets": FAIL,
        "final_review_not_set": WARN,
    }
    assert "link-to-ours" in checks["no_new_symlinks"].detail and ".claude/skills" not in checks["no_new_symlinks"].detail
    assert "third_party/lib/.git" in checks["no_nested_git"].detail and "artifacts" not in checks["no_nested_git"].detail
    assert "pyproject.toml" in checks["protected_files_unmodified"].detail
    leak = checks["no_obvious_secrets"]
    assert "notes.txt" in leak.detail and "hf_" not in leak.detail       # the value is never echoed

    # Undo all of it: the repository is clean again.
    for path in ("link-to-ours", "vendored"):
        git(root, "update-index", "--force-remove", path)
    git(root, "rm", "-q", "--cached", "weights.bin", "logs/run.txt", "notes.txt")
    for path in ("third_party", "logs"):
        shutil.rmtree(root / path)
    (root / "notes.txt").unlink()
    git(root, "checkout", "--", "pyproject.toml", ".gitignore", "competition/submission.yaml")
    clean = statuses()
    assert clean.pop("no_file_over_10mb") == WARN                         # the large file is still there, untracked
    assert set(clean.values()) == {PASS}

    # History counts: a protected file edited and reverted, a large file committed and removed.
    exclude = root / ".git" / "info" / "exclude"
    exclude.write_text(exclude.read_text().replace("artifacts/\n", ""))
    shutil.rmtree(root / "artifacts")
    (root / "AGENTS.md").write_text("our rules\n")
    git(root, "add", "weights.bin", "AGENTS.md")
    git(root, "commit", "-q", "-m", "edit AGENTS.md, add a large file")
    (root / "AGENTS.md").write_text("rules\n")
    git(root, "rm", "-q", "weights.bin")
    git(root, "commit", "-q", "-am", "revert both")
    checks = by_name(probe.check_repository_compliance(root, base))
    assert checks["protected_files_unmodified"].status == FAIL and "AGENTS.md" in checks["protected_files_unmodified"].detail
    assert checks["no_file_over_10mb"].status == PASS                     # gone from the tree,
    assert f"{probe.MAX_FILE_BYTES:,}"[:6] in checks["size_under_100mb"].detail   # but its bytes are still counted
    assert checks["local_only_paths"].status == WARN                      # artifacts/ is no longer excluded


def test_size_limit_counts_history(repo, monkeypatch):
    root, base = repo
    (root / "blob.bin").write_bytes(b"\1" * 5000)
    git(root, "add", "blob.bin")
    git(root, "commit", "-q", "-m", "add")
    git(root, "rm", "-q", "blob.bin")
    git(root, "commit", "-q", "-m", "remove")
    monkeypatch.setattr(probe, "MAX_TOTAL_BYTES", 4000)
    check = by_name(probe.check_repository_compliance(root, base))["size_under_100mb"]
    assert check.status == FAIL  # the deleted file is no longer tracked, yet its bytes are in the history


def test_whitehalo_and_gpu_checks():
    assert probe.check_whitehalo("1.3.0", None, None).status == PASS
    assert probe.check_whitehalo(None, "1.3.0", None).status == PASS
    assert probe.check_whitehalo(None, None, "1.3.0").status == PASS          # inside the image
    assert probe.check_whitehalo(None, None, None).status == FAIL
    assert probe.check_whitehalo("1.3.1", None, None).status == FAIL
    assert probe.check_whitehalo("1.3.0", "1.2.0", None).status == FAIL       # any wrong version fails

    assert [c.status for c in probe.check_gpu(None)] == [SKIP]
    assert [c.status for c in probe.check_gpu(False)] == [SKIP]

    def gpu(**overrides):
        facts = {"system": "Linux", "machine": "x86_64", "capability": (9, 0), "device_name": "NVIDIA H100",
                 "driver": "580.65.06"}
        return by_name(probe.check_gpu(True, **{**facts, **overrides}))

    assert {c.status for c in gpu().values()} == {PASS}
    assert "Hopper" in gpu()["gpu_hopper_or_blackwell"].detail
    assert "Blackwell" in gpu(capability=(10, 0))["gpu_hopper_or_blackwell"].detail
    assert gpu(capability=(8, 9))["gpu_hopper_or_blackwell"].status == FAIL
    assert gpu(driver="575.51.03")["driver_r580_or_newer"].status == FAIL
    assert gpu(driver="590.10")["driver_r580_or_newer"].status == PASS
    assert gpu(driver=None)["driver_r580_or_newer"].status == FAIL
    assert gpu(system="Windows", machine="AMD64")["os_linux_x86_64"].status == FAIL


def test_check_env_command_exit_code_and_report(repo, tmp_path, monkeypatch, capsys):
    root, base = repo
    out = tmp_path / "env.json"
    monkeypatch.setattr(probe, "_installed_version", lambda name: "1.3.0" if name == "whitehalo" else None)
    monkeypatch.setattr(probe, "_whitehalo_cli_version", lambda: None)
    assert probe.main(["check-env", "--repo", str(root), "--base-commit", base, "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["command"] == "check-env" and report["passed"] is True
    assert {c["name"] for c in report["checks"]} >= {"whitehalo_1_3_0", "base_commit", "no_new_symlinks", "gpu"}
    assert "[PASS] base_commit" in capsys.readouterr().out

    monkeypatch.setattr(probe, "_installed_version", lambda name: None)
    assert probe.main(["check-env", "--repo", str(root), "--base-commit", base]) == 1

    # A wrong base commit fails, and the compliance checks are reported as not measured rather than skipped silently.
    monkeypatch.setattr(probe, "_installed_version", lambda name: "1.3.0")
    assert probe.main(["check-env", "--repo", str(root), "--base-commit", "f" * 40, "--out", str(out)]) == 1
    names = {c["name"]: c["status"] for c in json.loads(out.read_text())["checks"]}
    assert names["base_commit"] == FAIL and names["repository_compliance"] == FAIL


def test_this_repository_records_the_expected_base_commit():
    assert probe.read_base_commit(REPO_ROOT) == probe.EXPECTED_BASE_COMMIT == "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
    assert probe.EXPECTED_WRAPPED_LINEARS == 258 == 5 * 42 + 2 * 24
    assert probe.STOP_TOKEN_IDS == (1, 106, 50) and probe.FINAL_LOGIT_SOFTCAP == 30.0
    assert probe.TARGET_PREFIXES == ("model.language_model",)
    assert probe.CONFIDENT_LOGPROB == -1.0


# ---------------------------------------------------------------------------
# probe-model
# ---------------------------------------------------------------------------

MODEL_ARGS = {"seed": 0, "max_new_tokens": 64, "attempts": 50, "chunk_size": 7, "top_k": 16}


def test_toy_model_has_gemma4_layout():
    pm = probe.build_toy_probe_model(0)
    names = [name for name, _ in pm.model.named_modules()]
    assert "model.language_model.layers.0.self_attn.k_proj" in names
    assert "model.language_model.layers.3.self_attn.q_proj" in names
    assert "model.language_model.layers.3.self_attn.k_proj" not in names      # a KV-sharing layer
    assert pm.model.lm_head.weight is pm.model.model.language_model.embed_tokens.weight
    assert pm.expected_wrapped == 24 and pm.softcap == 30.0
    again = probe.build_toy_probe_model(0)
    assert all(torch.equal(a, b) for a, b in zip(pm.model.parameters(), again.model.parameters()))


def test_probe_model_on_the_toy_model(record_metric):
    report, checks = probe.run_model_probe(probe.build_toy_probe_model(0), **MODEL_ARGS)
    assert failed(checks) == []
    named = by_name(checks)
    assert {name: c.status for name, c in named.items() if c.status != PASS} == {
        "optimizer_halo": SKIP,                 # Halo's optimizer imports only inside its image
        "dense_tower_refusal_recorded": SKIP,   # the toy has no Halo config
    }
    assert report["wrapped_linears"] == 24 and report["trainable_params"] == 589_824
    assert report["final_norm"] is None and report["softcap"] == 30.0
    assert all(row["ended_on_stop"] for row in report["rows"])
    assert report["stop_token_grad_min"] > 0 and report["post_stop_grad_max"] == 0.0
    ours = report["optimizers"]["edgethink_adamw_bf16_fp32_moments"]
    assert ours["status"] == "ok" and ours["state_bytes"] == 2 * 4 * 589_824  # two FP32 moments per weight
    record_metric("gate12 toy: QAD loss", report["loss"])
    record_metric("gate12 toy: min |grad| at sampled stop token", report["stop_token_grad_min"])


def test_probe_model_catches_wrong_layer_count_and_broken_masking(monkeypatch):
    pm = probe.build_toy_probe_model(0)
    pm.expected_wrapped = probe.EXPECTED_WRAPPED_LINEARS
    _, checks = probe.run_model_probe(pm, **MODEL_ARGS)
    assert failed(checks) == ["wrapped_linears"]

    # A mask that also supervises padding must be caught by the post-stop gradient check.
    monkeypatch.setattr(
        probe, "build_completion_mask", lambda input_ids, *a, **k: torch.ones_like(input_ids[:, 1:], dtype=torch.bool)
    )
    _, checks = probe.run_model_probe(probe.build_toy_probe_model(0), **MODEL_ARGS)
    assert {"post_stop_padding_gradient_zero", "prompt_gradient_zero"} <= set(failed(checks))


def test_probe_model_requires_a_sampled_stop_token():
    _, checks = probe.run_model_probe(probe.build_toy_probe_model(0), **{**MODEL_ARGS, "max_new_tokens": 1, "attempts": 1})
    named = by_name(checks)
    if named["stop_token_sampled"].status == FAIL:  # a one-token, one-attempt budget rarely ends both rows
        assert "of 2 rows" in named["stop_token_sampled"].detail


def test_dense_tower_refusal_is_recorded_without_halo():
    assert probe.record_dense_tower_refusal(None)["status"] == "skipped"
    record = probe.record_dense_tower_refusal(object())
    assert record["status"] in ("halo_not_importable", "recorded")


# ---------------------------------------------------------------------------
# probe-sync
# ---------------------------------------------------------------------------


class _RecordingSender:
    def __init__(self):
        self.sent: dict[str, tuple[torch.Tensor, bool]] = {}
        self.finished = self.aborted = False
        self.scoped = None

    def scope_co_load_groups(self, names):
        self.scoped = list(names)

    def update_named_param(self, name, weights, *, owned=False):
        self.sent[name] = (weights, owned)

    def finish_weight_update(self):
        self.finished = True

    def abort_weight_update(self):
        self.aborted = True


def test_snapping_sender_sends_snapped_weights_not_master_weights():
    pm = probe.build_toy_probe_model(0)
    probe.wrap_to_w3(pm)
    layers = probe.wrapped_layers(pm.model)
    inner = _RecordingSender()
    sender = SnappingSender(inner, pm.model)
    probe.push_named_parameters(pm.model, sender)
    sender.require_complete()
    assert inner.finished and inner.scoped and sender.num_wrapped == 24 == len(sender.snapped)
    assert len(inner.sent) == len(dict(pm.model.named_parameters())) == len(sender.forwarded)

    for name, layer in layers.items():
        sent, owned = inner.sent[f"{name}.weight"]
        assert owned and sent.dtype == layer.weight.dtype
        assert torch.equal(sent, snap_weight(layer.weight).snapped_weight)
        assert not torch.equal(sent, layer.weight)                       # the master weight itself never leaves
        assert sent.untyped_storage().data_ptr() != layer.weight.untyped_storage().data_ptr()
    embed, owned = inner.sent["model.language_model.embed_tokens.weight"]
    assert not owned and embed.data_ptr() == pm.model.lm_head.weight.data_ptr()  # frozen tensors pass through

    # Recognised by storage under a hub name that differs from the module path.
    renamed = SnappingSender(_RecordingSender(), pm.model)
    first = next(iter(layers.values()))
    renamed.update_named_param("language_model.model.layers.0.self_attn.q_proj.weight", first.weight.data)
    assert list(renamed.snapped.values()) == [1]

    # A push that skips a layer, or sends one twice, does not pass.
    with pytest.raises(RuntimeError, match="snapped 1 of 24"):
        renamed.require_complete()
    probe.push_named_parameters(pm.model, sender)
    with pytest.raises(RuntimeError, match="sent more than once"):
        sender.require_complete()
    sender.abort_weight_update()
    assert inner.aborted
    with pytest.raises(ValueError, match="nothing to snap"):
        SnappingSender(_RecordingSender(), probe.build_toy_probe_model(0).model)


def _sync(engine_kwargs=None, engine_cls=None, **probe_kwargs):
    pm = probe.build_toy_probe_model(0)
    engine = (engine_cls or probe.ToyNamedTensorEngine)(probe.build_toy_probe_model(0), **(engine_kwargs or {}))
    row = probe.toy_sync_row(pm, 0)
    probe.wrap_to_w3(pm)
    before = {name: layer.weight.clone() for name, layer in probe.wrapped_layers(pm.model).items()}
    report, checks = probe.run_sync_probe(pm, engine, row, **probe_kwargs)
    after = probe.wrapped_layers(pm.model)
    assert all(torch.equal(before[name], after[name].weight) for name in before), "master weights were not restored"
    return report, checks


def test_probe_sync_healthy_engine(record_metric):
    report, checks = _sync()
    assert failed(checks) == []
    labels = [record["cycle"] for record in report["cycles"]]
    assert labels == ["initial", "cycle1_attention", "cycle2_mlp", "cycle3_all"] + [
        f"keys_{kind}" for kind in probe.ATTENTION_KINDS + probe.MLP_KINDS
    ] + ["restore"]
    assert report["engine_ignored_names"] == []
    for record in report["cycles"]:
        assert record["snapped"] == 24 and record["confident_positions"] > 0
        assert record["parity"]["max"] == 0.0            # identical CPU kernels: the fake-quant forward is the snapped one
        assert record["confident_positions"] < report["row_length"] - 1   # the low-probability tail is filtered out
        assert record["parity_on_unseen_row"]["positions"] > 0 and not record["stale_prefix_cache"]
    moves = {record["cycle"]: record["trainer_move"]["mean"] for record in report["cycles"][1:]}
    assert all(move > 1e-3 for move in moves.values())           # every round, each single kind included, is visible
    record_metric("gate12 toy sync: trainer move, attention cycle (nats)", moves["cycle1_attention"])
    record_metric("gate12 toy sync: trainer move, mlp cycle (nats)", moves["cycle2_mlp"])
    record_metric("gate12 toy sync: smallest single-kind trainer move (nats)", min(
        move for label, move in moves.items() if label.startswith("keys_")
    ))

    report, checks = _sync(cycles=1, key_sweep=False)
    assert failed(checks) == []
    assert [record["cycle"] for record in report["cycles"]] == ["initial", "cycle1_attention", "restore"]


def test_probe_sync_catches_keys_the_engine_drops():
    # One projection kind dropped: the grouped rounds can hide it, the round that perturbs it alone cannot.
    report, checks = _sync({"drop_patterns": ("*.mlp.up_proj.weight",)})
    names = failed(checks)
    assert "keys_up_proj/engine_took_the_keys" in names
    # The engine's own movement names the kind: zero when only the dropped kind changed, non-zero for the rest.
    engine_moves = {
        record["cycle"]: record["engine_move"]["mean"]
        for record in report["cycles"]
        if record["cycle"].startswith("keys_")
    }
    assert engine_moves.pop("keys_up_proj") == 0.0
    assert len(engine_moves) == 6 and all(move > 1e-3 for move in engine_moves.values())
    assert len(report["engine_ignored_names"]) == 4 * len(report["cycles"])   # four layers, every push
    assert not any(name.endswith("all_wrapped_weights_snapped") for name in names)  # the sender did its part

    # An engine that takes nothing does not move at all.
    _, checks = _sync({"drop_patterns": ("*",)})
    took = {check.name: check.status for check in checks if check.name.endswith("engine_took_the_keys")}
    assert len(took) == 3 + 7 + 1 and set(took.values()) == {FAIL}


def test_probe_sync_stale_prefix_cache():
    tight = {"stale_tol_nats": 1e-3}
    # A cache that survives the update is tolerated only because the explicit reset works, and it is reported.
    report, checks = _sync({"stale_cache": True}, **tight)
    assert failed(checks) == []
    stale = by_name(checks)["cycle1_attention/no_stale_prefix_cache"]
    assert "explicit reset required: True" in stale.detail
    assert report["cycles"][1]["stale_prefix_cache"] is True
    assert report["cycles"][1]["parity_before_reset"]["mean"] > 1e-3 == report["cycles"][1]["parity"]["mean"] + 1e-3

    class NoResetEngine(probe.ToyNamedTensorEngine):
        def reset_prefix_cache(self):
            return "unavailable: HTTP 404"

    # Without a working reset the stale cache is a failure, found although the reset itself changes nothing.
    _, checks = _sync({"stale_cache": True}, engine_cls=NoResetEngine, **tight)
    names = failed(checks)
    assert "cycle1_attention/no_stale_prefix_cache" in names
    assert "cycle1_attention/engine_took_the_keys" in names       # the engine keeps answering from the old policy

    _, checks = _sync(engine_cls=NoResetEngine, **tight)          # a cache the update cleared needs no reset
    assert failed(checks) == []
    assert "explicit reset required: False" in by_name(checks)["cycle1_attention/no_stale_prefix_cache"].detail

    pm = probe.build_toy_probe_model(0)
    probe.wrap_to_w3(pm)
    with pytest.raises(ValueError, match="distinct tokens"):
        probe.run_sync_probe(pm, probe.ToyNamedTensorEngine(probe.build_toy_probe_model(0)), [5, 6, 5, 6, 5])


def test_confident_position_gap_filter():
    reference, other = [-0.1, -5.0, -0.2], [-0.3, -9.0, -0.2]
    confident = [value > probe.CONFIDENT_LOGPROB for value in reference]
    gap = probe._gap(reference, other, confident)
    assert gap == {"mean": pytest.approx(0.1), "max": pytest.approx(0.2), "positions": 2}  # the -5.0 tail is ignored
    assert probe._gap(reference, other, [False] * 3)["positions"] == 0
    assert probe._gap(reference, other, [False] * 3)["mean"] == float("inf")
    assert probe._gap([-0.1], [float("nan")], [True])["mean"] == float("inf")


def test_perturbation_is_seeded_and_scoped_to_the_named_projections():
    pm = probe.build_toy_probe_model(0)
    probe.wrap_to_w3(pm)
    before = {name: layer.weight.clone() for name, layer in probe.wrapped_layers(pm.model).items()}
    assert probe.perturb_master_weights(pm.model, probe.MLP_KINDS, 0.25, seed=3) == 12
    for name, layer in probe.wrapped_layers(pm.model).items():
        changed = not torch.equal(before[name], layer.weight)
        assert changed == (name.rsplit(".", 1)[-1] in probe.MLP_KINDS), name
    other = probe.build_toy_probe_model(0)
    probe.wrap_to_w3(other)
    probe.perturb_master_weights(other.model, probe.MLP_KINDS, 0.25, seed=3)
    assert all(
        torch.equal(a.weight, b.weight)
        for a, b in zip(probe.wrapped_layers(pm.model).values(), probe.wrapped_layers(other.model).values())
    )


# ---------------------------------------------------------------------------
# probe-resume
# ---------------------------------------------------------------------------


def test_probe_resume_exact_parity(tmp_path, record_metric):
    report, checks = probe.run_resume_probe(lambda: probe.build_toy_probe_model(0), tmp_path / "resume.pt", chunk_size=7)
    assert failed(checks) == [] and len(checks) == 5
    assert report["total_steps"] == 5 and report["interrupt_after"] == 2
    assert report["losses_resumed"] == report["losses_continuous"] and len(report["losses_continuous"]) == 5
    assert report["checksum_resumed"] == report["checksum_continuous"]
    assert report["max_abs_weight_diff"] == 0.0
    record_metric("gate12 toy resume: step-5 loss", report["losses_continuous"][-1])
    with pytest.raises(ValueError, match="strictly between"):
        probe.run_resume_probe(lambda: probe.build_toy_probe_model(0), tmp_path / "x.pt", interrupt_after=5)


def test_probe_resume_catches_a_checkpoint_that_drops_optimizer_state(tmp_path, monkeypatch):
    real_load = probe.load_training_checkpoint

    def load_weights_only(path, *, model, optimizer=None, scheduler=None):
        return real_load(path, model=model, optimizer=None, scheduler=scheduler)

    monkeypatch.setattr(probe, "load_training_checkpoint", load_weights_only)
    report, checks = probe.run_resume_probe(lambda: probe.build_toy_probe_model(0), tmp_path / "resume.pt", chunk_size=7)
    assert "weights_after_resume_identical" in failed(checks)
    assert "losses_before_interrupt_match" not in failed(checks)
    assert report["max_abs_weight_diff"] > 0.0


# ---------------------------------------------------------------------------
# check-packed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (4, 128), (7, 64), (2, 129)])
def test_w3_pack_round_trip(shape):
    generator = torch.Generator().manual_seed(shape[0] * 1000 + shape[1])
    codes = torch.randint(-3, 4, shape, generator=generator, dtype=torch.int8)
    packed = probe.pack_w3_codes(codes)
    assert packed.dtype == torch.uint8 and packed.numel() == 3 * -(-codes.numel() // 8)
    assert torch.equal(probe.unpack_w3_codes(packed, shape), codes)


def test_w3_pack_rejects_codes_off_the_seven_level_grid():
    for bad in (-4, 4):
        with pytest.raises(ValueError, match="7-level"):
            probe.pack_w3_codes(torch.tensor([[0, bad]], dtype=torch.int8))
    extremes = torch.tensor([[-3, 3, 0, -3, 3, 0, -3, 3]], dtype=torch.int8)
    assert torch.equal(probe.unpack_w3_codes(probe.pack_w3_codes(extremes), extremes.shape), extremes)


def test_packed_verdict_needs_positive_evidence_for_every_condition():
    good_pack = {"round_trip_exact": True, "timed_out": False}
    proof = {"served_natively_packed": True, "logprob_parity_verified": True, "grid_exact": True}
    assert probe.decide_packed_verdict(good_pack, proof) == ("packed_verified", [])
    verdict, reasons = probe.decide_packed_verdict(good_pack, None)
    assert verdict == "token_efficiency_only" and len(reasons) == 3
    for missing in proof:
        verdict, reasons = probe.decide_packed_verdict(good_pack, {**proof, missing: False})
        assert verdict == "token_efficiency_only" and len(reasons) == 1
        verdict, _ = probe.decide_packed_verdict(good_pack, {k: v for k, v in proof.items() if k != missing})
        assert verdict == "token_efficiency_only"
        verdict, _ = probe.decide_packed_verdict(good_pack, {**proof, missing: "yes"})  # truthy is not True
        assert verdict == "token_efficiency_only"
    verdict, reasons = probe.decide_packed_verdict({"round_trip_exact": False, "timed_out": False}, proof)
    assert verdict == "token_efficiency_only" and "did not reproduce" in reasons[0]
    verdict, reasons = probe.decide_packed_verdict({"round_trip_exact": False, "timed_out": True}, proof)
    assert "time box" in reasons[0]
    assert set(probe.PACKED_VERDICTS) == {"token_efficiency_only", "packed_verified"}


def _wrapped_toy():
    pm = probe.build_toy_probe_model(0)
    probe.wrap_to_w3(pm)
    return pm


def test_check_packed_records_the_verdict_in_the_manifest(tmp_path):
    manifest = tmp_path / "precision_manifest.json"
    shutil.copy(MANIFEST, manifest)
    template = json.loads(MANIFEST.read_text(encoding="utf-8"))

    report, checks = probe.run_packed_probe(_wrapped_toy(), timebox_seconds=120, manifest_path=manifest)
    assert failed(checks) == []
    assert report["verdict"] == "token_efficiency_only" and report["probe_status"] == "completed"
    assert report["pack"]["round_trip_exact"] and report["pack"]["layers_checked"] == 24
    assert report["pack"]["bits_per_weight"] == pytest.approx(3.125)   # 3 bits + 16 / 128
    written = json.loads(manifest.read_text(encoding="utf-8"))
    assert written["packed_runtime"]["verdict"] == "token_efficiency_only"
    assert written["packed_runtime"]["probe_status"] == "completed"
    assert written["packed_runtime"]["evidence"]["pack"]["round_trip_exact"] is True
    assert written["status"] == "probed" and written["updated_by"].endswith("check-packed")
    # Everything the probe does not own is left as it was.
    for key in ("model", "halo", "precision_grid", "optimizer", "paths", "dense_gemma4_sync"):
        assert written[key] == template[key], key
    assert written["packed_runtime"]["allowed_verdicts"] == template["packed_runtime"]["allowed_verdicts"]

    proof = {"served_natively_packed": True, "logprob_parity_verified": True, "grid_exact": True}
    report, _ = probe.run_packed_probe(
        _wrapped_toy(), timebox_seconds=120, manifest_path=manifest, runtime_probe=lambda pm, deadline: proof
    )
    assert report["verdict"] == "packed_verified"
    assert json.loads(manifest.read_text(encoding="utf-8"))["packed_runtime"]["verdict"] == "packed_verified"

    # Out of time: the weaker claim stands, whatever a runtime might have said.
    report, checks = probe.run_packed_probe(
        _wrapped_toy(), timebox_seconds=0.0, manifest_path=manifest, runtime_probe=lambda pm, deadline: proof
    )
    assert report["verdict"] == "token_efficiency_only" and report["probe_status"] == "timed_out"
    assert by_name(checks)["inside_time_box"].status == WARN
    assert json.loads(manifest.read_text(encoding="utf-8"))["packed_runtime"]["verdict"] == "token_efficiency_only"


def test_precision_manifest_template_matches_the_protocol():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["halo"]["base_commit"] == probe.EXPECTED_BASE_COMMIT
    assert manifest["halo"]["whitehalo_version"] == probe.EXPECTED_HALO_VERSION == "1.3.0"
    assert manifest["model"] == {"hub_id": probe.MODEL_ID, "revision": probe.MODEL_REVISION}
    flagship = manifest["precision_grid"]
    # The competition flagship (amendment section 10): B1, W4 on attention and down_proj, clipped W3 on gate and up.
    config = json.loads((REPO_ROOT / flagship["exploratory_quantizer_config"]).read_text(encoding="utf-8"))
    assert flagship["scope"].startswith("the competition flagship lock; not a global research lock")
    assert flagship["clip_factors"]["sha256"] == config["clip_factors"]["sha256"] == (
        "07efb08dd06862b2588c3b34248f06f68b82ac12f251261ffa95e489c10e12e5"
    )
    assert {kind: spec["bits"] for kind, spec in flagship["by_kind"].items()} == {
        "q_proj": 4, "k_proj": 4, "v_proj": 4, "o_proj": 4, "down_proj": 4, "gate_proj": 3, "up_proj": 3,
    }
    assert config["bits_by_kind"] == {"attention": 4, "down_proj": 4} and config["group_size"] == 64
    assert flagship["wrapped_decoder_linears"] == probe.EXPECTED_WRAPPED_LINEARS
    assert flagship["numerical_bpw_decoder_linear"] == pytest.approx(
        (4 * (1 - flagship["share_of_decoder_linear_weights_on_three_bit_levels"])
         + 3 * flagship["share_of_decoder_linear_weights_on_three_bit_levels"]) + 16 / 64
    )  # fmt: skip
    assert flagship["storage"]["bpw_decoder_linear"] == 4 + 16 / 64
    assert manifest["paths"]["path_c"]["checkpoint"].endswith("runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600")
    assert manifest["paths"]["path_c"]["calibration_sha256"] == flagship["clip_factors"]["sha256"]
    gate = manifest["day5_readiness_gate_amendment"]["min_valid_format_rate"]
    assert (gate["pre_registered"], gate["active"]) == (0.85, 0.75)
    # The uniform W3 grid stays whole as the research branch: the amended one (section 9), group size 64.
    grid = flagship["uniform_w3_research_branch"]
    assert (grid["weight_bits"], grid["levels"], grid["group_size"], grid["symmetric"]) == (3, 7, 64, True)
    assert grid["wrapped_decoder_linears"] == probe.EXPECTED_WRAPPED_LINEARS
    assert grid["allowed_target_prefixes"] == list(probe.TARGET_PREFIXES)
    assert grid["effective_bpw_decoder_linear"] == 3 + 16 / 64
    amendment = grid["amendment"]
    assert amendment["pre_registered"]["group_size"] == probe.W3_GROUP_SIZE == 128
    assert amendment["pre_registered"]["effective_bpw_decoder_linear"] == 3 + 16 / 128
    assert amendment["active"]["group_size"] == grid["group_size"]
    assert amendment["added_packed_bytes"] == amendment["decoder_linear_params"] * (16 / 64 - 16 / 128) / 8
    assert set(amendment["ablation_ladder_g128"]) == {"note", "w3_ptq_g128", "v3_epoch_1", "v4_scaled_run_a"}
    floor = manifest["gate5_rollout_floor"]
    assert (floor["dev_math_min"], floor["ifeval_min"], floor["mmlu_pro_non_math_min"]) == (0.36, 0.74, 0.60)
    assert floor["bfcl_tool_use_min"] == 0.79 and floor["max_thought_opened_twice_in_a_row"] == 0
    assert manifest["packed_runtime"]["verdict"] == "token_efficiency_only"   # nothing stronger is claimed unprobed
    assert manifest["packed_runtime"]["allowed_verdicts"] == list(probe.PACKED_VERDICTS)
    assert set(manifest["paths"]) == {"lock_date", "locked", "path_a", "path_b", "path_c"}
    assert manifest["dense_gemma4_sync"]["synced_dense_towers_patch_applied"] is False
    assert set(manifest["hardware"]) == {"sku", "gpu_count", "driver_version", "cuda_version", "platform"}


def test_cli_cpu_toy_commands(tmp_path, capsys):
    out = tmp_path / "packed.json"
    assert probe.main(["check-packed", "--cpu-toy", "--timebox-seconds", "120", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["manifest"] is None and report["verdict"] == "token_efficiency_only"  # the toy never writes the manifest
    assert probe.main(["probe-sync", "--cpu-toy", "--cycles", "1"]) == 0
    assert "cycle1_attention/engine_took_the_keys" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        probe.main(["probe-sync"])  # neither a server nor the toy


# ---------------------------------------------------------------------------
# Pre-GPU audit fixes: DTensor master weights, the real-model loader, check-env inside the container
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:DTensor random operators")
def test_snapping_sender_matches_dtensor_master_weights_by_name(single_rank_mesh):
    """Under FSDP2 a master weight is a DTensor and the push sends a gathered copy: no storage to match."""
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    pm = probe.build_toy_probe_model(0)
    probe.wrap_to_w3(pm)
    layers = probe.wrapped_layers(pm.model)
    plain = {name: layer.weight.detach().clone() for name, layer in layers.items()}
    for layer in layers.values():
        layer.weight = torch.nn.Parameter(distribute_tensor(layer.weight.detach().clone(), single_rank_mesh, [Shard(0)]))
    assert all(isinstance(layer.weight, DTensor) for layer in layers.values())

    inner = _RecordingSender()
    sender = SnappingSender(inner, pm.model)          # must not crash on parameters without a local storage
    assert sender.num_wrapped == 24 and sender._by_storage == {}
    for name, layer in layers.items():
        sender.update_named_param(f"{name}.weight", layer.weight.full_tensor())   # what a push gathers and sends
    sender.require_complete()
    for name in layers:
        sent, owned = inner.sent[f"{name}.weight"]
        assert owned and not isinstance(sent, DTensor)
        assert torch.equal(sent, snap_weight(plain[name]).snapped_weight)

    # With no storage to fall back on, a renamed key is not recognised, and the completeness check says so.
    renamed = SnappingSender(_RecordingSender(), pm.model)
    for name, layer in layers.items():
        renamed.update_named_param(f"hub.{name}.weight", layer.weight.full_tensor())
    with pytest.raises(RuntimeError, match="snapped 0 of 24"):
        renamed.require_complete()


def test_snapping_sender_storage_key_guards():
    from integrations.halo.snapping_sender import _storage_key

    tensor = torch.zeros(2, 3)
    assert _storage_key(tensor) == (tensor.untyped_storage().data_ptr(), 0, (2, 3))
    assert _storage_key(torch.empty(2, 3, device="meta")) is None
    assert _storage_key("not a tensor") is None

    class NoStorage(torch.Tensor):
        def untyped_storage(self):
            raise NotImplementedError("no storage")

    assert _storage_key(torch.zeros(2).as_subclass(NoStorage)) is None


def test_dtype_keyword_by_transformers_version():
    assert probe.dtype_keyword("5.24.1") == "dtype"
    assert probe.dtype_keyword("4.56.0") == "dtype"
    assert probe.dtype_keyword("4.57.6.dev0") == "dtype"
    assert probe.dtype_keyword("4.55.4") == "torch_dtype"
    assert probe.dtype_keyword("4.9.2") == "torch_dtype"


class _FakeBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        hidden = torch.zeros(*kwargs["input_ids"].shape, 4)
        return types.SimpleNamespace(last_hidden_state=hidden)


class _FakeCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _FakeBackbone()
        self.other_backbone = _FakeBackbone()
        self.head = torch.nn.Linear(4, 8, bias=False)
        self.config = types.SimpleNamespace(
            model_type="gemma4",
            text_config=types.SimpleNamespace(final_logit_softcapping=30.0, vocab_size=262144),
        )

    def get_output_embeddings(self):
        return self.head


def _fake_transformers(version: str, loads: list[dict]):
    def load_model(model_id, **kwargs):
        loads.append({"model_id": model_id, **kwargs})
        return _FakeCausalLM()

    return types.SimpleNamespace(
        __version__=version,
        AutoConfig=types.SimpleNamespace(from_pretrained=lambda model_id, **kw: types.SimpleNamespace(model_type="gemma4")),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=load_model),
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda model_id, **kw: "tokenizer"),
    )


def test_real_model_loader_without_halo(monkeypatch):
    loads: list[dict] = []
    monkeypatch.setattr(probe, "_transformers", lambda: _fake_transformers("4.55.0", loads))
    monkeypatch.setattr(probe, "_halo_attr", lambda module, name: None)
    pm = probe.load_real_probe_model(probe.MODEL_ID, probe.MODEL_REVISION, "cpu")

    assert loads == [
        {
            "model_id": probe.MODEL_ID,
            "revision": probe.MODEL_REVISION,
            "attn_implementation": "sdpa",          # the fallback when Halo cannot resolve it
            "torch_dtype": torch.bfloat16,          # the keyword of transformers before 4.56
        }
    ]
    assert pm.expected_wrapped == 258 and pm.softcap == 30.0 and pm.vocab_size == 262144
    assert pm.lm_head is pm.model.head and pm.tokenizer == "tokenizer"
    assert pm.label == "google/gemma-4-E4B-it@4ecc2ba6"
    assert pm.load_notes["attn_implementation_source"] == "requested (Halo not importable)"
    assert pm.load_notes["hidden_backbone_source"] == "model.model (Halo not importable)"

    ids, mask = torch.ones(1, 5, dtype=torch.long), torch.ones(1, 5, dtype=torch.long)
    assert pm.hidden_fn(ids, mask).shape == (1, 5, 4)
    (call,) = pm.model.model.calls
    assert call["use_cache"] is False and call["input_ids"] is ids and call["attention_mask"] is mask


def test_real_model_loader_resolves_attention_and_backbone_through_halo(monkeypatch):
    loads: list[dict] = []
    patched: list[tuple] = []

    def apply_family_patches(config, attn_implementation):
        patched.append((config.model_type, attn_implementation))
        return "sdpa_flex_sliding"

    halo = {
        ("halo.model_loading.model_preparation", "apply_family_patches"): apply_family_patches,
        ("halo.models.introspection.module_tree", "hidden_state_backbone"): lambda model: model.other_backbone,
    }
    monkeypatch.setattr(probe, "_transformers", lambda: _fake_transformers("5.24.1", loads))
    monkeypatch.setattr(probe, "_halo_attr", lambda module, name: halo.get((module, name)))
    pm = probe.load_real_probe_model(probe.MODEL_ID, probe.MODEL_REVISION, "cpu")

    assert patched == [("gemma4", "sdpa")]                           # resolved from the config, before the load
    assert pm.load_notes["loader"] == "transformers.AutoModelForCausalLM"    # this stand-in has no Halo loader
    assert loads[0]["attn_implementation"] == "sdpa_flex_sliding" and loads[0]["dtype"] is torch.bfloat16
    assert "torch_dtype" not in loads[0]
    assert pm.load_notes["attn_implementation_source"] == "halo.apply_family_patches"
    assert pm.load_notes["hidden_backbone_source"] == "halo.hidden_state_backbone"
    pm.hidden_fn(torch.ones(1, 3, dtype=torch.long), None)
    assert len(pm.model.other_backbone.calls) == 1 and pm.model.model.calls == []   # Halo's backbone, not model.model

    # Halo present but returning no backbone, or no implementation, is not papered over.
    halo[("halo.models.introspection.module_tree", "hidden_state_backbone")] = lambda model: None
    with pytest.raises(RuntimeError, match="no hidden-state backbone"):
        probe.load_real_probe_model(probe.MODEL_ID, probe.MODEL_REVISION, "cpu")
    config = types.SimpleNamespace(model_type="gemma4")
    assert probe.resolve_attn_implementation(config, "sdpa") == ("sdpa_flex_sliding", "halo.apply_family_patches")
    halo[("halo.model_loading.model_preparation", "apply_family_patches")] = lambda config, attn: None
    assert probe.resolve_attn_implementation(config, "sdpa")[0] == "sdpa"


def _e4b_loader_setup(monkeypatch, auto_load_model):
    """The probe's loader with a Halo whose config, label and loader are stand-ins; E4B's towers on the config."""
    loads: list[dict] = []
    enabled: list[str] = []

    def e4b_config():
        return types.SimpleNamespace(
            model_type="gemma4",
            text_config=types.SimpleNamespace(model_type="gemma4_text"),
            vision_config=types.SimpleNamespace(model_type="gemma4_vision"),
            audio_config=types.SimpleNamespace(model_type="gemma4_audio"),
        )

    def built(attn_implementation):
        model = _FakeCausalLM()
        towers = attn_implementation if isinstance(attn_implementation, dict) else {}
        model.config._attn_implementation = towers.get("")
        model.config.text_config._attn_implementation = towers.get("text_config")
        model.config.audio_config = types.SimpleNamespace(_attn_implementation=towers.get("audio_config"))
        return model

    def load_model(model_id, **kwargs):
        loads.append({"loader": "transformers", **kwargs})
        return built(kwargs["attn_implementation"])

    def halo_loader(model_id, **kwargs):
        loads.append({"loader": "halo", **kwargs})
        return auto_load_model(built, **kwargs)

    halo = {
        ("halo.model_loading.model_preparation", "apply_family_patches"): lambda config, attn: "sdpa_flex_sliding",
        ("halo.model_loading.model_preparation", "resolve_build_config"): lambda *a, **k: e4b_config(),
        ("halo.model_loading.model_preparation", "auto_load_model"): halo_loader,
        ("halo.models.introspection.module_tree", "hidden_state_backbone"): lambda model: model.other_backbone,
    }
    fake = _fake_transformers("5.24.1", [])
    fake.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=load_model)
    monkeypatch.setattr(probe, "_transformers", lambda: fake)
    monkeypatch.setattr(probe, "_halo_attr", lambda module, name: halo.get((module, name)))
    monkeypatch.setattr(
        probe, "enable_gemma4_audio_eager_attn", lambda: enabled.append("on") or {"changed": True, "wrapped": ["x"]}
    )
    return loads, enabled


PER_TOWER = {
    "": "sdpa_flex_sliding", "text_config": "sdpa_flex_sliding", "vision_config": "sdpa", "audio_config": "eager"
}


def test_real_model_loader_goes_through_halos_loader_with_the_patch_on(monkeypatch):
    # Halo's loader as the patch leaves it: the string label arrives and the per-tower dictionary is what builds.
    loads, enabled = _e4b_loader_setup(monkeypatch, lambda built, **kwargs: built(PER_TOWER))
    pm = probe.load_real_probe_model(probe.MODEL_ID, probe.MODEL_REVISION, "cpu")
    notes = pm.load_notes
    assert enabled == ["on"] and notes["per_tower_attention_patch"] == {"changed": True, "wrapped": ["x"]}
    assert [load["loader"] for load in loads] == ["halo"]
    assert loads[0]["attn_implementation"] == "sdpa_flex_sliding"               # the label, as Halo's callers pass it
    assert loads[0]["revision"] == probe.MODEL_REVISION and loads[0]["dtype"] is torch.bfloat16
    assert loads[0]["config"].audio_config.model_type == "gemma4_audio"         # Halo's config, passed as Halo does
    assert notes["loader"] == "halo.auto_load_model" and notes["attn_implementation_loaded_with"] == PER_TOWER
    assert notes["text_attention_effective"] == "sdpa_flex_sliding"
    assert notes["tower_attention"]["audio_config"] == "eager"
    assert [(c.name, c.status) for c in probe.model_load_checks(notes)] == [
        ("text_tower_attention", PASS), ("audio_tower_attention_eager", PASS), ("halo_loader", PASS)
    ]


def test_real_model_loader_keeps_measuring_when_halos_loader_raises(monkeypatch):
    def refuses(built, **kwargs):
        raise ValueError("checkpoint coverage: 3 keys missing")

    loads, _ = _e4b_loader_setup(monkeypatch, refuses)
    pm = probe.load_real_probe_model(probe.MODEL_ID, probe.MODEL_REVISION, "cpu")
    notes = pm.load_notes
    assert [load["loader"] for load in loads] == ["halo", "transformers"]
    assert loads[1]["attn_implementation"] == PER_TOWER                          # transformers takes the dictionary
    assert notes["loader"] == "transformers.AutoModelForCausalLM"
    assert notes["halo_loader_error"] == "ValueError: checkpoint coverage: 3 keys missing"
    assert any("refuses" in line for line in notes["halo_loader_traceback"])
    checks = by_name(probe.model_load_checks(notes))
    assert checks["halo_loader"].status == FAIL and checks["audio_tower_attention_eager"].status == PASS


def test_halo_attr_reports_absence_instead_of_raising():
    assert probe._halo_attr("no_such_package_for_edgethink.module", "name") is None
    assert probe._halo_attr("json", "no_such_attribute") is None
    assert probe._halo_attr("json", "dumps") is json.dumps


def _container_copy(tmp_path, base: str, *, halo_files: dict[str, str]) -> Path:
    """A checkout as it is mounted into the container: files only, no ``.git``."""
    root = tmp_path / "opt" / "edgethink"
    (root / "competition").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "halo"\nversion = "1.3.0"\n')
    (root / "competition" / "submission.yaml").write_text(f'schema: 1\nbase_commit: "{base}"\nfinal_review: false\n')
    for relative, text in halo_files.items():
        path = root / "halo" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_check_env_container_runtime(tmp_path, monkeypatch):
    base = probe.EXPECTED_BASE_COMMIT
    files = {"__init__.py": "x = 1\n", "kernels/a.py": "y = 2\n"}
    root = _container_copy(tmp_path, base, halo_files=files)
    image = tmp_path / "workspace"
    for relative, text in files.items():
        path = image / "halo" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (image / "pyproject.toml").write_text('[project]\nname = "halo"\nversion = "1.3.0"\n')
    monkeypatch.setattr(probe, "_installed_version", lambda name: None)       # the image ships no distribution metadata
    monkeypatch.setattr(probe, "_whitehalo_cli_version", lambda: None)
    out = tmp_path / "env.json"
    common = ["check-env", "--repo", str(root), "--image-root", str(image), "--out", str(out)]

    # Strict by default: a copy without .git fails, and says which flag the container needs.
    assert probe.main(common) == 1
    report = {c["name"]: c for c in json.loads(out.read_text())["checks"]}
    assert report["base_commit"]["status"] == FAIL and "--container-runtime" in report["base_commit"]["detail"]
    assert report["repository_compliance"]["status"] == FAIL
    assert report["whitehalo_1_3_0"]["status"] == FAIL                        # the image source is not read without the flag

    assert probe.main(common + ["--container-runtime"]) == 0
    payload = json.loads(out.read_text())
    report = {c["name"]: c for c in payload["checks"]}
    assert payload["container_runtime"] is True and payload["passed"] is True
    assert set(payload["optional_packages"]) == {"sympy", "math_verify"}
    assert report["base_commit"]["status"] == PASS and "ancestry not checked" in report["base_commit"]["detail"]
    assert report["repository_compliance"]["status"] == SKIP
    assert report["halo_tree_matches_image"]["status"] == PASS
    assert report["whitehalo_1_3_0"]["status"] == PASS and "halo (image source) 1.3.0" in report["whitehalo_1_3_0"]["detail"]

    # A checkout whose halo/ differs from the image's is reported: `import halo` would not be the image's Halo.
    (root / "halo" / "kernels" / "a.py").write_text("y = 3\n")
    (root / "halo" / "extra.py").write_text("z = 4\n")
    assert probe.main(common + ["--container-runtime"]) == 1
    tree = {c["name"]: c for c in json.loads(out.read_text())["checks"]}["halo_tree_matches_image"]
    assert tree["status"] == FAIL and "kernels/a.py" in tree["detail"] and "extra.py" in tree["detail"]

    # A wrong recorded base commit still fails in the container.
    wrong = _container_copy(tmp_path / "other", "0" * 40, halo_files=files)
    assert probe.main(["check-env", "--repo", str(wrong), "--image-root", str(image), "--container-runtime"]) == 1


def test_halo_tree_comparison_reads_crlf_as_lf(tmp_path):
    # A Windows checkout under core.autocrlf holds the image's sources with CRLF endings.
    ours, image = tmp_path / "checkout", tmp_path / "image"
    for root, newline in ((ours, b"\r\n"), (image, b"\n")):
        (root / "kernels").mkdir(parents=True)
        (root / "__init__.py").write_bytes(b"x = 1" + newline + b"y = 2" + newline)
        (root / "kernels" / "a.py").write_bytes(b"z = 3" + newline)
    assert probe._python_tree_digests(ours) == probe._python_tree_digests(image)
    (ours / "kernels" / "a.py").write_bytes(b"z = 4\r\n")                     # a change of content is still seen
    mine, theirs = probe._python_tree_digests(ours), probe._python_tree_digests(image)
    assert mine["kernels/a.py"] != theirs["kernels/a.py"] and mine["__init__.py"] == theirs["__init__.py"]


def test_real_prompts_render_text_then_tokenize():
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
            # transformers 5 returns a BatchEncoding for tokenize=True; the probe must not depend on that form.
            assert tokenize is False and add_generation_prompt is True
            return "<bos>" + messages[0]["content"]

        def __call__(self, text, add_special_tokens=True):
            calls.append(add_special_tokens)
            return {"input_ids": [2] + [10 + len(word) for word in text.split()], "attention_mask": None}

    prompts = probe._real_prompts(types.SimpleNamespace(tokenizer=Tokenizer()))
    assert len(prompts) == 2 and all(prompt[0] == 2 and len(prompt) > 3 for prompt in prompts)
    assert all(isinstance(token, int) for prompt in prompts for token in prompt)
    assert calls == [False, False]                                            # the template wrote BOS already


def test_container_runtime_flag_does_not_weaken_a_real_checkout(repo, monkeypatch, capsys):
    root, base = repo
    monkeypatch.setattr(probe, "_installed_version", lambda name: "1.3.0" if name == "whitehalo" else None)
    monkeypatch.setattr(probe, "_whitehalo_cli_version", lambda: None)
    (root / "pyproject.toml").write_text('[project]\nname = "halo"\nversion = "1.3.0"\nextra = 1\n')
    assert probe.main(["check-env", "--repo", str(root), "--base-commit", base, "--container-runtime"]) == 1
    output = capsys.readouterr().out
    assert "[WARN] container_runtime" in output and "[FAIL] protected_files_unmodified" in output


# ---------------------------------------------------------------------------
# Modal runner and Hugging Face Jobs helper: command construction only, nothing is launched
# ---------------------------------------------------------------------------


def _load_script(name: str, monkeypatch, *, without_modal: bool = False):
    if without_modal:
        monkeypatch.setitem(sys.modules, "modal", None)   # makes `import modal` raise ImportError
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", REPO_ROOT / "scripts" / "edgethink" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_modal_runner_image_plan_and_gpu_selection(monkeypatch):
    runner = _load_script("modal_gate12", monkeypatch, without_modal=True)
    assert runner.modal is None and not hasattr(runner, "app")   # importable, and inert, without modal

    plan = runner.image_plan("H100")
    assert plan["registry_image"] == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert runner.image_plan("h200")["registry_image"] == plan["registry_image"]
    assert runner.image_plan("B200")["registry_image"] == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert plan["entrypoint"] == [] and plan["run_commands"] == []          # nothing installed by default
    assert plan["env"]["PYTHONPATH"] == "/opt/edgethink:/workspace"           # our checkout ahead of the image's Halo
    assert plan["env"]["HALO_IN_CONTAINER"] == "1"
    assert plan["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert plan["env"]["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    assert plan["env"]["HF_HOME"] == "/mnt/halo/hf" and plan["env"]["TMPDIR"] == "/mnt/halo/tmp"
    assert plan["local_dir"]["remote_path"] == "/opt/edgethink"
    # Everything local-only stays off Modal, the sealed benchmark problems under reference/ included.
    assert {".git", "logs", "artifacts", "reference", "CLAUDE.local.md"} <= set(plan["local_dir"]["ignore"])
    assert plan["volume"] == {"name": "edgethink-runs", "mount": "/mnt/halo", "version": 2}
    assert "region" not in json.dumps(plan)                                   # no region is pinned
    assert runner.image_plan("H100", "whitehalo")["run_commands"] == ["pip install 'whitehalo==1.3.0'"]
    legacy = runner.image_plan("H100", "legacy")["run_commands"][0]
    assert "typing_extensions>=4.14" in legacy and "aiohttp>=3.12" in legacy and "whitehalo==1.3.0" in legacy
    for bad in ("A100", "H100:8", ""):
        with pytest.raises(ValueError):
            runner.image_plan(bad)
    with pytest.raises(ValueError):
        runner.image_plan("H100", "everything")

    assert runner.gpu_from_argv(["modal", "run", "x.py"], {}) == "H100"
    assert runner.gpu_from_argv(["modal", "run", "x.py", "--gpu", "h200"], {}) == "H200"
    assert runner.gpu_from_argv(["modal", "run", "x.py", "--gpu=B200"], {}) == "B200"
    assert runner.gpu_from_argv(["modal", "run", "x.py"], {"EDGETHINK_MODAL_GPU": "B200"}) == "B200"
    assert runner.gpu_from_argv(["x", "--gpu", "H200"], {"EDGETHINK_MODAL_GPU": "B200"}) == "H200"   # the flag wins
    with pytest.raises(ValueError):
        runner.gpu_from_argv(["x", "--gpu", "T4"], {})


def test_modal_runner_steps_and_commands(monkeypatch):
    runner = _load_script("modal_gate12", monkeypatch, without_modal=True)
    assert runner.parse_steps("check-env,probe-model,probe-resume,check-packed") == list(runner.DEFAULT_STEPS)
    assert runner.parse_steps(" probe-model , check-env ") == ["probe-model", "check-env"]
    with pytest.raises(ValueError, match="hf_jobs_probe_sync"):
        runner.parse_steps("check-env,probe-sync")                             # needs a vLLM server beside it
    for bad in ("", "check-env,train", "check-env,check-env"):
        with pytest.raises(ValueError):
            runner.parse_steps(bad)

    out = "/mnt/halo/gate12/run1"
    script = "/opt/edgethink/scripts/edgethink/gate12_probe.py"
    assert runner.step_command("check-env", "run1") == [
        "python", script, "check-env", "--out", f"{out}/check_env.json",
        "--container-runtime", "--repo", "/opt/edgethink", "--image-root", "/workspace",
    ]  # fmt: skip
    assert runner.step_command("probe-model", "run1", "/usr/bin/python3") == [
        "/usr/bin/python3", script, "probe-model", "--out", f"{out}/probe_model.json",
        "--manifest", f"{out}/precision_manifest.json",
    ]  # fmt: skip
    resume = runner.step_command("probe-resume", "run1")
    assert resume[-2:] == ["--checkpoint", "/tmp/edgethink_gate12/probe_resume.pt"]   # not on the Volume
    packed = runner.step_command("check-packed", "run1")
    assert packed[-4:] == ["--manifest", f"{out}/precision_manifest.json", "--timebox-seconds", "600"]
    # Every command the runner builds is one the probe's own parser accepts.
    for step in runner.DEFAULT_STEPS:
        args = probe.build_parser().parse_args(runner.step_command(step, "run1")[2:])
        assert args.command == step and args.out.startswith(out)
    assert probe.build_parser().parse_args(runner.step_command("check-env", "run1")[2:]).container_runtime is True
    for bad in ("", "a/b", "a b", ".hidden"):
        with pytest.raises(ValueError):
            runner.run_dir(bad)
    with pytest.raises(ValueError):
        runner.step_command("probe-sync", "run1")
    assert len(runner.default_run_id()) == 16 and runner.default_run_id().endswith("Z")

    summary = {
        "run_id": "run1", "gpu": "H100", "image": runner.HOPPER_IMAGE, "passed": False, "wall_clock_seconds": 12.5,
        "steps": [
            {"step": "check-env", "returncode": 0, "seconds": 1.0, "report": {"checks": [{"name": "a", "status": "pass"}]}},
            {"step": "probe-model", "returncode": 1, "seconds": 9.0,
             "report": {"checks": [{"name": "wrapped_linears", "status": "fail"}]}},
            {"step": "check-packed", "returncode": 1, "seconds": 2.5, "report": None},
        ],
        "optional_packages": {"sympy": "1.13.1", "math_verify": None, "active_math_grader_backend": "sympy"},
    }  # fmt: skip
    lines = runner.summary_lines(summary)
    assert "FAILED in 12.5 s" in lines[0] and "failed checks: ['wrapped_linears']" in lines[2]
    assert lines[-1] == "  sympy 1.13.1, math_verify None, grader backend sympy"
    packages = runner.optional_package_report()
    assert set(packages) == {"sympy", "math_verify", "active_math_grader_backend"}
    assert packages["active_math_grader_backend"] in ("math_verify", "sympy", "none")


def test_modal_runner_defines_one_function_when_modal_is_installed(monkeypatch):
    pytest.importorskip("modal")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "scripts/edgethink/modal_gate12.py"])
    monkeypatch.delenv("EDGETHINK_MODAL_GPU", raising=False)
    runner = _load_script("modal_gate12", monkeypatch)
    assert runner.GPU == "H100" and runner.app.name == "edgethink-gate12"
    assert runner.REPO_ROOT == REPO_ROOT
    assert callable(runner.main) or runner.main is not None            # building the app launches nothing


def test_hf_jobs_helper_builds_the_two_job_commands(monkeypatch):
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)
    assert helper.vllm_job_command() == [
        "hf", "jobs", "run", "--dry-run",
        "--name", "edgethink-gate2-vllm",
        "--flavor", "h200",
        "--timeout", "1h",
        "--network-group", "edgethink-gate2",
        "--network-alias", "vllm",
        "-e", "VLLM_SERVER_DEV_MODE=1",
        "-e", "NCCL_DEBUG=WARN",
        "--secrets", "HF_TOKEN",
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        "--",
        "vllm", "serve", "google/gemma-4-E4B-it",
        "--revision", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.85",
        "--weight-transfer-config", '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
    ]  # fmt: skip
    assert helper.vllm_job_command(submit=True)[3] == "--detach"
    assert "-v" not in helper.vllm_job_command()                              # the server mounts nothing

    trainer = helper.trainer_job_command(bucket="someone/edgethink-runs")
    assert trainer[:4] == ["hf", "jobs", "run", "--dry-run"]
    assert trainer[trainer.index("--timeout") + 1] == "1h"
    assert trainer[trainer.index("--network-group") + 1] == "edgethink-gate2" and "--network-alias" not in trainer
    assert "public.ecr.aws/whitecircle/halo:hopper-1.3.0" in trainer and "NCCL_DEBUG=WARN" in trainer
    # One volume, and it is the bucket: no local directory is handed to `hf jobs run -v`.
    volumes = [trainer[index + 1] for index, argument in enumerate(trainer) if argument == "-v"]
    assert volumes == ["hf://buckets/someone/edgethink-runs:/outputs"]
    assert "HF_HOME=/tmp/hf" in trainer  # the checkpoint is not cached in the bucket
    assert trainer[-3:-1] == ["bash", "-lc"]
    assert trainer[-1] == (
        "mkdir -p /tmp/edgethink && tar -xzf /outputs/code/edgethink_checkout.tar.gz -C /tmp/edgethink && "
        "PYTHONPATH=/tmp/edgethink:/workspace python /tmp/edgethink/scripts/edgethink/gate12_probe.py probe-sync "
        '--vllm-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" --out /outputs/gate2/probe_sync.json'
    )
    # The probe's own parser accepts what the job runs (the URL is expanded inside the job).
    shell = helper.probe_sync_shell_command(["--cycles", "1"]).replace('"', "").split()
    args = probe.build_parser().parse_args(shell[shell.index("probe-sync"):])
    assert args.command == "probe-sync" and args.cycles == 1 and args.out == "/outputs/gate2/probe_sync.json"
    assert args.parity_tol_nats == 0.15  # the tolerance is not loosened for the run
    for bad in ("", "edgethink-runs", "a/b/c", "/a/b"):
        with pytest.raises(ValueError):
            helper.trainer_job_command(bucket=bad)
    # Another namespace is passed to both jobs when asked for, and to neither by default.
    assert "--namespace" not in trainer + helper.vllm_job_command()
    in_org = helper.vllm_job_command(namespace="some-org")
    assert in_org[in_org.index("--namespace") + 1] == "some-org" and in_org.index("--namespace") < in_org.index("--")
    assert "--namespace" in helper.trainer_job_command(bucket="some-org/runs", namespace="some-org")
    assert [helper.parse_duration(text) for text in ("1h", "90", "30m")] == [3600, 90, 1800]
    with pytest.raises(ValueError):
        helper.parse_duration("soon")


def test_hf_jobs_helper_packs_committed_files_only_and_deterministically(repo, monkeypatch, tmp_path):
    import tarfile

    root, _ = repo
    (root / "untracked.txt").write_text("not committed")
    (root / "ours.py").write_text("print('edited but not committed')\n", encoding="utf-8", newline="\n")
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)
    archive = tmp_path / "stage" / helper.CODE_ARCHIVE_NAME
    packed = helper.build_checkout_archive(archive, repo=root)
    with tarfile.open(archive, "r:gz") as tar:
        members = {member.name: member for member in tar.getmembers()}
        ours = tar.extractfile("ours.py").read()
    assert sorted(members) == sorted(
        [".gitignore", "AGENTS.md", "CLAUDE.md", "competition/submission.yaml", "ours.py", "pyproject.toml", "uv.lock"]
    )
    assert packed["files"] == 7 and packed["skipped_links"] == [".claude/skills"]   # Halo's symlink is left out
    assert all(member.isfile() for member in members.values())
    assert ours == b"print('ours')\n"  # HEAD's bytes, LF, not the working tree's
    assert packed["bytes"] == archive.stat().st_size and len(packed["sha256"]) == 64
    again = helper.build_checkout_archive(tmp_path / "again.tar.gz", repo=root)
    assert again["sha256"] == packed["sha256"]                                # the same commit packs to the same bytes
    assert " M ours.py" in helper.tracked_changes(root)                       # what the archive would leave behind


class _FakeHF:
    """Stands in for the `hf` CLI: records every command and answers from a script of job stages."""

    def __init__(self, *, private=True, stages=None, fail=(), run_ids=("a" * 24, "b" * 24)):
        self.calls: list[list[str]] = []
        self.private, self.fail = private, set(fail)
        self.stages = {key: list(value) for key, value in (stages or {}).items()}
        self.run_ids = list(run_ids)
        self.cancelled: list[str] = []

    def _reply(self, returncode=0, stdout="", stderr=""):
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    def __call__(self, command):
        command = list(command)
        self.calls.append(command)
        verb = " ".join(command[1:3])
        if verb in self.fail:
            return self._reply(1, stderr=f"{verb} refused")
        if verb == "buckets info":
            return self._reply(stdout=json.dumps({"id": command[3], "private": self.private}))
        if verb == "buckets cp":
            if command[3].startswith("hf://"):                                # the report, downloaded
                Path(command[4]).write_text('{"command": "probe-sync", "passed": true}', encoding="utf-8")
            return self._reply()
        if verb == "jobs run":
            if not self.run_ids:
                return self._reply(1, stderr="402 Payment Required")
            job_id = self.run_ids.pop(0)
            return self._reply(stdout="Job configuration:\n" + json.dumps({"id": job_id, "name": command[5]}))
        if verb == "jobs inspect":
            script = self.stages.get(command[3], ["RUNNING"])
            stage = script.pop(0) if len(script) > 1 else script[0]
            if stage is None:
                return self._reply(1, stderr="502")
            return self._reply(stdout=json.dumps([{"id": command[3], "status": {"stage": stage, "message": None}}]))
        if verb == "jobs cancel":
            self.cancelled.append(command[3])
            return self._reply()
        if verb == "jobs logs":
            return self._reply(stdout=f"log of {command[3]}\n")
        if verb == "jobs ls":
            return self._reply(stdout="[]")
        raise AssertionError(f"unexpected command {command}")

    def verbs(self):
        return [" ".join(command[1:3]) for command in self.calls]


VLLM_ID, TRAINER_ID = "a" * 24, "b" * 24


def test_hf_jobs_helper_is_a_dry_run_unless_told_to_submit(monkeypatch, capsys):
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)

    def no_process(*args, **kwargs):
        raise AssertionError("a dry run must not start a process")

    monkeypatch.setattr(helper.subprocess, "run", no_process)
    assert helper.main(["--bucket", "someone/edgethink-runs"], run=no_process) == 0
    assert helper.main(["--bucket", "someone/edgethink-runs", "--dry-run"], run=no_process) == 0
    printed = capsys.readouterr().out
    assert printed.count("hf jobs run --dry-run") == 4 and "--detach" not in printed
    assert "must be private" in printed
    assert "hf://buckets/someone/edgethink-runs/code/edgethink_checkout.tar.gz" in printed
    for bad in (["--submit", "--dry-run"], ["--wait"], ["--timeout", "soon"]):
        with pytest.raises(SystemExit):
            helper.main(["--bucket", "someone/edgethink-runs", *bad], run=no_process)
    with pytest.raises(SystemExit):
        helper.main(["--bucket", "edgethink-runs"], run=no_process)             # a clean message, not a traceback
    with pytest.raises(SystemExit):
        helper.main([], run=no_process)                                       # the bucket is required
    monkeypatch.setattr(helper.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="hf` CLI is not on PATH"):
        helper.main(["--bucket", "someone/edgethink-runs", "--submit"], run=no_process)


def _submit_setup(helper, monkeypatch, tmp_path, *, dirty=()):
    monkeypatch.setattr(helper.shutil, "which", lambda name: "/usr/bin/hf")
    monkeypatch.setattr(helper, "tracked_changes", lambda: list(dirty))
    packed = {"files": 7, "bytes": 123, "sha256": "f" * 64, "skipped_links": [], "path": "x"}
    monkeypatch.setattr(helper, "build_checkout_archive", lambda archive: packed)
    monkeypatch.setattr(helper.time, "sleep", lambda seconds: None)
    stage, logs = str(tmp_path / "stage"), str(tmp_path / "logs")
    return ["--bucket", "someone/edgethink-runs", "--stage-dir", stage, "--log-dir", logs]


def test_hf_jobs_submit_wait_cancels_the_server_and_saves_everything(monkeypatch, capsys, tmp_path):
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)
    base = _submit_setup(helper, monkeypatch, tmp_path)
    hf = _FakeHF(stages={TRAINER_ID: ["SCHEDULING", "RUNNING", "RUNNING", "COMPLETED"], VLLM_ID: ["RUNNING"]})
    assert helper.main([*base, "--submit", "--wait"], run=hf) == 0
    verbs = hf.verbs()
    # The bucket is read back as private before anything is uploaded, and the archive is in before any job starts.
    assert verbs[:4] == ["buckets info", "buckets cp", "jobs run", "jobs run"]
    upload = hf.calls[1]
    assert upload[4] == "hf://buckets/someone/edgethink-runs/code/edgethink_checkout.tar.gz"
    assert upload[3].endswith("edgethink_checkout.tar.gz") and "-v" not in upload
    runs = [call for call in hf.calls if call[1:3] == ["jobs", "run"]]
    assert [run[5] for run in runs] == ["edgethink-gate2-vllm", "edgethink-gate2-trainer"]   # the server first
    assert all(run[3] == "--detach" and "--json" in run[: run.index("--")] for run in runs)
    assert hf.cancelled == [VLLM_ID]                                          # the trainer ended by itself
    assert verbs.index("jobs cancel") < verbs.index("jobs logs")  # the GPU is released before anything is read
    logs = tmp_path / "logs"
    assert (logs / "hf_probe_sync_vllm.log").read_text() == f"log of {VLLM_ID}\n"
    assert (logs / "hf_probe_sync_trainer.log").read_text() == f"log of {TRAINER_ID}\n"
    assert json.loads((logs / "hf_probe_sync.json").read_text())["passed"] is True
    saved = json.loads((logs / "hf_probe_sync_jobs.json").read_text())
    assert saved["jobs"]["trainer"]["id"] == TRAINER_ID
    assert saved["jobs"]["vllm"]["record"]["status"]["stage"] == "RUNNING"
    printed = capsys.readouterr().out
    assert '"trainer_stage": "COMPLETED"' in printed
    # The token travels by name only: no value is ever printed.
    assert "HF_TOKEN=" not in printed and re.search(r"hf_[A-Za-z0-9]{20,}", printed) is None


@pytest.mark.parametrize(
    "stages, reason, cancelled",
    [
        ({TRAINER_ID: ["RUNNING", "ERROR"], VLLM_ID: ["RUNNING"]}, "the trainer ended: ERROR", [VLLM_ID]),
        ({TRAINER_ID: ["RUNNING"], VLLM_ID: ["RUNNING", "ERROR"]}, "the vLLM job ended before", [VLLM_ID, TRAINER_ID]),
        ({TRAINER_ID: [None], VLLM_ID: ["RUNNING"]}, "could not be read 5 times", [VLLM_ID, TRAINER_ID]),
    ],
)
def test_hf_jobs_wait_always_cancels_the_server(monkeypatch, tmp_path, stages, reason, cancelled):
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)
    hf = _FakeHF(stages=stages)
    lines: list[str] = []
    outcome = helper.wait_and_cleanup(
        TRAINER_ID, VLLM_ID, timeout_seconds=3600, run=hf, sleep=lambda seconds: None, log=lines.append
    )
    assert reason in outcome["reason"] and hf.cancelled == cancelled
    assert [entry["job"] for entry in outcome["cancelled"]] == ["vllm", "trainer"][: len(cancelled)]


def test_hf_jobs_wait_cancels_the_server_on_timeout_interrupt_and_error(monkeypatch):
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)
    ticks = iter(range(0, 100_000, 400))
    hf = _FakeHF(stages={TRAINER_ID: ["RUNNING"], VLLM_ID: ["RUNNING"]})
    outcome = helper.wait_and_cleanup(
        TRAINER_ID, VLLM_ID, timeout_seconds=1000, run=hf, sleep=lambda s: None, clock=lambda: next(ticks),
        log=lambda line: None,
    )
    assert "no end after 1000 s" in outcome["reason"] and hf.cancelled == [VLLM_ID, TRAINER_ID]

    for error in (KeyboardInterrupt, RuntimeError):
        hf = _FakeHF(stages={TRAINER_ID: ["RUNNING"], VLLM_ID: ["RUNNING"]})

        def interrupted(seconds, error=error):
            raise error()

        with pytest.raises(error):
            helper.wait_and_cleanup(
                TRAINER_ID, VLLM_ID, timeout_seconds=3600, run=hf, sleep=interrupted, log=lambda line: None
            )
        assert hf.cancelled == [VLLM_ID, TRAINER_ID]                          # the finally block ran


def test_hf_jobs_submit_refuses_a_public_bucket_a_dirty_tree_and_cleans_up_a_half_start(monkeypatch, capsys, tmp_path):
    helper = _load_script("hf_jobs_probe_sync", monkeypatch)
    base = _submit_setup(helper, monkeypatch, tmp_path)

    for hf in (_FakeHF(private=False), _FakeHF(private=None), _FakeHF(fail=["buckets info"])):
        assert helper.main([*base, "--submit", "--wait"], run=hf) == 2
        assert hf.verbs() == ["buckets info"]                                 # nothing uploaded, nothing submitted
    assert "stopped before any job was submitted" in capsys.readouterr().out

    hf = _FakeHF(fail=["buckets cp"])
    assert helper.main([*base, "--submit"], run=hf) == 2 and "jobs run" not in hf.verbs()

    # The server started and the trainer was refused: the server is cancelled, by its id.
    hf = _FakeHF(run_ids=[VLLM_ID])
    assert helper.main([*base, "--submit", "--wait"], run=hf) == 3
    assert hf.cancelled == [VLLM_ID] and "jobs inspect" not in hf.verbs()

    # Without --wait the server is left running, and the message says how to stop it.
    hf = _FakeHF()
    assert helper.main([*base, "--submit"], run=hf) == 0
    assert hf.cancelled == [] and f"hf jobs cancel {VLLM_ID}" in capsys.readouterr().out

    dirty = _submit_setup(helper, monkeypatch, tmp_path, dirty=[" M scripts/edgethink/gate12_probe.py"])
    with pytest.raises(SystemExit, match="differ from HEAD"):
        helper.main([*dirty, "--submit"], run=_FakeHF())
    assert helper.main([*dirty, "--submit", "--allow-dirty"], run=_FakeHF()) == 0


def test_wait_for_host_dns_retries_until_the_alias_resolves():
    import socket

    lookups: list[str] = []
    slept: list[float] = []
    now = [0.0]

    def resolve(host):
        lookups.append(host)
        if len(lookups) < 4:
            raise socket.gaierror(-2, "Name or service not known")
        return "10.0.0.7"

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    found = probe._wait_for_host_dns(
        "http://group-vllm:8000", timeout=900.0, interval=5.0, resolve=resolve, sleep=sleep, clock=lambda: now[0]
    )
    assert found == {"host": "group-vllm", "address": "10.0.0.7", "lookups": 4, "seconds": 15.0}
    assert lookups == ["group-vllm"] * 4 and slept == [5.0, 5.0, 5.0]

    # A host that resolves at once costs one lookup and no sleep.
    local = probe._wait_for_host_dns("http://localhost:8000", resolve=lambda host: "127.0.0.1", sleep=sleep)
    assert local["lookups"] == 1
    assert len(slept) == 3

    def never(host):
        raise socket.gaierror(-2, "Name or service not known")

    with pytest.raises(TimeoutError, match="did not resolve in 20 s .5 lookups."):
        probe._wait_for_host_dns("http://gone:8000", timeout=20.0, resolve=never, sleep=sleep, clock=lambda: now[0])
    with pytest.raises(ValueError, match="no host"):
        probe._wait_for_host_dns("vllm:8000", resolve=never)
    # Only a failed lookup is retried: any other error is not a server that is still starting.
    with pytest.raises(OSError, match="network down"):
        probe._wait_for_host_dns("http://x:1", resolve=lambda host: (_ for _ in ()).throw(OSError("network down")))


def test_live_engine_waits_for_dns_before_halos_client_resolves_the_host(monkeypatch):
    order: list[str] = []

    class Client:
        def __init__(self, base_url, group_port, connection_timeout):
            order.append(f"client({base_url}, timeout={connection_timeout})")

        def init_communicator(self, device):
            order.append("init_communicator")

    registry = types.ModuleType("halo.weight_sync.registry")
    registry.resolve_weight_sync_client = lambda name: Client
    for name in ("halo", "halo.weight_sync"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.weight_sync.registry", registry)
    monkeypatch.setattr(
        probe, "_wait_for_host_dns",
        lambda base_url: order.append("dns") or {"host": "vllm", "address": "10.0.0.7", "lookups": 3, "seconds": 10.0},
    )
    engine = probe.LiveVLLMEngine("http://vllm:8000", "cuda:0")
    assert order == ["dns", "client(http://vllm:8000, timeout=900)", "init_communicator"]
    assert engine.dns["lookups"] == 3


# ---------------------------------------------------------------------------
# check-attn, the model-load checks and the CPU Modal function
# ---------------------------------------------------------------------------


def _fake_e4b_config():
    return types.SimpleNamespace(
        model_type="gemma4",
        _attn_implementation=None,
        text_config=types.SimpleNamespace(model_type="gemma4_text", _attn_implementation=None),
        vision_config=types.SimpleNamespace(model_type="gemma4_vision", _attn_implementation=None),
        audio_config=types.SimpleNamespace(model_type="gemma4_audio", _attn_implementation=None),
    )


def _fake_build(auto_class, config, attn_implementation):
    """What transformers does with ``attn_implementation``: a string reaches every tower, a dictionary names towers,
    and the audio tower raises when SDPA is asked of it by name. The model is the toy, built on the meta device."""
    towers = ("text_config", "vision_config", "audio_config")
    if isinstance(attn_implementation, dict):
        config._attn_implementation = attn_implementation.get("", "sdpa")       # unnamed: the default, sdpa
        requested = {key: attn_implementation.get(key) for key in towers}
    else:
        config._attn_implementation = attn_implementation
        requested = dict.fromkeys(towers, attn_implementation)
    if requested["audio_config"] not in (None, "eager"):
        raise ValueError("Gemma4AudioModel does not support an attention implementation through sdpa yet.")
    for key in towers:
        default = "eager" if key == "audio_config" else "sdpa"                # a default falls back without raising
        getattr(config, key)._attn_implementation = requested[key] or default
    with torch.device("meta"):
        model = probe.build_toy_probe_model(0).model
    model.config = config
    return model


def test_attn_check_passes_on_the_per_tower_dictionary_and_reproduces_the_failure():
    report, checks = probe.run_attn_check(_fake_e4b_config, _fake_build, expected_wrapped=24)
    names = by_name(checks)
    for label in ("sdpa", "sdpa_flex_sliding"):
        assert names[f"per_tower_attention[{label}]"].status == PASS
        assert names[f"single_label_refused_by_audio_tower[{label}]"].status == PASS
        assert "Gemma4AudioModel" in names[f"single_label_refused_by_audio_tower[{label}]"].detail
    assert not probe._failed(checks)
    # Two Auto classes for the dictionary under test, one for each recorded variant: (2 + 3) builds a label.
    assert len(report["builds"]) == 10 and report["root_key_set"] is True
    primary = [entry for entry in report["builds"] if entry["variant"] == "per_tower"]
    assert {entry["auto_class"] for entry in primary} == set(probe.ATTN_CHECK_AUTO_CLASSES)
    assert all(entry["wrapped_linears"] == 24 and entry["manifest_violations"] == 0 for entry in primary)
    assert all(entry["towers"]["audio_config"] == "eager" for entry in primary)  # wrapped on meta, without weights
    no_root = [entry for entry in report["builds"] if entry["variant"] == "per_tower_other_root"]
    assert all(entry["built"] and "" not in entry["attn_implementation"] for entry in no_root)


def test_attn_check_fails_when_the_dictionary_does_not_do_its_job():
    def audio_ignores_the_dictionary(auto_class, config, attn_implementation):
        model = _fake_build(auto_class, config, attn_implementation)
        config.audio_config._attn_implementation = "sdpa"
        return model

    _, checks = probe.run_attn_check(_fake_e4b_config, audio_ignores_the_dictionary, expected_wrapped=24)
    assert by_name(checks)["per_tower_attention[sdpa]"].status == FAIL

    def refuses_every_dictionary(auto_class, config, attn_implementation):
        if isinstance(attn_implementation, dict):
            raise TypeError("attn_implementation must be a string")
        return _fake_build(auto_class, config, attn_implementation)

    report, checks = probe.run_attn_check(_fake_e4b_config, refuses_every_dictionary, expected_wrapped=24)
    assert by_name(checks)["per_tower_attention[sdpa]"].status == FAIL
    assert "must be a string" in by_name(checks)["per_tower_attention[sdpa]"].detail and probe._failed(checks)

    # The wrong number of decoder linears is a failure of this check too.
    _, checks = probe.run_attn_check(_fake_e4b_config, _fake_build, expected_wrapped=258)
    assert by_name(checks)["per_tower_attention[sdpa]"].status == FAIL

    # If the single label built, the root cause as read would be wrong: reported, not hidden.
    def audio_takes_anything(auto_class, config, attn_implementation):
        if not isinstance(attn_implementation, dict):
            label = attn_implementation
            attn_implementation = {"": label, "text_config": label, "audio_config": "eager"}
        return _fake_build(auto_class, config, attn_implementation)

    _, checks = probe.run_attn_check(_fake_e4b_config, audio_takes_anything, expected_wrapped=24)
    assert by_name(checks)["single_label_refused_by_audio_tower[sdpa]"].status == WARN


def test_model_load_checks():
    notes = {
        "attn_implementation": "sdpa_flex_sliding",
        "text_attention_effective": "sdpa_flex_sliding",
        "tower_attention": {"root": "sdpa_flex_sliding", "text_config": "sdpa_flex_sliding", "audio_config": "eager"},
        "loader": "halo.auto_load_model",
        "model_class": "Gemma4ForConditionalGeneration",
    }
    assert [(c.name, c.status) for c in probe.model_load_checks(notes)] == [
        ("text_tower_attention", PASS), ("audio_tower_attention_eager", PASS), ("halo_loader", PASS)
    ]
    # Halo's loader raised and transformers loaded the checkpoint: the numbers exist, the check fails.
    fallback = {**notes, "loader": "transformers.AutoModelForCausalLM"}
    fallback["halo_loader_error"] = "ValueError: missing keys"
    halo_loader = by_name(probe.model_load_checks(fallback))["halo_loader"]
    assert halo_loader.status == FAIL and "missing keys" in halo_loader.detail
    outside = {**notes, "loader": "transformers.AutoModelForCausalLM"}
    assert by_name(probe.model_load_checks(outside))["halo_loader"].status == SKIP
    wrong = {**notes, "text_attention_effective": "eager", "tower_attention": {"audio_config": "sdpa"}}
    assert [c.status for c in probe.model_load_checks(wrong)][:2] == [FAIL, FAIL]
    assert probe.model_load_checks(None) == [] and probe.model_load_checks({"use_cache": False}) == []   # the toy


def test_check_attn_cli_is_wired(monkeypatch, tmp_path):
    args = probe.build_parser().parse_args(["check-attn"])
    assert args.handler is probe.cmd_check_attn and args.labels == "sdpa,sdpa_flex_sliding"
    assert (args.model, args.revision) == (probe.MODEL_ID, probe.MODEL_REVISION)
    fake = types.SimpleNamespace(
        __version__="5.24.1", AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a, **k: _fake_e4b_config())
    )
    monkeypatch.setattr(probe, "_transformers", lambda: fake)
    monkeypatch.setattr(probe, "_halo_attr", lambda module, name: None)
    monkeypatch.setattr(probe, "build_on_meta", _fake_build)
    monkeypatch.setattr(probe, "EXPECTED_WRAPPED_LINEARS", 24)
    out = tmp_path / "attn.json"
    assert probe.main(["check-attn", "--labels", "sdpa", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["passed"] is True and report["transformers"] == "5.24.1" and len(report["builds"]) == 5
    assert report["flex_sliding_registered"] is None and report["halo_resolves_sdpa_to_here"] == "sdpa"


def test_modal_runner_attn_meta_function_memory_and_stderr_tail(monkeypatch):
    runner = _load_script("modal_gate12", monkeypatch, without_modal=True)
    assert runner.attn_meta_command("run1_attn_meta") == [
        "python", "/opt/edgethink/scripts/edgethink/gate12_probe.py", "check-attn",
        "--out", "/mnt/halo/gate12/run1_attn_meta/check_attn.json",
    ]
    parsed = probe.build_parser().parse_args(runner.attn_meta_command("run1")[2:])
    assert parsed.handler is probe.cmd_check_attn
    assert runner.ATTN_META_TIMEOUT_S == 300 and runner.STDERR_TAIL_LINES == 60
    # 64 GiB of host memory for the GPU function by default, in the plan and settable.
    assert runner.memory_mb({}) == 65536 == runner.DEFAULT_MEMORY_MB
    assert runner.memory_mb({"EDGETHINK_MODAL_MEMORY_MB": "131072"}) == 131072
    with pytest.raises(ValueError, match="MiB"):
        runner.memory_mb({"EDGETHINK_MODAL_MEMORY_MB": "64"})
    monkeypatch.delenv("EDGETHINK_MODAL_MEMORY_MB", raising=False)
    assert runner.image_plan("H100")["memory_mb"] == 65536
    source = (REPO_ROOT / "scripts" / "edgethink" / "modal_gate12.py").read_text(encoding="utf-8")
    assert "def check_e4b_attn_meta(" in source and 'memory=_plan["memory_mb"]' in source
    cpu_function = source.split("def check_e4b_attn_meta(")[0].rsplit("@app.function(", 1)[1]
    assert "gpu=" not in cpu_function and "timeout=ATTN_META_TIMEOUT_S" in cpu_function   # no GPU is rented for it


def test_modal_runner_keeps_sixty_lines_of_stderr(monkeypatch, tmp_path):
    runner = _load_script("modal_gate12", monkeypatch, without_modal=True)
    report = tmp_path / "report.json"
    script = "import sys\n[print(f'line {i}', file=sys.stderr) for i in range(100)]\nsys.exit(3)"
    monkeypatch.setattr(runner, "REMOTE_REPO", str(tmp_path))
    result = runner.run_probe_command("probe-model", [sys.executable, "-c", script, "--out", str(report)])
    assert result["returncode"] == 3 and result["passed"] is False and result["report"] is None
    assert len(result["stderr_tail"]) == 60 and result["stderr_tail"][0] == "line 40"      # the whole traceback fits


# ---------------------------------------------------------------------------
# probe-sync's scoring row (HF Jobs run 6b103abc219d723235d44d77 stopped on it before the first push)
# ---------------------------------------------------------------------------


class _DigitTokenizer:
    """Tokenizes as Gemma does where it matters here: numbers digit by digit, other text word by word."""

    def __init__(self):
        self.vocabulary: dict[str, int] = {}

    def __call__(self, text):
        pieces: list[str] = []
        for word in text.split(" "):
            pieces += list(word) if word.isdigit() else [word]
            pieces.append(" ")
        ids = [self.vocabulary.setdefault(piece, 100 + len(self.vocabulary)) for piece in pieces[:-1]]
        return {"input_ids": ids}


def test_counting_row_alone_has_too_few_distinct_tokens_and_the_pangrams_supply_them():
    tokenizer = _DigitTokenizer()
    counting = tokenizer(probe.SYNC_ROW_TEXT)["input_ids"][:600]
    assert len(probe.fresh_first_tokens(counting)) == 10                       # what stopped the live run: 10 < 12
    assert probe.sync_rounds_planned(3, True) == 12 and probe.sync_rounds_planned(1, False) == 3

    row, fresh = probe.build_sync_row(tokenizer, 600, rounds=12)
    assert row == counting and len(row) == 600
    assert len(fresh) >= 12 and len(set(fresh)) == len(fresh) and row[0] not in fresh
    assert fresh[:10] == probe.fresh_first_tokens(counting)                    # the row's own tokens come first

    with pytest.raises(ValueError, match="distinct tokens for the control rows; 500 rounds"):
        probe.build_sync_row(tokenizer, 600, rounds=500)
    with pytest.raises(ValueError, match="holds 1 tokens"):
        probe.build_sync_row(tokenizer, 1, rounds=12)


def test_real_gemma_tokenizer_gives_the_sync_probe_enough_tokens():
    """The check that would have saved the first live run: the real tokenizer, no GPU. Runs when its file is in the
    local Hugging Face cache; never downloads."""
    tokenizers = pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    try:
        path = hub.hf_hub_download(
            probe.MODEL_ID, "tokenizer.json", revision=probe.MODEL_REVISION, local_files_only=True
        )
    except Exception:
        pytest.skip("google/gemma-4-E4B-it's tokenizer.json is not in the local cache")
    real = tokenizers.Tokenizer.from_file(path)

    def tokenizer(text):
        return {"input_ids": real.encode(text).ids}

    counting = tokenizer(probe.SYNC_ROW_TEXT)["input_ids"][:600]
    assert len(counting) == 600 and len(probe.fresh_first_tokens(counting)) < 12   # the defect, reproduced
    row, fresh = probe.build_sync_row(tokenizer, 600, probe.sync_rounds_planned(3, True))
    assert row == counting and len(fresh) >= 12 + 8                            # room to spare for a full probe


def test_sync_probe_takes_control_row_tokens_from_outside_the_row():
    pm = _wrapped_toy()
    launch = probe.build_toy_probe_model(0)
    row = probe.toy_sync_row(pm, 0)
    two_token_row = [row[0]] + [row[1], probe.TOY_CONFIDENT_TOKEN] * 12        # too few distinct tokens
    outside = [token for token in range(pm.vocab_size) if token not in two_token_row][:6]
    with pytest.raises(ValueError, match="distinct tokens besides its first"):
        probe.run_sync_probe(pm, probe.ToyNamedTensorEngine(launch), two_token_row, cycles=1, key_sweep=False)
    report, checks = probe.run_sync_probe(
        pm, probe.ToyNamedTensorEngine(launch), row, fresh_tokens=outside, cycles=1, key_sweep=False
    )
    assert not probe._failed(checks) and len(report["cycles"]) == 3
    # Parity is recorded over every position too, not only the confident ones.
    for record in report["cycles"]:
        assert record["parity_all_positions"]["positions"] == len(row) - 1
        assert record["parity_all_positions"]["positions"] >= record["parity"]["positions"]
    with pytest.raises(ValueError, match="distinct tokens besides its first"):
        probe.run_sync_probe(
            pm, probe.ToyNamedTensorEngine(launch), row, fresh_tokens=outside[:2], cycles=1, key_sweep=False
        )


def test_live_probe_sync_checks_its_row_before_loading_the_model(monkeypatch):
    class FewTokens:
        def __call__(self, text):
            return {"input_ids": [7, 8, 9] * 200}                              # two distinct tokens besides the first

    fake = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda model, **kw: FewTokens()))
    monkeypatch.setattr(probe, "_transformers", lambda: fake)

    def no_model(args):
        raise AssertionError("the model must not be loaded for a row that cannot serve the probe")

    monkeypatch.setattr(probe, "_model_factory", no_model)
    with pytest.raises(ValueError, match="2 distinct tokens for the control rows; 12 rounds"):
        probe.main(["probe-sync", "--vllm-url", "http://vllm:8000"])


# ---------------------------------------------------------------------------
# probe-sync instrumentation (push timing, all-position moves) and check-push
# ---------------------------------------------------------------------------


def test_sync_probe_times_every_push_and_records_moves_over_all_positions():
    pm = _wrapped_toy()
    row = probe.toy_sync_row(pm, 0)
    seen: list[dict] = []
    report, checks = probe.run_sync_probe(
        pm, probe.ToyNamedTensorEngine(probe.build_toy_probe_model(0)), row, cycles=2, key_sweep=False,
        on_round=seen.append,
    )
    assert not probe._failed(checks)
    records = report["cycles"]
    assert seen == records and [record["cycle"] for record in seen][0] == "initial"   # told as each round ends
    pushes = [record["push_seconds"] for record in records]
    assert all(isinstance(seconds, float) and seconds >= 0 for seconds in pushes)
    assert report["mean_push_seconds"] == pytest.approx(sum(pushes) / len(pushes), abs=1e-3)
    assert report["total_push_seconds"] == pytest.approx(sum(pushes), abs=1e-3)
    assert report["perturb_scale"] == 0.25                                    # the default is unchanged
    positions = len(row) - 1
    assert "trainer_move_all" not in records[0]                               # the first round moves from nothing
    for record in records[1:]:
        for key in ("trainer_move_all", "engine_move_all", "delta_mismatch_all"):
            assert record[key]["positions"] == positions >= record[key[: -len("_all")]]["positions"]
        assert record["delta_mismatch_all"]["mean"] == pytest.approx(0.0, abs=1e-6)   # the toy engine took them
        assert record["trainer_move_all"]["mean"] == pytest.approx(record["engine_move_all"]["mean"], abs=1e-6)
        assert record["trainer_move_all"]["mean"] > 0


def test_probe_sync_prints_one_line_per_round(capsys):
    assert probe.main(["probe-sync", "--cpu-toy", "--cycles", "1", "--skip-key-sweep", "--perturb-scale", "0.08"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("probe-sync round ")]
    rounds = [json.loads(line[len("probe-sync round "):]) for line in lines]
    assert [entry["cycle"] for entry in rounds] == ["initial", "cycle1_attention", "restore"]
    assert all("push_seconds" in entry and "parity_all_positions" in entry for entry in rounds)


def _meta_toy():
    with torch.device("meta"):
        model = probe.build_toy_probe_model(0).model
    probe.wrap_to_w3(types.SimpleNamespace(model=model, target_prefixes=probe.TARGET_PREFIXES))
    return model


def test_push_check_on_a_model_without_weights():
    model = _meta_toy()
    report, checks = probe.run_push_check(model, probe.push_named_parameters, expected_wrapped=24)
    assert [check.status for check in checks] == [PASS] * 4 and not probe._failed(checks)
    assert report["wrapped"] == report["wrapped_under_module_name"] == 24
    assert report["emitted"] == report["parameters"] and report["unsent_parameters"] == 0
    assert report["snapping_sender"] == {"status": "complete", "snapped": 24, "forwarded": report["emitted"]}
    assert all(parameter.device.type == "meta" for parameter in model.parameters())   # nothing was materialised


def test_push_check_reports_what_would_go_wrong_on_the_live_push():
    model = _meta_toy()

    def renames(module, sender):                                              # hub keys that are not module paths
        sender.scope_co_load_groups(name for name, _ in module.named_modules())
        for name, parameter in module.named_parameters():
            sender.update_named_param(name.replace("model.language_model", "language_model.model"), parameter.data)
        sender.finish_weight_update()

    report, checks = probe.run_push_check(model, renames, expected_wrapped=24)
    names = by_name(checks)
    assert names["halo_push_runs_on_wrapped_model"].status == PASS
    assert names["wrapped_weights_emitted_under_module_names"].status == WARN     # storage matching still applies live
    assert names["snapping_sender_snaps_every_wrapped_layer"].status == FAIL      # by name alone, nothing is snapped
    assert report["wrapped_under_module_name"] == 0 and len(report["renamed_examples"]) == 10

    def skips_attention(module, sender):
        for name, parameter in module.named_parameters():
            if "q_proj" not in name:
                sender.update_named_param(name, parameter.data)
        sender.finish_weight_update()

    _, checks = probe.run_push_check(model, skips_attention, expected_wrapped=24)
    assert by_name(checks)["snapping_sender_snaps_every_wrapped_layer"].status == FAIL
    assert "missing" in by_name(checks)["snapping_sender_snaps_every_wrapped_layer"].detail

    def raises(module, sender):
        raise AttributeError("'STEQuantizedLinear' object has no attribute 'in_features'")

    report, checks = probe.run_push_check(model, raises, expected_wrapped=24)
    assert by_name(checks)["halo_push_runs_on_wrapped_model"].status == FAIL and probe._failed(checks)
    assert "in_features" in report["error"] and report["snapping_sender"] == {"status": "not_run"}

    def halves(module, sender):                                               # a converter that changes a tensor
        for name, parameter in module.named_parameters():
            data = parameter.data
            sender.update_named_param(name, data[: data.shape[0] // 2] if "o_proj" in name else data)
        sender.finish_weight_update()

    _, checks = probe.run_push_check(model, halves, expected_wrapped=24)
    assert by_name(checks)["wrapped_weights_keep_their_shape"].status == FAIL


def test_check_push_cli_and_modal_function_are_wired(monkeypatch):
    args = probe.build_parser().parse_args(["check-push"])
    assert args.handler is probe.cmd_check_push
    assert (args.model, args.revision) == (probe.MODEL_ID, probe.MODEL_REVISION)
    runner = _load_script("modal_gate12", monkeypatch, without_modal=True)
    assert runner.META_STEPS == ("check-attn", "check-push")
    assert runner.meta_command("check-push", "run1_push_meta") == [
        "python", "/opt/edgethink/scripts/edgethink/gate12_probe.py", "check-push",
        "--out", "/mnt/halo/gate12/run1_push_meta/check_push.json",
    ]
    assert runner.attn_meta_command("run1") == runner.meta_command("check-attn", "run1")
    with pytest.raises(ValueError, match="unknown CPU step"):
        runner.meta_command("probe-model", "run1")
    source = (REPO_ROOT / "scripts" / "edgethink" / "modal_gate12.py").read_text(encoding="utf-8")
    cpu_function = source.split("def check_e4b_push_meta(")[0].rsplit("@app.function(", 1)[1]
    assert "gpu=" not in cpu_function and "timeout=ATTN_META_TIMEOUT_S" in cpu_function
