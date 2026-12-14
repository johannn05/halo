"""Mocked end-to-end integration tests for scripts/edgethink/adaptive_infer_cli.py.

Covers candidate generation, routing, confirmation, falsification, abstention, selection,
historical V2 parity, operational-status disclosure, error handling, and subprocess CLI execution.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import adaptive_infer_cli as cli  # noqa: E402
import edgethink_live_runner as live_runner  # noqa: E402
import verified_solver as vs  # noqa: E402


def _policy() -> live_runner.ControllerPolicy:
    return cli.load_controller_policy(cli.DEFAULT_POLICY_PATH, verify_sha=True)


def _thought_answer(thought: str, answer: str) -> str:
    return f"<|channel>thought\n{thought}<channel|>{answer}"


def _reply(thought: str, answer: str, *, tokens: int = 40, finish_reason: str = "stop", lp: float = -0.15) -> dict[str, Any]:
    return {
        "text": _thought_answer(thought, answer),
        "completion_tokens": tokens,
        "prompt_tokens": 30,
        "finish_reason": finish_reason,
        "mean_logprob": lp,
    }


def test_historical_v2_behavior_preserved_byte_for_byte():
    """Calling CLI with --verifier v2 must delegate verbatim to frozen edgethink_live_runner."""
    policy = _policy()
    item = cli.build_blind_item_from_prompt(
        prompt=(
            "Calculate the pH of a solution formed by mixing 50 mL of 0.10 M HCl with "
            "25 mL of 0.10 M NaOH at 25 degC. Round to 2 decimal places."
        ),
        domain="stem",
        item_id="parity-v2-1",
    )
    scripted = [
        _reply("[H+] = 2.5/75 = 1/30, pH = 1.48.", "\\boxed{1.48}"),
    ]
    ex1 = vs.LocalBoundedToolExecutor()
    ex2 = vs.LocalBoundedToolExecutor()
    try:
        ref = live_runner.run_item_mode(
            blind_item=item,
            mode="balanced_verified",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex1,
            max_tokens=2048,
            base_seed=7,
        )
        got = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v2",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex2,
            max_tokens=2048,
            base_seed=7,
        )
    finally:
        ex1.close()
        ex2.close()

    assert got["mode"] == ref["mode"] == "balanced_verified"
    assert got["chosen_text"] == ref["chosen_text"]
    assert got["chosen_key"] == ref["chosen_key"]
    assert "\\boxed{1.48}" in got["chosen_text"]
    assert got["num_candidates_generated"] == ref["num_candidates_generated"] == 1
    assert got["verifier_meta"]["verifier_confirmed_final"] == ref["verifier_meta"]["verifier_confirmed_final"] == 1
    assert got["operational_status"]["live_performance_measured"] is True
    assert got["operational_status"]["measurement_classification"] == "LIVE_MEASURED_AND_RUNNABLE"


def test_operational_status_distinguishes_live_measured_vs_replay_only():
    """Never imply live GPU measurements exist for replay-only or unmeasured modes."""
    assert cli.MEASUREMENT_STATUS_MATRIX[("balanced", "v2")]["live_performance_measured"] is True
    for mode in ("fast", "balanced", "deep"):
        assert cli.MEASUREMENT_STATUS_MATRIX[(mode, "v3a")]["operationally_runnable"] is True
        assert cli.MEASUREMENT_STATUS_MATRIX[(mode, "v3a")]["live_performance_measured"] is False
    for mode in ("fast", "deep"):
        assert cli.MEASUREMENT_STATUS_MATRIX[(mode, "v2")]["operationally_runnable"] is True
        assert cli.MEASUREMENT_STATUS_MATRIX[(mode, "v2")]["live_performance_measured"] is False


def test_v2_vs_v3a_ph_falsification_escalation_and_rescue():
    """V2 falsely confirms pH=1.50 (true 1.48); V3-A falsifies c0, escalates to c1=1.48, confirms & selects it."""
    policy = _policy()
    prompt = (
        "Calculate the pH of a solution formed by mixing 50 mL of 0.10 M HCl with "
        "25 mL of 0.10 M NaOH at 25 degC. Round to 2 decimal places and place in \\boxed{}."
    )
    item = cli.build_blind_item_from_prompt(prompt=prompt, domain="stem", item_id="ph-falsify-1")
    scripted = [
        _reply("Approx 1.50.", "\\boxed{1.50}"),
        _reply("[H+] = 2.5/75 = 1/30, pH = 1.477 -> 1.48.", "\\boxed{1.48}"),
    ]

    ex = vs.LocalBoundedToolExecutor()
    try:
        r_v2 = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v2",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
        r_v3 = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    # V2 falsely confirms 1.50 (canonicalized to 3/2) and stops at K=1
    assert r_v2["num_candidates_generated"] == 1
    assert "\\boxed{1.50}" in r_v2["chosen_text"]
    assert r_v2["candidates"][0]["verifier_status"] == "confirmed"

    # V3-A falsifies 1.50, escalates to c1=1.48 (canonicalized to 37/25), confirms 1.48, early-stops at K=2, selects 1.48
    assert r_v3["num_candidates_generated"] == 2
    assert r_v3["candidates"][0]["verifier_status"] == "falsified"
    assert r_v3["candidates"][1]["verifier_status"] == "confirmed"
    assert r_v3["candidates"][1]["verifier_scope"] == "final_answer_sufficient"
    assert "\\boxed{1.48}" in r_v3["chosen_text"]
    assert r_v3["operational_status"]["live_performance_measured"] is False


def test_v3a_ph_equivalence_confirmation_early_stops_at_k1():
    """Exact strong-acid/strong-base equivalence point confirms pH=7.00 at K=1 under V3-A."""
    policy = _policy()
    prompt = (
        "Calculate the pH of a solution formed by mixing 50 mL of 0.10 M HCl with "
        "50 mL of 0.10 M NaOH at 25 degC. Round to 2 decimal places."
    )
    item = cli.build_blind_item_from_prompt(prompt=prompt, domain="stem", item_id="ph-equiv-1")
    scripted = [_reply("Exact neutralization at 25 C.", "\\boxed{7.00}")]
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    assert rec["num_candidates_generated"] == 1
    assert rec["candidates"][0]["verifier_status"] == "confirmed"
    assert rec["candidates"][0]["verifier_scope"] == "final_answer_sufficient"
    assert rec["chosen_key"] == "7"
    assert "\\boxed{7.00}" in rec["chosen_text"]


def test_v3a_exact_integer_series_falsification_and_rescue():
    """Exact-integer series off-by-1 is falsified under V3-A (zero tolerance), rescuing on c1."""
    policy = _policy()
    # Arithmetic series: a1=1000, d=5, n=20 -> sum = 20 * (2000 + 95) / 2 = 20950
    prompt = (
        "Find the exact sum of the arithmetic series with first term a_1 = 1000, "
        "common difference d = 5, for the first 20 terms. Put your answer in \\boxed{}."
    )
    item = cli.build_blind_item_from_prompt(prompt=prompt, domain="math", item_id="series-off1")
    scripted = [
        _reply("Slip by 1.", "\\boxed{20951}"),
        _reply("20*(2000+95)/2 = 20950.", "\\boxed{20950}"),
    ]
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    assert rec["num_candidates_generated"] == 2
    assert rec["candidates"][0]["verifier_status"] == "falsified"
    assert rec["candidates"][1]["verifier_status"] == "confirmed"
    assert rec["chosen_key"] == "20950"


@pytest.mark.parametrize(
    "case_id,domain,prompt",
    [
        (
            "guard-poh",
            "stem",
            "Find the pOH of a solution formed by mixing 50 mL of 0.10 M HCl with 25 mL of 0.10 M NaOH at 25 degC.",
        ),
        (
            "guard-weak-acid",
            "stem",
            "Calculate the pH of mixing 50 mL of 0.10 M acetic acid (weak acid) with 25 mL of 0.10 M NaOH at 25 degC.",
        ),
        (
            "guard-non25c",
            "stem",
            "Calculate the pH of mixing 50 mL of 0.10 M HCl with 25 mL of 0.10 M NaOH at 50 degC.",
        ),
        (
            "guard-mod-series",
            "math",
            "Compute the sum of the arithmetic series with first term a_1 = 3, common difference d = 2, first 10 terms modulo 7.",
        ),
        (
            "guard-huge-series",
            "math",
            "Find the sum of the geometric series with first term a_1 = 1, common ratio r = 2, for the first 60 terms.",
        ),
    ],
)
def test_v3a_applicability_guards_abstain_inconclusive(case_id: str, domain: str, prompt: str):
    """V3-A applicability guards MUST abstain (inconclusive) rather than confirming or falsifying."""
    policy = _policy()
    item = cli.build_blind_item_from_prompt(prompt=prompt, domain=domain, item_id=case_id)
    scripted = [_reply("Draft.", "\\boxed{12.34}")]
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    assert rec["candidates"][0]["verifier_status"] == "inconclusive"
    assert rec["candidates"][0]["verifier_scope"] is None
    assert rec["verifier_meta"]["verifier_confirmed"] == 0
    assert rec["verifier_meta"]["verifier_falsified"] == 0
    assert rec["verifier_meta"]["verifier_inconclusive"] >= 1


def test_fast_mode_falsification_retry_vs_abstention_no_retry():
    """Fast + V3-A retries once on falsification, but does NOT retry on inconclusive abstention."""
    policy = _policy()
    ex = vs.LocalBoundedToolExecutor()
    try:
        # 1. Falsification triggers 1 repair retry
        item_fals = cli.build_blind_item_from_prompt(
            prompt="Find the sum of the arithmetic series with first term a_1 = 2, common difference d = 3, for the first 5 terms.",
            domain="math",
            item_id="fast-retry-1",
        )
        # True sum: 2 + 5 + 8 + 11 + 14 = 40
        rec_fals = cli.run_adaptive_item(
            blind_item=item_fals,
            mode="fast",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(
                [
                    _reply("Wrong.", "\\boxed{41}"),
                    _reply("Fixed.", "\\boxed{40}"),
                ]
            ),
            policy=policy,
            executor=ex,
        )
        assert rec_fals["verifier_retry_triggered"] is True
        assert rec_fals["num_candidates_generated"] == 2
        assert rec_fals["chosen_key"] == "40"

        # 2. Abstention does NOT trigger retry
        item_abs = cli.build_blind_item_from_prompt(
            prompt="Find the pOH of mixing 50 mL of 0.1 M HCl with 25 mL of 0.1 M NaOH.",
            domain="stem",
            item_id="fast-abs-1",
        )
        rec_abs = cli.run_adaptive_item(
            blind_item=item_abs,
            mode="fast",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend([_reply("Draft.", "\\boxed{12.52}")]),
            policy=policy,
            executor=ex,
        )
        assert rec_abs["verifier_retry_triggered"] is False
        assert rec_abs["num_candidates_generated"] == 1
    finally:
        ex.close()


def test_balanced_routing_escalation_k1_to_k2_to_k3_on_long_and_disagreement():
    """Long unconfirmed c0 escalates to K=2; disagreement escalates to K=3 and majority selects."""
    policy = _policy()
    # Unverifiable prose math prompt -> inconclusive/unverifiable, so long c0 escalates to K=2, then disagreement to K=3
    item = cli.build_blind_item_from_prompt(
        prompt="How many distinct ways can a committee choose a banner color theme?",
        domain="math",
        item_id="route-k3-1",
    )
    long_tok = int(policy.checkpoint_p * 1.15) + 50
    scripted = [
        _reply("Long derivation.", "\\boxed{11}", tokens=long_tok),
        _reply("Shorter derivation.", "\\boxed{12}", tokens=60),
        _reply("Third check.", "\\boxed{12}", tokens=55),
    ]
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    assert rec["num_candidates_generated"] == 3
    assert rec["chosen_key"] == "12"
    assert rec["selection_meta"]["has_disagreement"] is True


def test_ifeval_structural_repair_routing():
    """IFEval domain routes through prompt-visible structural check + 1 repair retry."""
    policy = _policy()
    item = cli.build_blind_item_from_prompt(
        prompt="Respond with a valid JSON object containing keys 'city' and 'population'.",
        domain="ifeval",
        item_id="ifeval-repair-1",
        public_if_constraints=[{"kind": "json_format"}],
    )
    scripted = [
        # Missing closing <channel|> thought marker triggers deterministic thinking_channel_mode_violation
        {
            "text": "<|channel>thought\nForgot to close thought channel.",
            "completion_tokens": 30,
            "prompt_tokens": 25,
            "finish_reason": "stop",
            "mean_logprob": -0.15,
        },
        _reply("Fix JSON and close channel.", '{"city": "Rome", "population": 2800000}'),
    ]
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode="balanced",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    assert rec["structural_retry_triggered"] is True
    assert rec["num_candidates_generated"] == 2
    assert '"city": "Rome"' in rec["chosen_text"]


def test_deep_mode_k5_verification_and_selection():
    """Deep + V3-A generates K=5 candidates, verifies all 5, and selects verified candidate over falsified majority."""
    policy = _policy()
    # Sum of first 5 terms of a1=2, d=3 -> 40
    item = cli.build_blind_item_from_prompt(
        prompt="Find the sum of the arithmetic series with first term a_1 = 2, common difference d = 3, for the first 5 terms.",
        domain="math",
        item_id="deep-k5-1",
    )
    scripted = [
        _reply("Wrong.", "\\boxed{41}"),
        _reply("Wrong.", "\\boxed{41}"),
        _reply("Wrong.", "\\boxed{41}"),
        _reply("Right.", "\\boxed{40}"),
        _reply("Wrong.", "\\boxed{42}"),
    ]
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode="deep",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(scripted),
            policy=policy,
            executor=ex,
        )
    finally:
        ex.close()

    assert rec["num_candidates_generated"] == 5
    assert rec["verifier_meta"]["verifier_falsified"] == 4
    assert rec["verifier_meta"]["verifier_confirmed_final"] == 1
    assert rec["chosen_key"] == "40"
    assert rec["self_critique_triggered"] is False


def test_error_handling_sandbox_failure_backend_failure_and_blind_guard(tmp_path: Path):
    """Covers sandbox tool error, blind-item gold rejection, empty prompt, and --continue-on-error + executor.close()."""
    policy = _policy()

    # 1. Empty prompt rejected
    with pytest.raises(ValueError):
        cli.build_blind_item_from_prompt(prompt="   ", domain="math")

    # 2. Gold field rejected by assert_inference_item_blind
    bad_item = cli.build_blind_item_from_prompt(prompt="2+2?", domain="math")
    bad_item["gold_answer"] = "4"
    with pytest.raises(ValueError):
        cli.run_adaptive_item(
            blind_item=bad_item,
            mode="fast",
            verifier="v3a",
            backend=cli.build_scripted_mock_backend(),
            policy=policy,
            executor=vs.LocalBoundedToolExecutor(),
        )

    # 3. Failing sandbox executor records verifier_status="error" without crashing selection
    class _FailingExecutor:
        backend_name = "mock_failing_sandbox"
        network_isolated = True
        closed = False

        def execute(self, call: vs.ToolCall) -> vs.ToolResult:
            return vs.ToolResult(ok=False, error_class="timeout", tool=call.tool, error_message="simulated timeout")

        def close(self) -> None:
            self.closed = True

    fail_ex = _FailingExecutor()
    item = cli.build_blind_item_from_prompt(
        prompt="Find the sum of the arithmetic series with first term a_1 = 2, common difference d = 3, for the first 5 terms.",
        domain="math",
        item_id="sandbox-err-1",
    )
    rec = cli.run_adaptive_item(
        blind_item=item,
        mode="fast",
        verifier="v3a",
        backend=cli.build_scripted_mock_backend([_reply("Ok.", "\\boxed{40}")]),
        policy=policy,
        executor=fail_ex,
    )
    assert rec["candidates"][0]["verifier_status"] == "error"
    assert rec["chosen_key"] == "40"

    # 4. Batch CLI --continue-on-error captures backend exception cleanly and exits 1
    in_jsonl = tmp_path / "batch.jsonl"
    in_jsonl.write_text(
        json.dumps(cli.build_blind_item_from_prompt(prompt="What is 2+2?", domain="math", item_id="b1")) + "\n",
        encoding="utf-8",
    )
    mock_resp = tmp_path / "err_resp.json"
    mock_resp.write_text(json.dumps([{"raise_error": "simulated backend 503"}]), encoding="utf-8")
    out_json = tmp_path / "batch_out.json"
    rc = cli.main(
        [
            "--mode", "balanced",
            "--verifier", "v3a",
            "--backend", "mock",
            "--input-jsonl", str(in_jsonl),
            "--mock-responses-json", str(mock_resp),
            "--continue-on-error",
            "--out-json", str(out_json),
        ]
    )
    assert rc == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_errors"] == 1
    assert payload["records"][0]["status"] == "error"
    assert "simulated backend 503" in payload["records"][0]["error_message"]


def test_subprocess_cli_end_to_end_invocation(tmp_path: Path):
    """Verify real subprocess execution of adaptive_infer_cli.py with --mode and --verifier flags."""
    mock_resp = tmp_path / "resp.json"
    mock_resp.write_text(
        json.dumps(
            [
                _reply("Mixing 50 mL 0.1M HCl + 50 mL 0.1M NaOH.", "\\boxed{7.00}"),
            ]
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "cli_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "adaptive_infer_cli.py"),
            "--mode", "balanced",
            "--verifier", "v3a",
            "--backend", "mock",
            "--domain", "stem",
            "--prompt", "Calculate the pH of mixing 50 mL of 0.10 M HCl with 50 mL of 0.10 M NaOH at 25 degC.",
            "--mock-responses-json", str(mock_resp),
            "--out-json", str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema"] == cli.SCHEMA_VERSION
    assert data["cli_config"]["mode"] == "balanced"
    assert data["cli_config"]["verifier"] == "v3a"
    assert data["operational_status"]["live_performance_measured"] is False
    assert data["records"][0]["chosen_key"] == "7"
    assert "\\boxed{7.00}" in data["records"][0]["chosen_text"]
    assert data["records"][0]["candidates"][0]["verifier_status"] == "confirmed"


class _OfflineCanonicalGemma4Tokenizer:
    """Offline canonical Gemma-4 template tokenizer backed by tracked gemma4_edgethink_train.jinja."""

    def __init__(self) -> None:
        from evaluation import gemma4_tokenizer as gt  # noqa: PLC0415

        self._gt = gt
        self._tpl = gt.EDGETHINK_TRAIN_TEMPLATE.read_text(encoding="utf-8")

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        tools: Any = None,
    ) -> str:
        assert tokenize is False
        msgs = list(messages)
        if not enable_thinking:
            msgs = [{"role": "system", "content": self._gt.NO_THINK_SENTINEL}, *msgs]
        return self._gt.render_chat_template(
            self._tpl,
            msgs,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=bool(enable_thinking),
        )


class _CapturingLiveBackend:
    """Simulates LiveVLLMCompletionBackend (backend_kind='live_vllm_gpu') while capturing every rendered prompt."""

    backend_kind = "live_vllm_gpu"

    def __init__(self, scripted: list[dict[str, Any]]) -> None:
        self._entries = list(scripted)
        self._idx = 0
        self.prompts_seen: list[str] = []

    def complete(self, prompt: str, *, max_tokens: int, seed: int, logprobs: int | None = 1) -> live_runner.CompletionReply:
        self.prompts_seen.append(prompt)
        cur = self._entries[min(self._idx, len(self._entries) - 1)]
        self._idx += 1
        return live_runner.CompletionReply(
            text=str(cur["text"]),
            prompt_tokens=int(cur.get("prompt_tokens", 48)),
            completion_tokens=int(cur.get("completion_tokens", 36)),
            finish_reason=str(cur.get("finish_reason", "stop")),
            mean_logprob=cur.get("mean_logprob", -0.12),
            wall_seconds=0.005,
            gpu_seconds=0.005,
        )


def test_live_vllm_backend_refuses_tokenizer_none_and_prevents_double_templating():
    """Live vLLM backend MUST refuse tokenizer=None, and pre-templated inputs MUST be rejected."""
    policy = _policy()
    item = cli.build_blind_item_from_prompt(
        prompt="Compute 37 * 24 - 189 and put the final integer in \\boxed{}.",
        domain="math",
        item_id="guard-tok-none",
    )
    backend = _CapturingLiveBackend([_reply("37*24=888, 888-189=699.", "\\boxed{699}")])
    ex = vs.LocalBoundedToolExecutor()
    try:
        with pytest.raises(ValueError, match="requires a loaded Gemma-4 tokenizer"):
            cli.run_adaptive_item(
                blind_item=item,
                mode="balanced",
                verifier="v3a",
                backend=backend,
                policy=policy,
                executor=ex,
                tokenizer=None,
            )
    finally:
        ex.close()
    assert backend.prompts_seen == []

    # Double-templating guard rejects any Gemma-4 control marker in raw prompt input
    for bad_prompt in (
        "<bos>Compute 2+2.",
        "<|turn>user\nCompute 2+2.<turn|>\n<|turn>model\n",
        "<|turn>system\n<|think|><turn|>\nHello",
    ):
        with pytest.raises(ValueError, match="double-template"):
            cli.build_blind_item_from_prompt(prompt=bad_prompt, domain="math")

    # Pinned revisions verified and unpinned unknown Hub repos refused
    assert cli.PINNED_TOKENIZER_REVISIONS["google/gemma-4-E4B-it"] == "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    assert cli.PINNED_TOKENIZER_REVISIONS[cli.DEFAULT_MODEL] == "eaad65b60fe31dfd12a1c01374808e6a6cc85571"
    with pytest.raises(ValueError, match="Unpinned tokenizer repo"):
        cli.load_canonical_gemma4_tokenizer("unknown-org/unpinned-model")


def test_canonical_gemma4_prompt_rendering_thinking_on_off_and_http_payload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Canonical S1 renderer produces exact Gemma-4 special tokens for thinking=True/False and LiveVLLM payload."""
    tok = _OfflineCanonicalGemma4Tokenizer()
    item_on = cli.build_blind_item_from_prompt(prompt="What is 6 * 7?", domain="math", thinking=True)
    item_off = cli.build_blind_item_from_prompt(prompt="What is 6 * 7?", domain="math", thinking=False)

    rendered_on = live_runner._render_base_prompt(item_on, tokenizer=tok)
    rendered_off = live_runner._render_base_prompt(item_off, tokenizer=tok)

    assert rendered_on == "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nWhat is 6 * 7?<turn|>\n<|turn>model\n"
    assert rendered_off == "<bos><|turn>user\nWhat is 6 * 7?<turn|>\n<|turn>model\n"

    meta_on = cli.validate_rendered_gemma4_prompt(rendered_on, messages=item_on["messages"], thinking=True)
    meta_off = cli.validate_rendered_gemma4_prompt(rendered_off, messages=item_off["messages"], thinking=False)
    assert meta_on["has_think_marker"] is True and meta_on["bos_count"] == 1
    assert meta_off["has_think_marker"] is False and meta_off["bos_count"] == 1

    # Validator rejects double-<bos> or wrong thinking marker
    with pytest.raises(ValueError, match="exactly one <bos>"):
        cli.validate_rendered_gemma4_prompt("<bos>" + rendered_on, messages=item_on["messages"], thinking=True)
    with pytest.raises(ValueError, match="thinking marker mismatch"):
        cli.validate_rendered_gemma4_prompt(rendered_off, messages=item_on["messages"], thinking=True)

    # Verify main(--backend vllm) actually sends canonical rendered prompt + add_special_tokens=False to /v1/completions
    captured_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "text": "<|channel>thought\n6 * 7 = 42.<channel|>The answer is \\boxed{42}.",
                            "finish_reason": "stop",
                            "logprobs": {"token_logprobs": [-0.05, -0.02]},
                        }
                    ],
                    "usage": {"prompt_tokens": 24, "completion_tokens": 18},
                }
            ).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr(live_runner.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(
        cli,
        "load_canonical_gemma4_tokenizer",
        lambda ref, revision=None, local_files_only=False: (
            tok,
            {"tokenizer_source": ref, "tokenizer_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "tokenizer_class": "OfflineTest"},
        ),
    )

    out_json = tmp_path / "live_http_test.json"
    rc = cli.main(
        [
            "--mode", "balanced",
            "--verifier", "v3a",
            "--backend", "vllm",
            "--server-url", "http://127.0.0.1:8000",
            "--domain", "math",
            "--prompt", "What is 6 * 7?",
            "--out-json", str(out_json),
        ]
    )
    assert rc == 0
    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["add_special_tokens"] is False
    assert sent["skip_special_tokens"] is False
    assert sent["prompt"] == rendered_on
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["records"][0]["chosen_key"] == "42"
    assert doc["records"][0]["prompt_rendering"]["no_double_templating_verified"] is True
    assert doc["records"][0]["prompt_rendering"]["has_think_marker"] is True


@pytest.mark.parametrize(
    "mode,verifier,expected_cands,expected_key,expected_vcalls,expected_conf,expected_fals",
    [
        ("fast", "v2", 1, "3/2", 1, 1, 0),
        ("fast", "v3a", 2, "37/25", 2, 1, 1),
        ("balanced", "v2", 1, "3/2", 1, 1, 0),
        ("balanced", "v3a", 2, "37/25", 2, 1, 1),
        ("deep", "v2", 5, "3/2", 5, 5, 0),
        ("deep", "v3a", 5, "37/25", 5, 1, 4),
    ],
)
def test_all_six_modes_semantic_ph_verification_and_canonical_templating(
    mode: str,
    verifier: str,
    expected_cands: int,
    expected_key: str,
    expected_vcalls: int,
    expected_conf: int,
    expected_fals: int,
):
    """All 6 Fast|Balanced|Deep x V2|V3-A modes render canonical Gemma-4 prompts and enforce exact semantic verification."""
    policy = _policy()
    tok = _OfflineCanonicalGemma4Tokenizer()
    prompt = (
        "Calculate the pH of a solution formed by mixing 50 mL of 0.10 M HCl with "
        "25 mL of 0.10 M NaOH at 25 degC. Round to 2 decimal places and put in \\boxed{}."
    )
    item = cli.build_blind_item_from_prompt(prompt=prompt, domain="stem", item_id=f"six-ph-{mode}-{verifier}")
    if mode == "deep":
        scripted = [
            _reply("Rough 1.50.", "\\boxed{1.50}"),
            _reply("Rough 1.50.", "\\boxed{1.50}"),
            _reply("Rough 1.50.", "\\boxed{1.50}"),
            _reply("Exact -log10(1/30) = 1.48.", "\\boxed{1.48}"),
            _reply("Rough 1.50.", "\\boxed{1.50}"),
        ]
    else:
        scripted = [
            _reply("Rough 1.50.", "\\boxed{1.50}"),
            _reply("Exact -log10(1/30) = 1.48.", "\\boxed{1.48}"),
        ]
    backend = _CapturingLiveBackend(scripted)
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode=mode,
            verifier=verifier,
            backend=backend,
            policy=policy,
            executor=ex,
            tokenizer=tok,
        )
    finally:
        ex.close()

    # Every emitted prompt (including fast+v3a repair retry) must be canonically Gemma-4 templated with no double-<bos>
    assert len(backend.prompts_seen) == expected_cands
    for p_sent in backend.prompts_seen:
        assert p_sent.startswith("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n")
        assert p_sent.count("<bos>") == 1
        assert p_sent.endswith("<|turn>model\n")

    assert rec["num_candidates_generated"] == expected_cands
    assert rec["chosen_key"] == expected_key
    assert rec["verifier_meta"]["verifier_calls"] == expected_vcalls
    assert rec["verifier_meta"]["verifier_confirmed_final"] == expected_conf
    assert rec["verifier_meta"]["verifier_falsified"] == expected_fals
    assert rec["prompt_rendering"]["no_double_templating_verified"] is True


@pytest.mark.parametrize(
    "mode,verifier,expected_cands",
    [
        ("fast", "v2", 1),
        ("fast", "v3a", 1),
        ("balanced", "v2", 1),
        ("balanced", "v3a", 1),
        ("deep", "v2", 5),
        ("deep", "v3a", 5),
    ],
)
def test_all_six_modes_fast_and_legitimate_abstention_not_treated_as_failure(
    mode: str,
    verifier: str,
    expected_cands: int,
):
    """Fast mode and legitimate verifier abstentions must succeed semantically with zero errors when no verifier executes."""
    policy = _policy()
    tok = _OfflineCanonicalGemma4Tokenizer()
    item = cli.build_blind_item_from_prompt(
        prompt="Compute 37 * 24 - 189 and put the final integer in \\boxed{}.",
        domain="math",
        item_id=f"six-abs-{mode}-{verifier}",
    )
    backend = _CapturingLiveBackend([_reply("37 * 24 = 888; 888 - 189 = 699.", "\\boxed{699}")] * 5)
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec = cli.run_adaptive_item(
            blind_item=item,
            mode=mode,
            verifier=verifier,
            backend=backend,
            policy=policy,
            executor=ex,
            tokenizer=tok,
        )
    finally:
        ex.close()

    assert len(backend.prompts_seen) == expected_cands
    assert rec["num_candidates_generated"] == expected_cands
    assert rec["chosen_key"] == "699"
    assert "\\boxed{699}" in rec["chosen_text"]
    assert rec["verifier_meta"]["verifier_calls"] == 0
    assert rec["verifier_meta"]["verifier_falsified"] == 0
    if verifier == "v3a":
        assert rec["verifier_meta"]["verifier_inconclusive"] == expected_cands
    assert rec["prompt_rendering"]["no_double_templating_verified"] is True


def test_proposed_minimal_live_regression_prompts_engage_expected_v3a_verification():
    """Pre-verify that our proposed minimal live regression prompts extract cleanly and engage V3-A verification."""
    policy = _policy()
    tok = _OfflineCanonicalGemma4Tokenizer()
    ex = vs.LocalBoundedToolExecutor()
    try:
        # 1. Strong acid/base pH mixture: 60 mL 0.10 M HCl + 40 mL 0.10 M NaOH -> excess H+ = 2/100 = 0.02 M -> pH = 1.70
        ph_item = cli.build_blind_item_from_prompt(
            prompt=(
                "Calculate the pH of a solution formed by mixing 60 mL of 0.10 M HCl with "
                "40 mL of 0.10 M NaOH at 25 degC. Round to 2 decimal places and put in \\boxed{}."
            ),
            domain="stem",
            item_id="live-reg-ph",
        )
        ph_rec = cli.run_adaptive_item(
            blind_item=ph_item,
            mode="balanced",
            verifier="v3a",
            backend=_CapturingLiveBackend([_reply("[H+] = 0.02 M, pH = -log10(0.02) = 1.70.", "\\boxed{1.70}")]),
            policy=policy,
            executor=ex,
            tokenizer=tok,
        )
        assert ph_rec["chosen_key"] == "17/10"
        assert ph_rec["verifier_meta"]["verifier_calls"] == 1
        assert ph_rec["verifier_meta"]["verifier_confirmed_final"] == 1
        assert ph_rec["candidates"][0]["verifier_scope"] == "final_answer_sufficient"

        # 2. Finite geometric series: a1=3, r=2, first 10 terms -> 3*(2^10 - 1) = 3069
        geo_item = cli.build_blind_item_from_prompt(
            prompt=(
                "Find the exact sum of the geometric series with first term a_1 = 3, "
                "common ratio r = 2, for the first 10 terms. Put your final integer in \\boxed{}."
            ),
            domain="math",
            item_id="live-reg-geo",
        )
        geo_rec = cli.run_adaptive_item(
            blind_item=geo_item,
            mode="balanced",
            verifier="v3a",
            backend=_CapturingLiveBackend([_reply("3*(1024-1) = 3069.", "\\boxed{3069}")]),
            policy=policy,
            executor=ex,
            tokenizer=tok,
        )
        assert geo_rec["chosen_key"] == "3069"
        assert geo_rec["verifier_meta"]["verifier_calls"] == 1
        assert geo_rec["verifier_meta"]["verifier_confirmed_final"] == 1
        assert geo_rec["candidates"][0]["verifier_scope"] == "final_answer_sufficient"
    finally:
        ex.close()
