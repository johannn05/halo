"""CPU unit tests for scripts/edgethink/verified_solver.py."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import verified_solver as vs  # noqa: E402


def test_allowlisted_operations_and_security_refusals():
    ex = vs.LocalBoundedToolExecutor()
    try:
        # 1. Arithmetic (incl. degree trig helpers added in Wave 1 scaffolding)
        r1 = ex.execute(vs.ToolCall("arithmetic", {"expression": "exp(15000 / (8.314 * 298))"}))
        assert r1.ok and math.isclose(r1.output["result"], 425.95, rel_tol=1e-3)
        r1_deg = ex.execute(vs.ToolCall("arithmetic", {"expression": "cosd(60) + sind(30) + tand(45)"}))
        assert r1_deg.ok and math.isclose(r1_deg.output["result"], 2.0, rel_tol=1e-9)
        r1_rad = ex.execute(vs.ToolCall("arithmetic", {"expression": "degrees(radians(180))"}))
        assert r1_rad.ok and math.isclose(r1_rad.output["result"], 180.0, rel_tol=1e-9)

        # Disallowed code injection / dunder / import attempts MUST be refused
        for bad_expr in (
            "__import__('os').system('echo hi')",
            "(1).__class__.__base__",
            "open('/etc/passwd')",
            "2 ** 100000",
        ):
            bad = ex.execute(vs.ToolCall("arithmetic", {"expression": bad_expr}))
            assert not bad.ok and bad.error_class in ("disallowed_operation", "validation_error")

        # 2. Unit conversion
        r2 = ex.execute(vs.ToolCall("unit_conversion", {"value": 580, "from_unit": "ueV", "to_unit": "meV"}))
        assert r2.ok and math.isclose(r2.output["value"], 0.58, rel_tol=1e-9)
        r2_temp = ex.execute(vs.ToolCall("unit_conversion", {"value": 25.0, "from_unit": "C", "to_unit": "K"}))
        assert r2_temp.ok and math.isclose(r2_temp.output["value"], 298.15, rel_tol=1e-9)
        r2_bad = ex.execute(vs.ToolCall("unit_conversion", {"value": 1.0, "from_unit": "m", "to_unit": "kg"}))
        assert not r2_bad.ok and r2_bad.error_class == "validation_error"

        # 3. Solve equation (quadratic & linear system)
        r3 = ex.execute(vs.ToolCall("solve_equation", {"kind": "quadratic", "coefficients": [1, -53, 196]}))
        assert r3.ok and r3.output["real_roots"] == [4.0, 49.0]
        r3_lin = ex.execute(
            vs.ToolCall("solve_equation", {"kind": "linear_system", "matrix_a": [[2, 1], [1, -1]], "vector_b": [5, 1]})
        )
        assert r3_lin.ok and [round(x, 6) for x in r3_lin.output["solution"]] == [2.0, 1.0]

        # 4. Matrix ops
        r4_det = ex.execute(vs.ToolCall("matrix_ops", {"op": "det", "a": [[3, 8], [4, 6]]}))
        assert r4_det.ok and math.isclose(r4_det.output["result"], -14.0, rel_tol=1e-9)
        r4_inv = ex.execute(vs.ToolCall("matrix_ops", {"op": "inverse", "a": [[4, 7], [2, 6]]}))
        assert r4_inv.ok and math.isclose(r4_inv.output["result"][0][0], 0.6, rel_tol=1e-9)

        # 5. Statistics
        r5 = ex.execute(vs.ToolCall("statistics", {"op": "linear_regression", "x": [1, 2, 3, 4], "y": [3, 5, 7, 9]}))
        assert r5.ok and math.isclose(r5.output["slope"], 2.0, rel_tol=1e-9) and math.isclose(r5.output["intercept"], 1.0, rel_tol=1e-9)

        # 6. Unknown tool & schema errors
        assert ex.execute(vs.ToolCall("bash", {"cmd": "ls"})).error_class == "unknown_tool"
        assert ex.execute(vs.ToolCall("arithmetic", {"bad_key": "1+1"})).error_class == "schema_error"
    finally:
        ex.close()


def test_parse_gemma4_native_tool_call_and_timeout_and_bounds(monkeypatch):
    call, err = vs.parse_bounded_tool_call(
        '<|channel>thought\nCompute ratio<channel|><|tool_call>call:arithmetic{expression:<|"|>10+32<|"|>}<tool_call|>'
    )
    assert err is None and call is not None
    assert call.tool == "arithmetic" and call.arguments == {"expression": "10+32"}

    bad_call, bad_err = vs.parse_bounded_tool_call("<|tool_call>call:arithmetic{broken")
    assert bad_call is None and bad_err == "malformed_native_tool_call_tag"

    # Timeout enforcement
    def slow_dispatch(*_a, **_k):
        time.sleep(0.4)
        return {"result": 1.0}

    monkeypatch.setattr(vs, "_dispatch_operation", slow_dispatch)
    ex = vs.LocalBoundedToolExecutor(bounds={"per_call_timeout_seconds": 0.05})
    try:
        res = ex.execute(vs.ToolCall("arithmetic", {"expression": "1+1"}))
        assert not res.ok and res.error_class == "timeout"
    finally:
        ex.close()


def test_baseten_adapter_enforces_non_isolated_disclosure_and_cleanup():
    class FakeResult:
        def __init__(self, stdout: str):
            self.stdout = stdout

    class FakeSandbox:
        def __init__(self):
            self.closed = False
            self.calls = []

        def run(self, code: str, *, stdin: str, timeout: float):
            self.calls.append((code, stdin, timeout))
            req = json.loads(stdin)
            assert req["tool"] == "arithmetic"
            return FakeResult(json.dumps({"ok": True, "output": {"result": 42.0}}))

        def close(self):
            self.closed = True

    fake = FakeSandbox()
    ex = vs.BasetenBoundedToolExecutor(sandbox_factory=lambda: fake)
    assert ex.network_isolated is False
    res = ex.execute(vs.ToolCall("arithmetic", {"expression": "40+2"}))
    assert res.ok and res.output == {"result": 42.0}
    assert ex.sessions_created == 1 and len(fake.calls) == 1
    ex.close()
    assert fake.closed is True


def test_multi_turn_solver_loop_and_matched_metrics_with_hidden_gold():
    mock_model = vs.MockModelBackend({
        "TASK_A": [
            vs.GenerationStep(
                text='Let me compute.<|tool_call>call:arithmetic{expression:<|"|>200*0.85<|"|>}<tool_call|>',
                generated_tokens=20,
                gpu_seconds=0.1,
            ),
            vs.GenerationStep(
                text="The tool gave 170.0, so the answer is \\boxed{170}.",
                generated_tokens=15,
                gpu_seconds=0.08,
            ),
        ],
        "TASK_B": [
            vs.GenerationStep(
                text='Try unknown tool.<|tool_call>call:shell{cmd:<|"|>ls<|"|>}<tool_call|>',
                generated_tokens=18,
                gpu_seconds=0.09,
            ),
            vs.GenerationStep(
                text="Without tool I guess \\boxed{99}.",
                generated_tokens=12,
                gpu_seconds=0.06,
            ),
        ],
    })
    ex = vs.LocalBoundedToolExecutor()
    try:
        r_a = vs.solve_task_with_tools(task_id="tA", question="TASK_A: find 85% of 200", model=mock_model, executor=ex)
        r_b = vs.solve_task_with_tools(task_id="tB", question="TASK_B: find x", model=mock_model, executor=ex)
    finally:
        ex.close()

    assert r_a["completed"] and r_a["extracted_answer"] == "170"
    assert r_a["tool_calls"][0]["output_used"] is True
    assert r_b["tool_calls"][0]["result"]["error_class"] == "unknown_tool"

    metrics = vs.compute_solver_metrics(
        [r_a, r_b],
        hidden_golds={"tA": "170", "tB": "10"},
        no_tool_correct_by_task={"tA": False, "tB": False},
    )
    assert metrics["verified_correct"] == 1
    assert metrics["verified_correctness"] == 0.5
    assert metrics["total_tool_calls"] == 2
    assert metrics["valid_tool_call_rate"] == 0.5
    assert metrics["invalid_tool_call_rate"] == 0.5
    assert metrics["successful_execution_rate"] == 0.5
    assert metrics["use_of_returned_results_rate"] == 1.0
    assert metrics["unnecessary_call_rate_vs_no_tool"] == 0.0
    assert metrics["total_system_cost_per_correct_usd"] > 0


def test_baseten_fixed_runner_executes_all_five_tools_via_subprocess(tmp_path):
    import subprocess  # noqa: PLC0415

    runner_src = vs.build_baseten_fixed_runner()
    assert "__file__" not in runner_src
    runner_file = tmp_path / "fixed_runner.py"
    runner_file.write_text(runner_src, encoding="utf-8")
    cases = [
        ({"tool": "arithmetic", "arguments": {"expression": "exp(15000/(8.314*298))"}}, True),
        ({"tool": "unit_conversion", "arguments": {"value": 25.0, "from_unit": "C", "to_unit": "K"}}, True),
        ({"tool": "solve_equation", "arguments": {"kind": "quadratic", "coefficients": [1, -5, 6]}}, True),
        ({"tool": "matrix_ops", "arguments": {"op": "det", "a": [[3, 8], [4, 6]]}}, True),
        ({"tool": "statistics", "arguments": {"op": "summary", "x": [1, 2, 3, 4]}}, True),
        ({"tool": "arithmetic", "arguments": {"expression": "__import__('os').system('echo pwn')"}}, False),
    ]
    for req, expect_ok in cases:
        proc = subprocess.run(
            [sys.executable, "-I", str(runner_file)],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out["ok"] is expect_ok


def test_p01_pilot_runner_template_bundle_and_multiturn_loop(tmp_path):
    import jinja2  # noqa: PLC0415

    import hf_jobs_bundle as bundles  # noqa: PLC0415
    import run_verified_solver_pilot as pilot  # noqa: PLC0415

    # 1. Verify HF cap and secrets
    bundle = pilot.job_bundle("pilot20_test", "a" * 64)
    assert bundle.flavor == "rtx-pro-6000"
    assert bundle.cap_dollars == 1.25
    assert bundles.worst_case_dollars(bundle) <= 1.25
    assert "BASETEN_API_KEY" in bundle.secrets and "HF_TOKEN" in bundle.secrets

    # 2. Verify REAL Gemma-4 Jinja template renders native tool declarations cleanly
    tmpl_src = pilot.TEMPLATE_PATH.read_text(encoding="utf-8")
    env = jinja2.Environment()
    tmpl = env.from_string(tmpl_src)
    rendered = tmpl.render(
        bos_token="<bos>",
        messages=[
            {"role": "system", "content": pilot.TOOL_SYSTEM_INSTRUCTION},
            {"role": "user", "content": "Compute 6*7.\n\nPut your final answer in \\boxed{}."},
        ],
        tools=pilot.OPENAI_TOOL_SPECS,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert "<|tool>declaration:arithmetic{" in rendered
    assert "<|tool>declaration:unit_conversion{" in rendered
    assert "<|tool>declaration:matrix_ops{" in rendered
    assert rendered.endswith("<|turn>model\n")

    # 3. Verify multi-turn solve_single_task with balanced thought channels and native Gemma-4 tool responses
    class _FakeSubprocSandbox:
        def __init__(self):
            self.closed = False

        def run(self, code: str, *, stdin: str, timeout: float):
            import subprocess  # noqa: PLC0415

            script_path = tmp_path / "sb_runner.py"
            script_path.write_text(code, encoding="utf-8")
            p = subprocess.run([sys.executable, "-I", str(script_path)], input=stdin, capture_output=True, text=True, timeout=timeout)
            return type("R", (), {"stdout": p.stdout, "stderr": p.stderr, "error": None, "timed_out": False})()

        def close(self):
            self.closed = True

    ex = vs.BasetenBoundedToolExecutor(sandbox_factory=_FakeSubprocSandbox)
    replies = iter([
        {
            "choices": [{
                "text": '<|channel>thought\nCompute 6*7.<channel|><|tool_call>call:arithmetic{expression:<|"|>6*7<|"|>}<tool_call|>',
                "finish_reason": "stop",
                "stop_reason": "<tool_call|>",
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        },
        {
            "choices": [{
                "text": "The tool returned 42.0.<channel|>Therefore, \\boxed{42}.<turn|>",
                "finish_reason": "stop",
                "stop_reason": None,
            }],
            "usage": {"prompt_tokens": 170, "completion_tokens": 18},
        },
    ])
    try:
        trace = pilot.solve_single_task(
            task={"id": "t1", "domain": "math", "stratum": "math", "answer_type": "math", "problem": "Find 6*7", "seed": 9400000},
            model_id="h3_qat_4",
            condition="h3_qat_4__with_tools",
            with_tools=True,
            initial_prompt=rendered,
            executor=ex,
            exec_lock=None,
            post_fn=lambda _body: next(replies),
        )
    finally:
        ex.close()

    assert trace["generated_tokens"] == 43
    assert len(trace["tool_calls"]) == 1
    assert trace["tool_calls"][0]["result"]["ok"] is True
    assert trace["tool_calls"][0]["result"]["output"]["result"] == 42.0
    assert trace["tool_calls"][0]["output_used"] is True
    assert trace["final_assistant_text"].count("<|channel>thought\n") == 2
    assert trace["final_assistant_text"].count("<channel|>") == 2
    assert "\\boxed{42}" in trace["final_assistant_text"]

    # 4. Verify extract_gradable_final_turn produces single-channel text matching verify_answer_v2
    gradable = pilot.extract_gradable_final_turn(trace)
    assert gradable.startswith("<|channel>thought\n")
    assert gradable.count("<|channel>thought\n") == 1
    assert gradable.count("<channel|>") == 1
    assert not gradable.endswith("<turn|>")
    assert "\\boxed{42}" in gradable


def test_eval80_scaffolding_dedup_mcq_prompt_and_bundle(tmp_path):
    import hf_jobs_bundle as bundles  # noqa: PLC0415
    import run_verified_solver_pilot as pilot  # noqa: PLC0415

    # 1. eval80 bundle checks
    b80 = pilot.job_bundle("eval80_run1", "b" * 64, suite="eval80")
    assert b80.timeout_minutes == 45
    assert b80.cap_dollars == 2.10
    assert bundles.worst_case_dollars(b80) <= 2.10
    assert len(pilot.suite_conditions("eval80")) == 6
    assert "stock_bf16__with_tools" in pilot.suite_conditions("eval80")

    # 2. Shared MCQ prompt formatting
    mcq_p = pilot.build_user_prompt("Choose A or B.", answer_type="mcq")
    assert "single option letter" in mcq_p and "\\boxed{}" in mcq_p
    num_p = pilot.build_user_prompt("Compute 2+2.", answer_type="numeric")
    assert "single option letter" not in num_p and "\\boxed{}" in num_p

    # 3. Duplicate-call deduplication avoids second sandbox call and preserves budget
    exec_count = 0

    class _CountingSandbox:
        def run(self, code: str, *, stdin: str, timeout: float):
            nonlocal exec_count
            exec_count += 1
            return type("R", (), {"stdout": json.dumps({"ok": True, "output": {"result": 0.5}}), "stderr": "", "error": None, "timed_out": False})()

        def close(self):
            pass

    ex = vs.BasetenBoundedToolExecutor(sandbox_factory=_CountingSandbox)
    replies = iter([
        {
            "choices": [{
                "text": '<|channel>thought\nTry cosd.<channel|><|tool_call>call:arithmetic{expression:<|"|>cosd(60)<|"|>}<tool_call|>',
                "finish_reason": "stop",
                "stop_reason": "<tool_call|>",
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 15},
        },
        {
            "choices": [{
                "text": 'Call again.<channel|><|tool_call>call:arithmetic{expression:<|"|>cosd(60)<|"|>}<tool_call|>',
                "finish_reason": "stop",
                "stop_reason": "<tool_call|>",
            }],
            "usage": {"prompt_tokens": 140, "completion_tokens": 14},
        },
        {
            "choices": [{
                "text": "Cached 0.5.<channel|>\\boxed{0.5}<turn|>",
                "finish_reason": "stop",
                "stop_reason": None,
            }],
            "usage": {"prompt_tokens": 190, "completion_tokens": 10},
        },
    ])
    try:
        tr = pilot.solve_single_task(
            task={"id": "t_dup", "domain": "physics", "stratum": "stem", "answer_type": "numeric", "problem": "Find cos(60 deg)", "seed": 9500001},
            model_id="h3_qat_4",
            condition="h3_qat_4__with_tools",
            with_tools=True,
            initial_prompt="<bos>",
            executor=ex,
            exec_lock=None,
            post_fn=lambda _b: next(replies),
        )
    finally:
        ex.close()

    assert exec_count == 1
    assert tr["duplicate_cached_calls"] == 1
    assert tr["prompt_tokens_initial"] == 100
    assert tr["prompt_tokens_total"] == 430
    assert tr["first_call_wall_seconds"] is not None
    assert tr["tool_calls"][0]["duplicate_cached"] is False
    assert tr["tool_calls"][1]["duplicate_cached"] is True
    assert "duplicate_cached:true" in tr["turns"][1]["appended_tool_response"]
    grad_dup = pilot.extract_gradable_final_turn(tr)
    assert "\\boxed{0.5}" in grad_dup


def test_expanded_trusted_baseten_dispatcher_tools_and_security_guards(tmp_path):
    """Verify verify_substitution, number_theory, combinatorics, poly_calculus, and expanded unit_conversion
    both in LocalBoundedToolExecutor AND inside the standalone pure-stdlib _BASETEN_FIXED_RUNNER subprocess."""
    import subprocess  # noqa: PLC0415

    ex = vs.LocalBoundedToolExecutor()
    try:
        # 1. verify_substitution (equality, multi-equation system, inequality, false candidate, injection refusal)
        r_eq = ex.execute(vs.ToolCall("verify_substitution", {
            "equation": "2*x^2 - 5*x + 2 = 0",
            "substitutions": {"x": 2.0},
        }))
        assert r_eq.ok and r_eq.output["all_satisfied"] is True and r_eq.output["satisfied"] is True

        r_bad_cand = ex.execute(vs.ToolCall("verify_substitution", {
            "equation": "2*x^2 - 5*x + 2 = 0",
            "substitutions": {"x": 3.0},
        }))
        assert r_bad_cand.ok and r_bad_cand.output["all_satisfied"] is False

        r_sys = ex.execute(vs.ToolCall("verify_substitution", {
            "equations": ["x + y = 7", "x*y = 12", "x < y"],
            "substitutions": {"x": 3, "y": 4},
        }))
        assert r_sys.ok and r_sys.output["all_satisfied"] is True

        for bad_sub in (
            {"equation": "__import__('os').system('id') = 0", "substitutions": {"x": 1}},
            {"equation": "x = 1", "substitutions": {"__builtins__": 1}},
            {"equation": "x.__class__ = 1", "substitutions": {"x": 1}},
        ):
            bad_r = ex.execute(vs.ToolCall("verify_substitution", bad_sub))
            assert not bad_r.ok and bad_r.error_class in ("disallowed_operation", "validation_error")

        # 2. number_theory
        r_pf = ex.execute(vs.ToolCall("number_theory", {"op": "prime_factorize", "n": 360}))
        assert r_pf.ok and r_pf.output["factors"] == {"2": 3, "3": 2, "5": 1} and r_pf.output["num_divisors"] == 24
        r_phi = ex.execute(vs.ToolCall("number_theory", {"op": "totient", "n": 36}))
        assert r_phi.ok and r_phi.output["totient"] == 12
        r_mp = ex.execute(vs.ToolCall("number_theory", {"op": "mod_pow", "a": 7, "exp": 256, "mod": 13}))
        assert r_mp.ok and r_mp.output["result"] == pow(7, 256, 13)
        r_inv = ex.execute(vs.ToolCall("number_theory", {"op": "mod_inverse", "a": 3, "mod": 11}))
        assert r_inv.ok and r_inv.output["result"] == 4
        r_gl = ex.execute(vs.ToolCall("number_theory", {"op": "gcd_lcm", "values": [12, 18, 30]}))
        assert r_gl.ok and r_gl.output["gcd"] == 6 and r_gl.output["lcm"] == 180
        r_crt = ex.execute(vs.ToolCall("number_theory", {"op": "crt", "remainders": [2, 3, 2], "moduli": [3, 5, 7]}))
        assert r_crt.ok and r_crt.output["solution"] == 23 and r_crt.output["modulus"] == 105
        # Inconsistent CRT refused cleanly
        r_crt_bad = ex.execute(vs.ToolCall("number_theory", {"op": "crt", "remainders": [1, 2], "moduli": [4, 6]}))
        assert not r_crt_bad.ok and r_crt_bad.error_class == "validation_error"

        # 3. combinatorics
        assert ex.execute(vs.ToolCall("combinatorics", {"op": "nCr", "n": 10, "r": 3})).output["result"] == 120
        assert ex.execute(vs.ToolCall("combinatorics", {"op": "nPr", "n": 5, "r": 3})).output["result"] == 60
        assert ex.execute(vs.ToolCall("combinatorics", {"op": "multinomial", "counts": [2, 2, 1]})).output["result"] == 30
        assert ex.execute(vs.ToolCall("combinatorics", {"op": "derangements", "n": 5})).output["result"] == 44
        assert ex.execute(vs.ToolCall("combinatorics", {"op": "catalan", "n": 5})).output["result"] == 42
        r_bp = ex.execute(vs.ToolCall("combinatorics", {"op": "binomial_prob", "n": 10, "k": 3, "p": 0.5}))
        assert r_bp.ok and math.isclose(r_bp.output["pmf"], 120 / 1024, rel_tol=1e-9)

        # 4. poly_calculus (evaluate, derivative, integral, real_roots incl. cubic & double root)
        r_pe = ex.execute(vs.ToolCall("poly_calculus", {"op": "evaluate", "coefficients": [1, -6, 11, -6], "x": 2}))
        assert r_pe.ok and math.isclose(r_pe.output["value"], 0.0, abs_tol=1e-12)
        r_pd = ex.execute(vs.ToolCall("poly_calculus", {"op": "derivative", "coefficients": [1, 0, -3, 2], "order": 1, "x": 2}))
        assert r_pd.ok and r_pd.output["coefficients"] == [3.0, 0.0, -3.0] and math.isclose(r_pd.output["value_at_x"], 9.0)
        r_pi = ex.execute(vs.ToolCall("poly_calculus", {"op": "integral", "coefficients": [3, 0, 1], "a": 0, "b": 2}))
        assert r_pi.ok and math.isclose(r_pi.output["definite_integral"], 10.0, rel_tol=1e-9)
        r_pr = ex.execute(vs.ToolCall("poly_calculus", {"op": "real_roots", "coefficients": [1, -6, 11, -6]}))
        assert r_pr.ok and [round(v, 4) for v in r_pr.output["real_roots"]] == [1.0, 2.0, 3.0]
        # Double root (x - 2)^2 * (x + 1) = x^3 - 3x^2 + 4
        r_pr_dbl = ex.execute(vs.ToolCall("poly_calculus", {"op": "real_roots", "coefficients": [1, -3, 0, 4]}))
        assert r_pr_dbl.ok and [round(v, 4) for v in r_pr_dbl.output["real_roots"]] == [-1.0, 2.0]

        # 5. Expanded unit_conversion (STEM force, power, charge, speed, magnetic field, capacitance, energy)
        assert math.isclose(
            ex.execute(vs.ToolCall("unit_conversion", {"value": 1000, "from_unit": "G", "to_unit": "T"})).output["value"],
            0.1, rel_tol=1e-9,
        )
        assert math.isclose(
            ex.execute(vs.ToolCall("unit_conversion", {"value": 1, "from_unit": "kWh", "to_unit": "MJ"})).output["value"],
            3.6, rel_tol=1e-9,
        )
        assert math.isclose(
            ex.execute(vs.ToolCall("unit_conversion", {"value": 72, "from_unit": "km/h", "to_unit": "m/s"})).output["value"],
            20.0, rel_tol=1e-9,
        )
        assert math.isclose(
            ex.execute(vs.ToolCall("unit_conversion", {"value": 2, "from_unit": "kN", "to_unit": "N"})).output["value"],
            2000.0, rel_tol=1e-9,
        )
    finally:
        ex.close()

    # 6. Execute ALL expanded tools inside standalone pure-stdlib _BASETEN_FIXED_RUNNER subprocess (-I isolated)
    runner_src = vs.build_baseten_fixed_runner()
    assert "__file__" not in runner_src
    runner_file = tmp_path / "expanded_baseten_runner.py"
    runner_file.write_text(runner_src, encoding="utf-8")

    subproc_cases = [
        ({"tool": "verify_substitution", "arguments": {"equation": "x^2 + y^2 = 25", "substitutions": {"x": 3, "y": 4}}}, True),
        ({"tool": "number_theory", "arguments": {"op": "crt", "remainders": [1, 4], "moduli": [3, 5]}}, True),
        ({"tool": "combinatorics", "arguments": {"op": "catalan", "n": 6}}, True),
        ({"tool": "poly_calculus", "arguments": {"op": "real_roots", "coefficients": [1, -6, 11, -6]}}, True),
        ({"tool": "unit_conversion", "arguments": {"value": 1, "from_unit": "kWh", "to_unit": "kJ"}}, True),
        ({"tool": "verify_substitution", "arguments": {"equation": "open('/etc/passwd') = 0", "substitutions": {"x": 1}}}, False),
    ]
    for req, expect_ok in subproc_cases:
        proc = subprocess.run(
            [sys.executable, "-I", str(runner_file)],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out["ok"] is expect_ok, out

