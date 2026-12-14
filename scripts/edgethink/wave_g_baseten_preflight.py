"""Wave G Baseten preflight: auth, model list, billing read, one Model API smoke and one Sandbox isolation smoke.

Every step merges its findings into ``logs/wave_g/baseten_preflight.json``. The key is read from ``BASETEN_API_KEY``
inside this process only; it is never printed, logged or written, and every saved body is scrubbed of it.

    python scripts/edgethink/wave_g_baseten_preflight.py models
    python scripts/edgethink/wave_g_baseten_preflight.py billing
    python scripts/edgethink/wave_g_baseten_preflight.py smoke-api --launch
    python scripts/edgethink/wave_g_baseten_preflight.py smoke-sandbox --launch
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))

from wave_g_teacher import (  # noqa: E402
    INFERENCE_URL,
    PRICES_USD_PER_MTOK,
    PRICE_SOURCE,
    cost_from_usage,
    require_key,
    scrub,
)

OUT = REPO / "logs" / "wave_g" / "baseten_preflight.json"
MANAGEMENT_URL = "https://api.baseten.co/v1"
API_CAP_USD = 0.05
SANDBOX_CAP_USD = 0.10
# https://www.baseten.co/pricing (Sandboxes): $0.0655 per vCPU-hour, $0.0211 per GiB-hour.
SANDBOX_VCPU_HOUR_USD = 0.0655
SANDBOX_GIB_HOUR_USD = 0.0211
SANDBOX_CPU = 1
SANDBOX_GIB = 8.0  # The memory is not requested; 8 GiB per vCPU, the most Baseten allocates, bounds the cost.
SANDBOX_MAX_SECONDS = 600

ISOLATION_PROGRAM = r'''
import json, os, socket, urllib.request
out = {}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3).close(); out["tcp_1_1_1_1_443"] = "connected"
except Exception as e:
    out["tcp_1_1_1_1_443"] = "failed: " + type(e).__name__
try:
    r = urllib.request.urlopen("http://example.com", timeout=3); out["http_example_com"] = "status %d" % r.status
except Exception as e:
    out["http_example_com"] = "failed: " + type(e).__name__
out["secret_like_env_names"] = sorted(k for k in os.environ if any(w in k.upper() for w in ("KEY", "TOKEN", "SECRET", "PASS", "CRED")))
out["env_name_count"] = len(os.environ)
out["fs_roots"] = sorted(os.listdir("/"))
out["uid"] = os.getuid()
out["cpu_count"] = os.cpu_count()
try:
    out["sched_affinity"] = len(os.sched_getaffinity(0))
except Exception:
    pass
for p in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/memory.max"):
    try:
        out[p] = open(p).read().strip()
    except Exception as e:
        out[p] = "unreadable: " + type(e).__name__
try:
    out["meminfo_total"] = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].strip()
except Exception as e:
    out["meminfo_total"] = "unreadable: " + type(e).__name__
st = os.statvfs("/")
out["root_fs_free_gib"] = round(st.f_bavail * st.f_frsize / 2**30, 2)
print(json.dumps(out))
'''


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def save(section: str, payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    record = load()
    record[section] = payload
    text = scrub(json.dumps(record, indent=2, sort_keys=True))
    OUT.write_text(text + "\n", encoding="utf-8")


def auth_headers() -> dict:
    return {"Authorization": f"Api-Key {require_key()}"}


def cmd_models(_: argparse.Namespace) -> None:
    result = {"checked_at": now(), "base_url": INFERENCE_URL}
    for scheme in ("Api-Key", "Bearer"):
        r = requests.get(f"{INFERENCE_URL}/models", headers={"Authorization": f"{scheme} {require_key()}"}, timeout=30)
        result[f"auth_{scheme}"] = r.status_code
        if r.ok:
            body = r.json()
    models = body.get("data", [])
    result["model_count"] = len(models)
    result["all_ids"] = sorted(m.get("id") for m in models)
    result["deepseek"] = [m for m in models if "deepseek" in str(m.get("id", "")).lower()]
    save("models", result)
    print(json.dumps({k: v for k, v in result.items() if k != "deepseek"}, indent=2))
    print(scrub(json.dumps(result["deepseek"], indent=2)))


def cmd_billing(_: argparse.Namespace) -> None:
    today = dt.date.today()
    params = {"start_date": (today - dt.timedelta(days=7)).isoformat(), "end_date": today.isoformat()}
    out = {"checked_at": now(), "endpoint": f"{MANAGEMENT_URL}/billing/usage_summary", "params": params}
    r = requests.get(out["endpoint"], params=params, headers=auth_headers(), timeout=30)
    out["status"] = r.status_code
    try:
        out["body"] = r.json()
    except ValueError:
        out["body"] = r.text[:500]
    out["balance_api"] = "none documented; the remaining credit balance is dashboard-only (owner-confirmed)"
    save("billing", out)
    print(scrub(json.dumps(out, indent=2)))


def cmd_smoke_api(args: argparse.Namespace) -> None:
    model = args.model
    max_tokens = 300
    prompt = "What is 17 + 25? Reply with the number only."
    price = PRICES_USD_PER_MTOK[model]
    worst = (200 * price["input"] + max_tokens * price["output"]) / 1e6
    if worst > API_CAP_USD:
        raise SystemExit(f"worst case ${worst:.6f} exceeds the preflight API cap ${API_CAP_USD}")
    plan = {"model": model, "max_tokens": max_tokens, "worst_case_usd": worst}
    if not args.launch:
        print("dry run:", json.dumps(plan))
        return
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    t0 = time.monotonic()
    r = requests.post(f"{INFERENCE_URL}/chat/completions", json=body, headers=auth_headers(), timeout=120)
    latency = time.monotonic() - t0
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text[:500]}
    msg = (data.get("choices") or [{}])[0].get("message", {}) if isinstance(data, dict) else {}
    usage = data.get("usage") or {}
    out = {
        **plan,
        "checked_at": now(),
        "http_status": r.status_code,
        "latency_s": round(latency, 3),
        "message_keys": sorted(msg),
        "content": msg.get("content"),
        "reasoning_content_chars": len(msg.get("reasoning_content") or ""),
        "reasoning_content_head": (msg.get("reasoning_content") or "")[:300],
        "content_has_think_tags": "<think>" in (msg.get("content") or ""),
        "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason") if isinstance(data, dict) else None,
        "usage": usage,
        "cost_usd": cost_from_usage(model, usage),
        "price_usd_per_mtok": price,
        "price_source": PRICE_SOURCE,
        "raw_response": data,
    }
    save("smoke_api", out)
    print(scrub(json.dumps({k: v for k, v in out.items() if k != "raw_response"}, indent=2)))


def cmd_max_tokens_check(args: argparse.Namespace) -> None:
    """Whether ``max_tokens`` bounds reasoning plus answer: the teacher's cap arithmetic assumes it does."""
    model, max_tokens = args.model, 24
    prompt = "Prove that the sum of the first n odd numbers is n^2, step by step."
    if not args.launch:
        print("dry run:", json.dumps({"model": model, "max_tokens": max_tokens}))
        return
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    r = requests.post(f"{INFERENCE_URL}/chat/completions", json=body, headers=auth_headers(), timeout=120)
    data = r.json()
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    out = {
        "checked_at": now(), "model": model, "max_tokens": max_tokens, "http_status": r.status_code,
        "finish_reason": choice.get("finish_reason"), "usage": usage,
        "content_chars": len((choice.get("message") or {}).get("content") or ""),
        "reasoning_chars": len((choice.get("message") or {}).get("reasoning_content") or ""),
        "max_tokens_bounds_reasoning_plus_answer": int(usage.get("completion_tokens") or 0) <= max_tokens,
        "cost_usd": cost_from_usage(model, usage),
    }
    save("max_tokens_check", out)
    print(scrub(json.dumps(out, indent=2)))


class SandboxApi:
    """The management and runtime calls Halo's BasetenSandbox makes, over plain requests (Halo does not import on this
    host)."""

    def __init__(self) -> None:
        r = requests.post(f"{MANAGEMENT_URL}/token", headers={"Authorization": f"Bearer {require_key()}"},
                          json={"scopes": ["sandboxes"]}, timeout=30)
        r.raise_for_status()
        self.headers = {"Authorization": f"Bearer {r.json()['token']}"}

    def call(self, method: str, url: str, **kw) -> requests.Response:
        return requests.request(method, url, headers=self.headers, timeout=kw.pop("timeout", 60), **kw)


def cmd_smoke_sandbox(args: argparse.Namespace) -> None:
    worst = SANDBOX_MAX_SECONDS / 3600 * (SANDBOX_CPU * SANDBOX_VCPU_HOUR_USD + SANDBOX_GIB * SANDBOX_GIB_HOUR_USD)
    plan = {"cpu": SANDBOX_CPU, "assumed_gib": SANDBOX_GIB, "max_seconds": SANDBOX_MAX_SECONDS,
            "worst_case_usd": round(worst, 6), "idle_ttl": "2m", "max_age_ttl": "10m"}
    if worst > SANDBOX_CAP_USD:
        raise SystemExit(f"worst case ${worst:.4f} exceeds the preflight sandbox cap ${SANDBOX_CAP_USD}")
    if not args.launch:
        print("dry run:", json.dumps(plan))
        return
    api = SandboxApi()
    name = f"edgethink-preflight-{uuid.uuid4().hex[:12]}"
    out = {**plan, "checked_at": now(), "name": name, "transmitted": "ISOLATION_PROGRAM only"}
    body = {
        "name": name,
        "create_if_not_exists": True,
        "image": "baseten/base-image:latest",
        "cpu": SANDBOX_CPU,
        "labels": {"app": "edgethink-preflight"},
        "lifecycle": {"expiration_policies": [
            {"type": "TTL_IDLE", "value": "2m", "action": "DELETE"},
            {"type": "TTL_MAX_AGE", "value": "10m", "action": "DELETE"},
        ]},
    }
    t0 = time.monotonic()
    created = None
    try:
        r = api.call("POST", f"{MANAGEMENT_URL}/sandboxes/instances", json=body, timeout=600)
        out["create_status"] = r.status_code
        created = r.json() if r.ok else None
        out["create_body"] = created if created else r.text[:500]
        if not created:
            # A TTL_MAX_AGE rejection is retried without it; TTL_IDLE alone still bounds the sandbox.
            body["lifecycle"]["expiration_policies"] = body["lifecycle"]["expiration_policies"][:1]
            out["max_age_ttl"] = "rejected; TTL_IDLE 2m only"
            r = api.call("POST", f"{MANAGEMENT_URL}/sandboxes/instances", json=body, timeout=600)
            out["create_status_retry"] = r.status_code
            created = r.json() if r.ok else None
            out["create_body_retry"] = created if created else r.text[:500]
        if created:
            out["created_after_s"] = round(time.monotonic() - t0, 2)
            url = created["url"].rstrip("/")
            w = api.call("PUT", f"{url}/filesystem/%2Ftmp%2Fprobe.py", json={"content": ISOLATION_PROGRAM})
            out["write_status"] = w.status_code
            p = api.call("POST", f"{url}/process", json={"command": "python3 /tmp/probe.py", "workingDir": "/",
                                                          "timeout": 30, "waitForCompletion": True}, timeout=90)
            out["process_status"] = p.status_code
            rec = p.json() if p.ok else {"text": p.text[:500]}
            out["process_exit"] = rec.get("exitCode")
            out["process_stderr"] = (rec.get("stderr") or "")[-500:]
            try:
                out["probe"] = json.loads(rec.get("stdout") or "")
            except ValueError:
                out["probe_raw"] = (rec.get("stdout") or "")[:1000]
    finally:
        d = api.call("DELETE", f"{MANAGEMENT_URL}/sandboxes/instances/{name}")
        out["delete_status"] = d.status_code
        out["held_seconds"] = round(time.monotonic() - t0, 2)
        g = api.call("GET", f"{MANAGEMENT_URL}/sandboxes/instances/{name}")
        out["get_after_delete_status"] = g.status_code
        out["get_after_delete_body"] = g.text[:300]
        lst = api.call("GET", f"{MANAGEMENT_URL}/sandboxes/instances")
        out["list_after_delete_status"] = lst.status_code
        try:
            items = lst.json()
            items = items.get("sandboxes", items.get("data", items.get("instances", items))) if isinstance(items, dict) else items
            out["list_after_delete_names"] = [i.get("name") for i in items if isinstance(i, dict)]
        except ValueError:
            out["list_after_delete_body"] = lst.text[:300]
        secs = out["held_seconds"]
        out["cost_upper_bound_usd"] = round(secs / 3600 * (SANDBOX_CPU * SANDBOX_VCPU_HOUR_USD + SANDBOX_GIB * SANDBOX_GIB_HOUR_USD), 6)
        save("smoke_sandbox", out)
    print(scrub(json.dumps(out, indent=2)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models").set_defaults(fn=cmd_models)
    sub.add_parser("billing").set_defaults(fn=cmd_billing)
    s = sub.add_parser("smoke-api")
    s.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash", choices=sorted(PRICES_USD_PER_MTOK))
    s.add_argument("--launch", action="store_true")
    s.set_defaults(fn=cmd_smoke_api)
    m = sub.add_parser("max-tokens-check")
    m.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash", choices=sorted(PRICES_USD_PER_MTOK))
    m.add_argument("--launch", action="store_true")
    m.set_defaults(fn=cmd_max_tokens_check)
    b = sub.add_parser("smoke-sandbox")
    b.add_argument("--launch", action="store_true")
    b.set_defaults(fn=cmd_smoke_sandbox)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
