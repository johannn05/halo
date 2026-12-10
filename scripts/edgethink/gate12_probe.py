"""Gate 1-2 diagnostics and probes for Gemma EdgeThink.

    python scripts/edgethink/gate12_probe.py check-env
    python scripts/edgethink/gate12_probe.py probe-model  [--cpu-toy]
    python scripts/edgethink/gate12_probe.py probe-sync   --vllm-url http://host:8000 | --cpu-toy
    python scripts/edgethink/gate12_probe.py probe-resume [--cpu-toy]
    python scripts/edgethink/gate12_probe.py check-packed [--cpu-toy --manifest PATH]
    python scripts/edgethink/gate12_probe.py check-attn
    python scripts/edgethink/gate12_probe.py check-push

``check-env``    environment (GPU, driver, whitehalo) and competition repository compliance.
``check-attn``   builds the model from its config on the meta device (no weights, no GPU) under the
                 per-tower attention dictionary and its variants; needs the Halo image's transformers.
``check-push``   runs Halo's own weight push over that meta-device model, wrapped, into a sender that
                 records: the names and shapes an engine would be sent, and whether every wrapped layer is
                 snapped. Needs the Halo image; no weights, no GPU, no server.
``probe-model``  load, wrap the decoder linears to W3, chunked soft-capped forward and backward,
                 gradient placement around a sampled stop token, optimizer memory, Halo's dense
                 Gemma 4 weight-sync refusal.
``probe-sync``   Path A: push snapped W3 weights into a rollout engine over repeated
                 perturb-and-sync cycles, check that the engine took them, that no stale prefix
                 cache survives, and log-prob parity at confident positions.
``probe-resume`` five continuous steps against two steps, a checkpoint, a fresh reload and three
                 steps: weights and losses must be identical.
``check-packed`` time-boxed probe for natively served packed W3; records the verdict in the
                 precision manifest.

``--cpu-toy`` runs the same code on a small Gemma-shaped model and an in-process engine, which is
what ``tests/edgethink/test_gate12_probe.py`` exercises. Without it the model is
``google/gemma-4-E4B-it`` and the engine is a live vLLM server reached through Halo's weight-sync
client; those paths need the Halo image and a GPU and have not been run on CPU.

Every command prints its checks, writes a JSON report when ``--out`` is given, and exits non-zero
if a check failed.
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, get_args
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    from torch import nn

    from integrations import compute_parameter_checksum
    from integrations.halo import (
        GEMMA4_AUDIO_ATTN,
        GEMMA4_VISION_ATTN,
        SnappingSender,
        enable_gemma4_audio_eager_attn,
        gemma4_attn_implementation,
        tower_attn_implementations,
    )
    from integrations.halo.runtime_patch import GEMMA4_ATTN_SETS_ROOT
    from objectives import apply_logit_softcapping, build_completion_mask, chunked_qad_loss, score_teacher_chunked
    from quantization import (
        AdamWBF16,
        STEQuantizedLinear,
        build_cosine_warmup_scheduler,
        dequantize,
        load_training_checkpoint,
        save_training_checkpoint,
        wrap_decoder_linears,
    )
except ImportError:  # check-env still runs on a host without torch
    torch = None
    nn = None

EXPECTED_BASE_COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
EXPECTED_HALO_VERSION = "1.3.0"
MODEL_ID = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
EXPECTED_WRAPPED_LINEARS = 258
TARGET_PREFIXES = ("model.language_model",)
STOP_TOKEN_IDS = (1, 106, 50)
PAD_TOKEN_ID = 0
FINAL_LOGIT_SOFTCAP = 30.0
W3_BITS = 3
W3_GROUP_SIZE = 128

MAX_FILE_BYTES = 10_000_000
MAX_TOTAL_BYTES = 100_000_000
PROTECTED_FILES = ("AGENTS.md", "CLAUDE.md", "pyproject.toml", "uv.lock")
LOCAL_ONLY_PATHS = ("CLAUDE.local.md", "logs/", "artifacts/")
MIN_DRIVER_MAJOR = 580
MIN_CUDA_CAPABILITY_MAJOR = 9  # sm_90 Hopper; Blackwell is sm_100 and above
# Positions the trainer scores above this log-prob are compared; Halo's engine probe uses the same
# cut (halo/trainers/grpo/rollout/engine_preflight.py, _PROMPT_LOGPROB_CONFIDENT).
CONFIDENT_LOGPROB = -1.0
ATTENTION_KINDS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_KINDS = ("gate_proj", "up_proj", "down_proj")
DEFAULT_MANIFEST = REPO_ROOT / "configs" / "edgethink" / "precision_manifest.json"
PACKED_VERDICTS = ("token_efficiency_only", "packed_verified")
# Optional math-grader backends; evaluation.answers_match falls back to string and rational matching without them.
OPTIONAL_GRADER_PACKAGES = ("sympy", "math_verify")
# Toy model only: a small embedding scale, and a head bias on the end-of-turn token (id 106) that makes it likely
# enough to be sampled within a few tokens and to be scored above CONFIDENT_LOGPROB where it is the target.
TOY_EMBED_STD = 0.06
TOY_STOP_BIAS = 5.0
TOY_CONFIDENT_TOKEN = STOP_TOKEN_IDS[1]

PASS, FAIL, WARN, SKIP = "pass", "fail", "warn", "skip"


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""


def _failed(checks: Sequence[Check]) -> bool:
    return any(check.status == FAIL for check in checks)


def _print_checks(title: str, checks: Sequence[Check]) -> None:
    print(f"== {title} ==")
    for check in checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.detail}")
    counts = {status: sum(c.status == status for c in checks) for status in (PASS, FAIL, WARN, SKIP)}
    print(f"-- {counts[PASS]} passed, {counts[FAIL]} failed, {counts[WARN]} warnings, {counts[SKIP]} skipped")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Check):
        return asdict(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _finish(command: str, report: dict[str, Any], checks: Sequence[Check], out: Optional[str]) -> int:
    report = {"command": command, "utc": _utc_now(), **report, "checks": list(checks), "passed": not _failed(checks)}
    _print_checks(command, checks)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
        print(f"report: {path}")
    return 1 if _failed(checks) else 0


# ---------------------------------------------------------------------------
# check-env: repository compliance
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str, check: bool = True, stdin: Optional[str] = None) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        input=stdin,
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def read_base_commit(repo: Path) -> Optional[str]:
    manifest = repo / "competition" / "submission.yaml"
    if not manifest.exists():
        return None
    match = re.search(r'^base_commit: "([^"]*)"[ \t]*\r?$', manifest.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return match.group(1) if match else None


def _index_entries(repo: Path) -> dict[str, tuple[str, str]]:
    """``{path: (mode, blob)}`` of the index."""
    entries = {}
    for record in _git(repo, "ls-files", "-s", "-z").stdout.split("\0"):
        if record:
            meta, path = record.split("\t", 1)
            mode, blob, _stage = meta.split()
            entries[path] = (mode, blob)
    return entries


def _tree_entries(repo: Path, commit: str) -> dict[str, tuple[str, str]]:
    entries = {}
    for record in _git(repo, "ls-tree", "-r", "-z", commit).stdout.split("\0"):
        if record:
            meta, path = record.split("\t", 1)
            mode, _kind, blob = meta.split()
            entries[path] = (mode, blob)
    return entries


def _blob_sizes(repo: Path, blobs: Iterable[str]) -> dict[str, int]:
    blobs = sorted(set(blobs))
    if not blobs:
        return {}
    sizes = {}
    for line in _git(repo, "cat-file", "--batch-check", stdin="\n".join(blobs) + "\n").stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "blob":
            sizes[parts[0]] = int(parts[2])
    return sizes


_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{32,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def check_base_commit(repo: Path, expected: str = EXPECTED_BASE_COMMIT) -> list[Check]:
    recorded = read_base_commit(repo)
    if recorded is None:
        return [Check("base_commit", FAIL, "competition/submission.yaml has no base_commit line")]
    if recorded != expected:
        return [Check("base_commit", FAIL, f"submission.yaml records {recorded or '(empty)'}, expected {expected}")]
    if _git(repo, "cat-file", "-e", f"{expected}^{{commit}}", check=False).returncode != 0:
        return [Check("base_commit", FAIL, f"{expected} is not a commit of this repository")]
    if _git(repo, "merge-base", "--is-ancestor", expected, "HEAD", check=False).returncode != 0:
        return [Check("base_commit", FAIL, f"{expected} is not an ancestor of HEAD")]
    return [Check("base_commit", PASS, f"{expected} recorded and an ancestor of HEAD")]


def check_repository_compliance(repo: Path, base: str) -> list[Check]:
    """Competition limits on what the repository holds, measured against ``base``."""
    checks: list[Check] = []
    index = _index_entries(repo)
    base_tree = _tree_entries(repo, base)
    ours = {path: entry for path, entry in index.items() if base_tree.get(path) != entry}
    untracked = [p for p in _git(repo, "ls-files", "--others", "--exclude-standard", "-z").stdout.split("\0") if p]

    links = sorted(p for p, (mode, _) in index.items() if mode == "120000" and base_tree.get(p, ("",))[0] != "120000")
    links += sorted(p for p in untracked if os.path.islink(repo / p))
    inherited = sum(1 for mode, _ in base_tree.values() if mode == "120000")
    checks.append(
        Check("no_new_symlinks", FAIL, f"symlinks added since the base: {links[:10]}")
        if links
        else Check("no_new_symlinks", PASS, f"none added ({inherited} of Halo's own at the base are left as they are)")
    )

    gitlinks = sorted(p for p, (mode, _) in index.items() if mode == "160000")
    if ".gitmodules" in index and ".gitmodules" not in base_tree:
        gitlinks.append(".gitmodules")
    checks.append(
        Check("no_submodules", FAIL, f"submodule entries: {gitlinks[:10]}")
        if gitlinks
        else Check("no_submodules", PASS, "no gitlink entry and no .gitmodules")
    )

    nested = []
    for root, dirs, files in os.walk(repo):
        if Path(root) == repo and ".git" in dirs:
            dirs.remove(".git")
        for name in list(dirs) + files:
            if name == ".git":
                relative = (Path(root) / name).relative_to(repo).as_posix()
                if _git(repo, "check-ignore", "-q", relative, check=False).returncode != 0:
                    nested.append(relative)
        dirs[:] = [d for d in dirs if d != ".git"]
    checks.append(
        Check("no_nested_git", FAIL, f"nested .git found: {nested[:10]}")
        if nested
        else Check("no_nested_git", PASS, "no nested .git outside ignored paths")
    )

    sizes = _blob_sizes(repo, (blob for _, blob in index.values()))
    over = {path: sizes.get(blob, 0) for path, (_, blob) in index.items() if sizes.get(blob, 0) > MAX_FILE_BYTES}
    large_ours = sorted((size, path) for path, size in over.items() if path in ours)
    large_base = sorted(path for path in over if path not in ours)
    large_untracked = sorted(
        p for p in untracked if (repo / p).is_file() and (repo / p).stat().st_size > MAX_FILE_BYTES
    )
    largest = max(((sizes.get(blob, 0), p) for p, (_, blob) in ours.items()), default=(0, "-"))
    if large_ours:
        checks.append(Check("no_file_over_10mb", FAIL, f"files over 10 MB: {[(p, s) for s, p in large_ours][:10]}"))
    elif large_base or large_untracked:
        checks.append(
            Check(
                "no_file_over_10mb",
                WARN,
                f"inherited: {large_base[:5]}; untracked, do not add: {large_untracked[:5]}",
            )
        )
    else:
        checks.append(Check("no_file_over_10mb", PASS, f"largest changed file {largest[1]} is {largest[0]:,} bytes"))

    total_tracked = sum(sizes.get(blob, 0) for _, blob in index.values())
    history = {
        line.split()[0] for line in _git(repo, "rev-list", "--objects", f"{base}..HEAD").stdout.splitlines() if line
    } | {blob for _, blob in ours.values()}
    added = sum(_blob_sizes(repo, history).values())
    status = PASS if total_tracked < MAX_TOTAL_BYTES and added < MAX_TOTAL_BYTES else FAIL
    checks.append(
        Check(
            "size_under_100mb",
            status,
            f"tracked files {total_tracked:,} bytes; added since the base, history included, {added:,} bytes "
            f"(limit {MAX_TOTAL_BYTES:,} each)",
        )
    )

    for group, files in (("protected_files_unmodified", PROTECTED_FILES), ("gitignore_unmodified", (".gitignore",))):
        changed = [f for f in files if _git(repo, "diff", "--quiet", base, "--", f, check=False).returncode != 0]
        touched = [f for f in files if _git(repo, "log", "--format=%h", f"{base}..HEAD", "--", f).stdout.strip()]
        if changed or touched:
            checks.append(Check(group, FAIL, f"differs from the base: {changed}; changed in history: {touched}"))
        else:
            checks.append(Check(group, PASS, f"{', '.join(files)} identical to the base, never touched since"))

    exclude = Path(_git(repo, "rev-parse", "--git-path", "info/exclude").stdout.strip())
    exclude = exclude if exclude.is_absolute() else repo / exclude
    listed = exclude.read_text(encoding="utf-8").splitlines() if exclude.exists() else []
    missing = [p for p in LOCAL_ONLY_PATHS if p not in [line.strip() for line in listed]]
    tracked_local = sorted(p for p in index if p == "CLAUDE.local.md" or p.startswith(("logs/", "artifacts/")))
    if tracked_local:
        checks.append(Check("local_only_paths", FAIL, f"tracked but meant to stay local: {tracked_local[:10]}"))
    elif missing:
        checks.append(Check("local_only_paths", WARN, f"not in .git/info/exclude: {missing}"))
    else:
        checks.append(Check("local_only_paths", PASS, f"{', '.join(LOCAL_ONLY_PATHS)} excluded locally and untracked"))

    leaking = []
    for path, (_, blob) in sorted(ours.items()):
        if sizes.get(blob, 0) > 2_000_000:
            continue
        text = _git(repo, "cat-file", "blob", blob, check=False).stdout
        if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
            leaking.append(path)
    checks.append(
        Check("no_obvious_secrets", FAIL, f"credential-shaped strings in {leaking[:10]} (values not printed)")
        if leaking
        else Check(
            "no_obvious_secrets", PASS, f"{len(ours)} changed files scanned for token patterns; not a full scan"
        )
    )

    manifest = (repo / "competition" / "submission.yaml").read_text(encoding="utf-8")
    review = re.search(r"^final_review: (\S+)", manifest, flags=re.MULTILINE)
    if review and review.group(1) == "false":
        checks.append(Check("final_review_not_set", PASS, "final_review: false"))
    else:
        checks.append(
            Check("final_review_not_set", WARN, f"final_review is {review.group(1) if review else 'missing'}")
        )
    return checks


# ---------------------------------------------------------------------------
# check-env: environment
# ---------------------------------------------------------------------------


def _installed_version(distribution: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _whitehalo_cli_version() -> Optional[str]:
    executable = shutil.which("whitehalo")
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"\d+\.\d+\.\d+\S*", result.stdout + result.stderr)
    return match.group(0) if match else None


def check_whitehalo(
    module_version: Optional[str] = None,
    cli_version: Optional[str] = None,
    halo_version: Optional[str] = None,
    image_source_version: Optional[str] = None,
) -> Check:
    """``whitehalo==1.3.0`` on the host, or Halo 1.3.0 itself inside the image: installed as a distribution, or
    (``image_source_version``, read only under ``--container-runtime``) as the source tree the image runs."""
    found = {
        "whitehalo (python)": module_version,
        "whitehalo (cli)": cli_version,
        "halo (installed)": halo_version,
        "halo (image source)": image_source_version,
    }
    present = {name: version for name, version in found.items() if version is not None}
    wrong = {name: version for name, version in present.items() if version != EXPECTED_HALO_VERSION}
    if wrong:
        return Check("whitehalo_1_3_0", FAIL, f"expected {EXPECTED_HALO_VERSION}, found {wrong}")
    if not present:
        return Check(
            "whitehalo_1_3_0",
            FAIL,
            "neither whitehalo nor halo is installed here; on the host: "
            f"pip install whitehalo=={EXPECTED_HALO_VERSION}",
        )
    return Check("whitehalo_1_3_0", PASS, ", ".join(f"{name} {version}" for name, version in present.items()))


def _driver_version() -> Optional[str]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def check_gpu(
    cuda_available: Optional[bool],
    *,
    system: str = "",
    machine: str = "",
    capability: Optional[tuple[int, int]] = None,
    device_name: str = "",
    driver: Optional[str] = None,
) -> list[Check]:
    """OS, GPU generation and driver, checked only when a CUDA device is present."""
    if cuda_available is None:
        return [Check("gpu", SKIP, "torch is not installed; GPU, driver and OS checks not run")]
    if not cuda_available:
        return [Check("gpu", SKIP, "no CUDA device; GPU, driver and OS checks not run (GPU jobs need the Halo image)")]
    checks = []
    linux = system == "Linux" and machine in ("x86_64", "AMD64")
    checks.append(Check("os_linux_x86_64", PASS if linux else FAIL, f"{system} {machine}"))
    modern = capability is not None and capability[0] >= MIN_CUDA_CAPABILITY_MAJOR
    family = "Blackwell" if capability and capability[0] >= 10 else "Hopper" if modern else "older than Hopper"
    checks.append(
        Check("gpu_hopper_or_blackwell", PASS if modern else FAIL, f"{device_name}, sm_{capability}: {family}")
    )
    major = re.match(r"(\d+)", driver or "")
    if major is None:
        checks.append(Check("driver_r580_or_newer", FAIL, "driver version could not be read from nvidia-smi"))
    else:
        ok = int(major.group(1)) >= MIN_DRIVER_MAJOR
        checks.append(Check("driver_r580_or_newer", PASS if ok else FAIL, f"driver {driver}"))
    return checks


def _declared_version(pyproject: Path) -> Optional[str]:
    if not pyproject.exists():
        return None
    match = re.search(r'^version = "([^"]+)"', pyproject.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return match.group(1) if match else None


def _python_tree_digests(root: Path) -> dict[str, str]:
    """SHA-256 of every Python source under ``root``, with CRLF read as LF: a Windows checkout under
    ``core.autocrlf`` holds the image's sources with other line endings, and that is not a difference in Halo."""
    digests = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            content = path.read_bytes().replace(b"\r\n", b"\n")
            digests[path.relative_to(root).as_posix()] = hashlib.sha256(content).hexdigest()
    return digests


def check_container_runtime(repo: Path, image_root: Path, expected_base: str) -> list[Check]:
    """What can be checked from a copy of the checkout mounted into the Halo image without its ``.git``.

    The base commit is read from the manifest, since there is no history to test ancestry against. The git-history
    limits (symlinks, submodules, sizes, protected files) are reported as skipped: they are the local checkout's to
    pass. ``import halo`` resolves to the checkout's ``halo/`` when the checkout comes first on ``PYTHONPATH``, so
    its Python sources are compared with the image's own.
    """
    checks = []
    recorded = read_base_commit(repo)
    checks.append(
        Check(
            "base_commit",
            PASS if recorded == expected_base else FAIL,
            f"submission.yaml records {recorded or '(none)'}; ancestry not checked without .git",
        )
    )
    checks.append(
        Check(
            "repository_compliance",
            SKIP,
            "git-history checks skipped under --container-runtime; they run in full on the local checkout",
        )
    )
    ours, image = repo / "halo", image_root / "halo"
    if repo == image_root or not ours.is_dir() or not image.is_dir():
        checks.append(Check("halo_tree_matches_image", SKIP, f"needs both {ours} and {image}"))
        return checks
    mine, theirs = _python_tree_digests(ours), _python_tree_digests(image)
    differing = sorted(path for path in mine.keys() & theirs.keys() if mine[path] != theirs[path])
    only_ours, only_image = sorted(mine.keys() - theirs.keys()), sorted(theirs.keys() - mine.keys())
    same = not differing and not only_ours and not only_image
    checks.append(
        Check(
            "halo_tree_matches_image",
            PASS if same else FAIL,
            f"{len(mine)} Python files in the checkout's halo/, {len(theirs)} in the image's, CRLF read as LF; "
            f"{len(differing)} differ {differing[:3]}, {len(only_ours)} only in the checkout {only_ours[:3]}, "
            f"{len(only_image)} only in the image {only_image[:3]}",
        )
    )
    return checks


def cmd_check_env(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    image_root = Path(args.image_root)
    checks = [Check("platform", PASS, f"{platform.system()} {platform.machine()}, Python {platform.python_version()}")]
    source = _declared_version(repo / "pyproject.toml")
    checks.append(
        Check(
            "halo_source_version",
            PASS if source == EXPECTED_HALO_VERSION else FAIL,
            f"pyproject.toml declares {source or 'no version'}",
        )
    )
    image_source = _declared_version(image_root / "pyproject.toml") if args.container_runtime else None
    checks.append(
        check_whitehalo(
            _installed_version("whitehalo"), _whitehalo_cli_version(), _installed_version("halo"), image_source
        )
    )
    cuda = None if torch is None else bool(torch.cuda.is_available())
    if cuda:
        checks += check_gpu(
            True,
            system=platform.system(),
            machine=platform.machine(),
            capability=tuple(torch.cuda.get_device_capability(0)),
            device_name=torch.cuda.get_device_name(0),
            driver=_driver_version(),
        )
    else:
        checks += check_gpu(cuda)
    has_git = (repo / ".git").exists()
    if args.container_runtime:
        if has_git:
            checks.append(Check("container_runtime", WARN, f"{repo} has a .git; the full checks run instead"))
        else:
            checks += check_container_runtime(repo, image_root, args.base_commit)
    if has_git or not args.container_runtime:
        if not has_git:
            checks.append(
                Check(
                    "base_commit",
                    FAIL,
                    f"{repo} is not a git checkout; inside the Halo container pass --container-runtime",
                )
            )
        else:
            checks += check_base_commit(repo, args.base_commit)
        if checks[-1].status == PASS:
            checks += check_repository_compliance(repo, args.base_commit)
        else:
            checks.append(Check("repository_compliance", FAIL, "not measured: the base commit check failed"))
    report = {
        "repo": str(repo),
        "torch": None if torch is None else torch.__version__,
        "container_runtime": bool(args.container_runtime),
        "optional_packages": {name: _installed_version(name) for name in OPTIONAL_GRADER_PACKAGES},
    }
    return _finish("check-env", report, checks, args.out)


# ---------------------------------------------------------------------------
# Models: a Gemma-shaped toy and the real checkpoint behind one interface
# ---------------------------------------------------------------------------


@dataclass
class ProbeModel:
    """What the probes need from a model: post-norm hidden states and the LM head."""

    model: Any
    hidden_fn: Callable[[Any, Any], Any]  # (input_ids, attention_mask) -> [batch, seq, hidden], after the final norm
    lm_head: Any
    softcap: Optional[float]
    vocab_size: int
    expected_wrapped: int
    label: str
    stop_ids: tuple[int, ...] = STOP_TOKEN_IDS
    pad_id: int = PAD_TOKEN_ID
    target_prefixes: tuple[str, ...] = TARGET_PREFIXES
    config: Any = None
    tokenizer: Any = None
    load_notes: Optional[dict[str, Any]] = None

    @property
    def device(self):
        return next(self.model.parameters()).device


if nn is not None:

    class _ToyNorm(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width))

        def forward(self, x):
            scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
            return (x.float() * scale).to(x.dtype) * self.weight

    class _ToyAttention(nn.Module):
        """Single-head causal attention. A KV-sharing layer has no ``k_proj`` / ``v_proj`` and reuses another's."""

        def __init__(self, width: int, shares_kv: bool) -> None:
            super().__init__()
            self.q_proj = nn.Linear(width, width, bias=False)
            self.o_proj = nn.Linear(width, width, bias=False)
            if not shares_kv:
                self.k_proj = nn.Linear(width, width, bias=False)
                self.v_proj = nn.Linear(width, width, bias=False)

        def forward(self, x, shared_kv=None):
            key, value = (self.k_proj(x), self.v_proj(x)) if shared_kv is None else shared_kv
            scores = torch.matmul(self.q_proj(x).float(), key.float().transpose(-1, -2)) / math.sqrt(x.shape[-1])
            causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).tril()
            weights = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1).to(x.dtype)
            return self.o_proj(torch.matmul(weights, value)), (key, value)

    class _ToyMLP(nn.Module):
        def __init__(self, width: int, inner: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(width, inner, bias=False)
            self.up_proj = nn.Linear(width, inner, bias=False)
            self.down_proj = nn.Linear(inner, width, bias=False)

        def forward(self, x):
            return self.down_proj(nn.functional.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))

    class _ToyLayer(nn.Module):
        def __init__(self, width: int, inner: int, shares_kv: bool) -> None:
            super().__init__()
            self.input_layernorm = _ToyNorm(width)
            self.self_attn = _ToyAttention(width, shares_kv)
            self.post_attention_layernorm = _ToyNorm(width)
            self.mlp = _ToyMLP(width, inner)

        def forward(self, x, shared_kv=None):
            attended, kv = self.self_attn(self.input_layernorm(x), shared_kv)
            x = x + attended
            return x + self.mlp(self.post_attention_layernorm(x)), kv

    class _ToyLanguageModel(nn.Module):
        def __init__(self, vocab: int, width: int, inner: int, layers: int, kv_shared: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, width)
            self.layers = nn.ModuleList(
                _ToyLayer(width, inner, index >= layers - kv_shared) for index in range(layers)
            )
            self.norm = _ToyNorm(width)
            self.num_kv_shared_layers = kv_shared

        def forward(self, input_ids, attention_mask=None):
            x = self.embed_tokens(input_ids)
            last_kv = None
            for layer in self.layers:
                shares = not hasattr(layer.self_attn, "k_proj")
                x, kv = layer(x, last_kv if shares else None)
                if not shares:
                    last_kv = kv
            return self.norm(x)

    class _ToyInner(nn.Module):
        def __init__(self, *sizes: int) -> None:
            super().__init__()
            self.language_model = _ToyLanguageModel(*sizes)

    class ToyGemma4(nn.Module):
        """Gemma 4's module layout in miniature: ``model.language_model.layers.N.{self_attn,mlp}.*_proj``, the
        trailing KV-sharing layers without ``k_proj`` / ``v_proj``, a tied LM head and a final logit soft cap."""

        def __init__(
            self,
            vocab: int = 160,
            width: int = 128,
            inner: int = 256,
            layers: int = 4,
            kv_shared: int = 2,
            embed_std: float = TOY_EMBED_STD,
            stop_bias: float = TOY_STOP_BIAS,
        ):
            super().__init__()
            self.model = _ToyInner(vocab, width, inner, layers, kv_shared)
            embedding = self.model.language_model.embed_tokens
            nn.init.normal_(embedding.weight, std=embed_std)
            # Unlike Gemma, the toy head has a bias. It lifts the end-of-turn token so that sampling ends within a
            # few tokens; the bias is not a quantization target and stays frozen.
            self.lm_head = nn.Linear(width, vocab, bias=True)
            self.lm_head.weight = embedding.weight
            with torch.no_grad():
                self.lm_head.bias.zero_()
                self.lm_head.bias[TOY_CONFIDENT_TOKEN] = stop_bias
            self.final_logit_softcapping = FINAL_LOGIT_SOFTCAP
            self.expected_wrapped = 5 * layers + 2 * (layers - kv_shared)


def build_toy_probe_model(seed: int = 0) -> ProbeModel:
    """A fresh toy model from ``seed``, BF16, on the CPU."""
    torch.manual_seed(seed)
    model = ToyGemma4().to(torch.bfloat16)
    inner = model.model.language_model
    return ProbeModel(
        model=model,
        hidden_fn=lambda input_ids, attention_mask=None: inner(input_ids, attention_mask),
        lm_head=model.lm_head,
        softcap=model.final_logit_softcapping,
        vocab_size=inner.embed_tokens.num_embeddings,
        expected_wrapped=model.expected_wrapped,
        label="cpu-toy",
    )


def _halo_attr(module: str, name: str) -> Any:
    """``getattr(import_module(module), name)``, or ``None`` where Halo does not import (outside its image)."""
    try:
        return getattr(importlib.import_module(module), name)
    except Exception:  # an import of Halo fails in many ways off its image; all of them mean "not here"
        return None


def _transformers() -> Any:
    import transformers  # noqa: PLC0415

    return transformers


def dtype_keyword(transformers_version: str) -> str:
    """``dtype`` from transformers 4.56 on, ``torch_dtype`` before it."""
    parts = re.findall(r"\d+", transformers_version)[:2]
    return "dtype" if tuple(int(part) for part in parts) >= (4, 56) else "torch_dtype"


def resolve_attn_implementation(config: Any, requested: str = "sdpa") -> tuple[str, str]:
    """The attention implementation to build with, and where the answer came from.

    Halo's ``apply_family_patches`` installs what Gemma 4 needs before a load (the wide-head SDPA pin for its
    512-wide global heads) and returns the implementation to build with, ``sdpa_flex_sliding`` on CUDA. Without
    Halo the requested implementation is used as it is.
    """
    apply_family_patches = _halo_attr("halo.model_loading.model_preparation", "apply_family_patches")
    if apply_family_patches is None:
        return requested, "requested (Halo not importable)"
    return apply_family_patches(config, requested) or requested, "halo.apply_family_patches"


def resolve_hidden_backbone(model: Any) -> tuple[Any, str]:
    """The module whose ``last_hidden_state`` the LM head projects, and where the answer came from."""
    hidden_state_backbone = _halo_attr("halo.models.introspection.module_tree", "hidden_state_backbone")
    if hidden_state_backbone is None:
        return model.model, "model.model (Halo not importable)"
    backbone = hidden_state_backbone(model)
    if backbone is None:
        raise RuntimeError(f"Halo finds no hidden-state backbone under {type(model).__name__}")
    return backbone, "halo.hidden_state_backbone"


_MODEL_PREPARATION = "halo.model_loading.model_preparation"


def text_tower_attention(config: Any) -> Optional[str]:
    """The text tower's attention implementation, read as Halo reads it (``effective_attn_implementation``)."""
    effective = _halo_attr("halo.models.attention.selection", "effective_attn_implementation")
    if effective is not None:
        return effective(config)
    text = getattr(config, "text_config", None)
    return getattr(text, "_attn_implementation", None) or getattr(config, "_attn_implementation", None)


def load_real_model(model_id: str, revision: str) -> tuple[Any, dict[str, Any]]:
    """The checkpoint in BF16 on the CPU, and how it was loaded.

    Inside the Halo image it goes through Halo's own ``auto_load_model``, with the config and the resolved
    attention label the trainers pass (``halo/model_loading/parallel/whole_model.py``, ``resolve_trainer_model``),
    after :func:`enable_gemma4_audio_eager_attn`: E4B's audio tower refuses the single label. If Halo's loader
    raises, the error is kept in the notes and the checkpoint is loaded through transformers with the same
    per-tower dictionary, so the measurements are not lost with it. Outside the image only the second path exists.
    Loaded without ``device_map``: accelerate's dispatch hooks install an instance-level ``forward`` on every module,
    which the wrapper refuses.
    """
    transformers = _transformers()
    resolve_build_config = _halo_attr(_MODEL_PREPARATION, "resolve_build_config")

    def fresh_config() -> Any:
        if resolve_build_config is not None:
            return resolve_build_config(model_id, revision=revision, trust_remote_code=False)
        return transformers.AutoConfig.from_pretrained(model_id, revision=revision)

    config = fresh_config()
    attn_implementation, attn_source = resolve_attn_implementation(config, "sdpa")
    per_tower = gemma4_attn_implementation(config, attn_implementation)
    dtype = {dtype_keyword(transformers.__version__): torch.bfloat16}
    notes: dict[str, Any] = {
        "attn_implementation": attn_implementation,
        "attn_implementation_source": attn_source,
        "attn_implementation_loaded_with": per_tower,
        "transformers": transformers.__version__,
    }
    model = None
    if _halo_attr(_MODEL_PREPARATION, "auto_load_model") is not None:
        notes["per_tower_attention_patch"] = enable_gemma4_audio_eager_attn()
        try:
            # Read again: the patch replaced the function. The label goes in as the string Halo's callers pass.
            model = _halo_attr(_MODEL_PREPARATION, "auto_load_model")(
                model_id, config=config, revision=revision, attn_implementation=attn_implementation, **dtype
            )
            notes["loader"] = "halo.auto_load_model"
        except Exception as error:  # kept and reported as a failed check; the fallback below still measures
            notes["halo_loader_error"] = f"{type(error).__name__}: {error}"[:3000]
            notes["halo_loader_traceback"] = traceback.format_exc().splitlines()[-40:]
            config = fresh_config()
    if model is None:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, attn_implementation=per_tower, **dtype
        )
        notes["loader"] = "transformers.AutoModelForCausalLM"
    notes["model_class"] = type(model).__name__
    notes["tower_attention"] = tower_attn_implementations(model.config)
    notes["text_attention_effective"] = text_tower_attention(model.config)
    return model, notes


def model_load_checks(notes: Optional[dict[str, Any]]) -> list[Check]:
    """What the load notes of a real model prove: the text tower runs Halo's label, the audio tower runs eager, and
    Halo's own loader took the checkpoint."""
    if not notes or "tower_attention" not in notes:
        return []
    towers, resolved = notes["tower_attention"], notes["attn_implementation"]
    checks = [
        Check(
            "text_tower_attention",
            PASS if notes["text_attention_effective"] == resolved else FAIL,
            f"text tower runs {notes['text_attention_effective']!r}, Halo resolved {resolved!r}; towers {towers}",
        )
    ]
    if "audio_config" in towers:
        audio, eager = towers["audio_config"], towers["audio_config"] == GEMMA4_AUDIO_ATTN
        checks.append(Check("audio_tower_attention_eager", PASS if eager else FAIL, f"audio tower {audio!r}"))
    if "halo_loader_error" in notes:
        checks.append(Check("halo_loader", FAIL, f"fell back to {notes['loader']}: {notes['halo_loader_error']}"))
    elif notes["loader"].startswith("halo."):
        checks.append(Check("halo_loader", PASS, f"{notes['loader']} built {notes.get('model_class')}"))
    else:
        checks.append(Check("halo_loader", SKIP, f"Halo is not importable here; loaded by {notes['loader']}"))
    return checks


def load_real_probe_model(model_id: str, revision: str, device: str) -> ProbeModel:
    """``google/gemma-4-E4B-it`` in BF16, built the way Halo builds it (:func:`load_real_model`), with the hidden
    states read from the backbone Halo names."""
    transformers = _transformers()
    model, notes = load_real_model(model_id, revision)
    attn_implementation, attn_source = notes["attn_implementation"], notes["attn_implementation_source"]
    model.to(device).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    backbone, backbone_source = resolve_hidden_backbone(model)
    config = model.config
    text_config = getattr(config, "text_config", config)

    def hidden_fn(input_ids, attention_mask=None):
        return backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    return ProbeModel(
        model=model,
        hidden_fn=hidden_fn,
        lm_head=model.get_output_embeddings(),
        softcap=getattr(text_config, "final_logit_softcapping", None),
        vocab_size=int(text_config.vocab_size),
        expected_wrapped=EXPECTED_WRAPPED_LINEARS,
        label=f"{model_id}@{revision[:8]}",
        config=config,
        tokenizer=tokenizer,
        load_notes={
            **notes,
            "attn_implementation": attn_implementation,
            "attn_implementation_source": attn_source,
            "hidden_backbone": type(backbone).__name__,
            "hidden_backbone_source": backbone_source,
            "transformers": transformers.__version__,
            "use_cache": False,
        },
    )


def _model_factory(args: argparse.Namespace) -> Callable[[], ProbeModel]:
    if args.cpu_toy:
        return lambda: build_toy_probe_model(args.seed)
    if torch is None or not torch.cuda.is_available():
        raise SystemExit("this command needs a CUDA device and the Halo image; pass --cpu-toy for the CPU check")
    return lambda: load_real_probe_model(args.model, args.revision, args.device)


def _release(*objects: Any) -> None:
    del objects
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Shared pieces: sampling, batches, scoring, the QAD loss
# ---------------------------------------------------------------------------


def _next_token_probs(pm: ProbeModel, input_ids):
    with torch.no_grad():
        hidden = pm.hidden_fn(input_ids, torch.ones_like(input_ids))
        logits = apply_logit_softcapping(pm.lm_head(hidden[:, -1]).float(), pm.softcap)
    return torch.softmax(logits, dim=-1)


def sample_row(pm: ProbeModel, prompt: Sequence[int], max_new_tokens: int, generator) -> dict[str, Any]:
    """Sample one completion from the model's own next-token distribution (temperature 1, no truncation)."""
    ids = list(prompt)
    ended = False
    for _ in range(max_new_tokens):
        probs = _next_token_probs(pm, torch.tensor([ids], device=pm.device))
        token = int(torch.multinomial(probs[0].cpu(), 1, generator=generator))
        ids.append(token)
        if token in pm.stop_ids:
            ended = True
            break
    return {"ids": ids, "prompt_length": len(prompt), "ended_on_stop": ended}


def sample_rows_with_stop(
    pm: ProbeModel, prompts: Sequence[Sequence[int]], max_new_tokens: int, attempts: int, seed: int
) -> list[dict[str, Any]]:
    """One completion per prompt, resampled until it ends on a stop token the model sampled itself."""
    rows = []
    for index, prompt in enumerate(prompts):
        row: dict[str, Any] = {}
        for attempt in range(attempts):
            generator = torch.Generator().manual_seed(seed * 100_003 + index * 1_009 + attempt)
            row = sample_row(pm, prompt, max_new_tokens, generator)
            row["attempts"] = attempt + 1
            if row["ended_on_stop"]:
                break
        rows.append(row)
    return rows


def assemble_batch(rows: Sequence[dict[str, Any]], pad_id: int, device, min_trailing_pad: int = 2) -> dict[str, Any]:
    """Right-pad rows to one length, keeping at least ``min_trailing_pad`` pad columns after the longest row."""
    length = max(len(row["ids"]) for row in rows) + min_trailing_pad
    input_ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), length), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row["ids"])] = torch.tensor(row["ids"])
        attention[index, : len(row["ids"])] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention.to(device),
        "prompt_lengths": torch.tensor([row["prompt_length"] for row in rows], device=device),
        "lengths": [len(row["ids"]) for row in rows],
    }


def teacher_topk(pm: ProbeModel, batch: dict[str, Any], top_k: int, chunk_size: int) -> dict[str, Any]:
    with torch.no_grad():
        hidden = pm.hidden_fn(batch["input_ids"], batch["attention_mask"])
        scores = score_teacher_chunked(
            hidden, batch["input_ids"][:, 1:], pm.lm_head, final_norm=None, softcap=pm.softcap, top_k=top_k,
            chunk_size=chunk_size,
        )
    return {"logprobs": scores.topk_logprobs, "indices": scores.topk_indices}


def qad_loss(pm: ProbeModel, batch: dict[str, Any], teacher: dict[str, Any], chunk_size: int):
    """Chunked top-k forward KL to the BF16 teacher. Returns ``(loss, hidden, mask)``; ``hidden`` keeps its grad."""
    hidden = pm.hidden_fn(batch["input_ids"], batch["attention_mask"])
    if hidden.requires_grad:
        hidden.retain_grad()
    mask = build_completion_mask(batch["input_ids"], batch["prompt_lengths"], list(pm.stop_ids), pm.pad_id)
    loss = chunked_qad_loss(
        hidden,
        batch["input_ids"][:, 1:],
        mask,
        pm.lm_head,
        teacher_topk_logprobs=teacher["logprobs"],
        teacher_topk_indices=teacher["indices"],
        final_norm=None,
        softcap=pm.softcap,
        chunk_size=chunk_size,
    )
    return loss, hidden, mask


def trainer_logprobs(pm: ProbeModel, token_ids: Sequence[int], chunk_size: int = 256) -> list[float]:
    """Log-probs of ``token_ids[1:]`` under the trainer's forward (fake-quantized once the model is wrapped)."""
    ids = torch.tensor([list(token_ids)], device=pm.device)
    with torch.no_grad():
        hidden = pm.hidden_fn(ids, torch.ones_like(ids))
        scores = score_teacher_chunked(
            hidden, ids[:, 1:], pm.lm_head, final_norm=None, softcap=pm.softcap, top_k=1, chunk_size=chunk_size
        )
    return scores.target_logprobs[0].float().cpu().tolist()


def wrap_to_w3(pm: ProbeModel) -> dict[str, Any]:
    return wrap_decoder_linears(
        pm.model, bits=W3_BITS, group_size=W3_GROUP_SIZE, allowed_target_prefixes=pm.target_prefixes
    )


def wrapped_layers(model) -> dict[str, Any]:
    return {name: module for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)}


def _toy_prompts(pm: ProbeModel, count: int, seed: int) -> list[list[int]]:
    """Random prompts of different lengths that hold no stop or pad token."""
    generator = torch.Generator().manual_seed(seed)
    allowed = [t for t in range(pm.vocab_size) if t not in pm.stop_ids and t != pm.pad_id]
    return [
        [allowed[int(i)] for i in torch.randint(len(allowed), (4 + 3 * index,), generator=generator)]
        for index in range(count)
    ]


def toy_sync_row(pm: ProbeModel, seed: int) -> list[int]:
    """A scoring row for the toy: a random prefix, then alternating random and end-of-turn tokens, so that half of
    the later targets are scored confidently and the other half are not."""
    prefix = _toy_prompts(pm, 3, seed + 17)
    row = list(prefix[2])
    for token in prefix[0] + prefix[1] + prefix[2]:
        row += [token, TOY_CONFIDENT_TOKEN]
    return row


def _real_prompts(pm: ProbeModel) -> list[list[int]]:
    """Two short chat prompts as token ids. The template is rendered to text and the text tokenized, as Halo does
    (``halo/data/chat_render.py``): what ``tokenize=True`` returns differs between transformers 4 and 5."""
    questions = ("Reply with exactly the word OK.", "Name one primary color in a single word, then stop.")
    prompts = []
    for question in questions:
        text = pm.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False
        )
        # The template writes the BOS token itself.
        prompts.append([int(token) for token in pm.tokenizer(text, add_special_tokens=False)["input_ids"]])
    return prompts


# ---------------------------------------------------------------------------
# probe-model
# ---------------------------------------------------------------------------


def _optimizer_state_bytes(optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        for value in state.values() if isinstance(state, dict) else ():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total


def _build_halo_adamw(named_params: list[tuple[str, Any]]):
    from halo.optimizers.adamw_bf16 import AdamWBF16 as HaloAdamWBF16  # noqa: PLC0415

    group = {"params": [param for _, param in named_params], "param_names": [name for name, _ in named_params]}
    return HaloAdamWBF16([group], lr=0.0, weight_decay=0.0)


def measure_optimizers(pm: ProbeModel, batch, teacher, chunk_size: int) -> dict[str, Any]:
    """Peak memory of one forward, backward and zero-learning-rate step under each optimizer.

    A zero learning rate allocates the optimizer's state and temporaries and leaves the weights where they are.
    """
    named = [(name, param) for name, param in pm.model.named_parameters() if param.requires_grad]
    builders = {
        "edgethink_adamw_bf16_fp32_moments": lambda: AdamWBF16([param for _, param in named], lr=0.0, seed=0),
        "halo_adamw_bf16_bf16_moments": lambda: _build_halo_adamw(named),
    }
    cuda = pm.device.type == "cuda"
    results: dict[str, Any] = {}
    for label, build in builders.items():
        entry: dict[str, Any] = {
            "allocated": None, "reserved": None, "state_bytes": None, "baseline_allocated": None, "status": "ok"
        }
        optimizer = loss = None
        try:
            optimizer = build()
            pm.model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                entry["baseline_allocated"] = int(torch.cuda.memory_allocated())
            loss, _, _ = qad_loss(pm, batch, teacher, chunk_size)
            loss.backward()
            optimizer.step()
            if cuda:
                torch.cuda.synchronize()
                entry["allocated"] = int(torch.cuda.max_memory_allocated())
                entry["reserved"] = int(torch.cuda.max_memory_reserved())
            entry["state_bytes"] = _optimizer_state_bytes(optimizer)
        except Exception as error:  # recorded: the probe reports what the optimizer does on this model
            entry["status"] = f"{type(error).__name__}: {error}"
        results[label] = entry
        pm.model.zero_grad(set_to_none=True)
        # Dropped before the cache is emptied: the next optimizer's reserved peak must not start from this one's
        # state and gradients.
        optimizer = loss = None
        _release()
    return results


def record_dense_tower_refusal(config: Any) -> dict[str, Any]:
    """What Halo's weight-sync gate says about this config, without changing Halo."""
    if config is None:
        return {"status": "skipped", "detail": "the toy model has no Halo config"}
    try:
        from halo.trainers.grpo.rollout.weight_push import (  # noqa: PLC0415
            dense_tower_refusal,
            reject_unsyncable_config,
        )
    except Exception as error:  # Halo imports only inside its image
        return {"status": "halo_not_importable", "detail": f"{type(error).__name__}: {error}"}
    record: dict[str, Any] = {"status": "recorded", "refusal_text": dense_tower_refusal(config)}
    try:
        reject_unsyncable_config(config, "vllm")
        record["reject_unsyncable_config"] = "accepted"
    except ValueError as error:
        record["reject_unsyncable_config"] = f"ValueError: {error}"
    record["refused"] = record["refusal_text"] is not None
    return record


def run_model_probe(pm: ProbeModel, *, seed: int, max_new_tokens: int, attempts: int, chunk_size: int, top_k: int):
    checks: list[Check] = model_load_checks(pm.load_notes)
    prompts = _toy_prompts(pm, 2, seed) if pm.tokenizer is None else _real_prompts(pm)
    rows = sample_rows_with_stop(pm, prompts, max_new_tokens, attempts, seed)
    batch = assemble_batch(rows, pm.pad_id, pm.device)
    teacher = teacher_topk(pm, batch, top_k, chunk_size)  # BF16 teacher, scored before the model is wrapped

    try:
        manifest = wrap_to_w3(pm)
        wrapped, violations = manifest["wrap"]["num_wrapped_modules"], manifest["summary"]["violations"]
        trainable = manifest["wrap"]["num_trainable_params"]
    except ValueError as error:
        return {"model": pm.label}, [Check("wrap_decoder_linears", FAIL, str(error))]
    checks.append(
        Check(
            "wrapped_linears",
            PASS if wrapped == pm.expected_wrapped else FAIL,
            f"{wrapped} wrapped, expected {pm.expected_wrapped}; {trainable:,} trainable parameters",
        )
    )
    checks.append(Check("manifest_violations", PASS if not violations else FAIL, f"{len(violations)} violations"))
    layers = wrapped_layers(pm.model)
    stray = [n for n, p in pm.model.named_parameters() if p.requires_grad and n.rsplit(".", 1)[0] not in layers]
    checks.append(Check("only_master_weights_train", PASS if not stray else FAIL, f"{len(stray)} other trainable"))

    loss, hidden, mask = qad_loss(pm, batch, teacher, chunk_size)
    loss.backward()
    loss_value = float(loss.detach())
    checks.append(Check("loss_finite", PASS if math.isfinite(loss_value) else FAIL, f"QAD loss {loss_value:.6g}"))

    grads = {name: layer.weight.grad for name, layer in layers.items()}
    missing = [name for name, grad in grads.items() if grad is None]
    nonfinite = [name for name, grad in grads.items() if grad is not None and not bool(torch.isfinite(grad).all())]
    zero = [name for name, grad in grads.items() if grad is not None and not bool(grad.ne(0).any())]
    checks.append(
        Check(
            "gradients_finite",
            PASS if not missing and not nonfinite else FAIL,
            f"{len(grads) - len(missing) - len(nonfinite)} of {len(grads)} master weights hold a finite gradient",
        )
    )
    checks.append(Check("gradients_reach_every_layer", PASS if not zero else FAIL, f"{len(zero)} layers all-zero"))
    frozen_with_grad = [n for n, p in pm.model.named_parameters() if not p.requires_grad and p.grad is not None]
    checks.append(
        Check("frozen_parameters_untouched", PASS if not frozen_with_grad else FAIL, f"{frozen_with_grad[:3]}")
    )

    # hidden[b, t] predicts token t + 1, so the sampled stop token at sequence index e is supervised at e - 1,
    # and every position from e on (the stop token itself and the padding after it) must receive exactly zero.
    position_grad = hidden.grad.float().abs().amax(dim=-1).cpu()
    eos_min, post_max, prompt_max, post_positions, sampled = math.inf, 0.0, 0.0, 0, 0
    for index, row in enumerate(rows):
        prompt_length, end = row["prompt_length"], len(row["ids"]) - 1
        if prompt_length > 1:
            prompt_max = max(prompt_max, float(position_grad[index, : prompt_length - 1].max()))
        if not row["ended_on_stop"]:
            continue
        sampled += 1
        eos_min = min(eos_min, float(position_grad[index, end - 1]))
        post_max = max(post_max, float(position_grad[index, end:].max()))
        post_positions += position_grad.shape[1] - end
    checks.append(
        Check(
            "stop_token_sampled",
            PASS if sampled == len(rows) else FAIL,
            f"{sampled} of {len(rows)} rows end on a stop token the model sampled "
            f"(attempts {[row['attempts'] for row in rows]}, lengths {batch['lengths']})",
        )
    )
    checks.append(
        Check("stop_token_gradient_nonzero", PASS if sampled and eos_min > 0 else FAIL, f"min |grad| {eos_min:.3e}")
    )
    checks.append(
        Check(
            "post_stop_padding_gradient_zero",
            PASS if sampled and post_positions > 0 and post_max == 0.0 else FAIL,
            f"max |grad| {post_max:.3e} over {post_positions} positions",
        )
    )
    checks.append(Check("prompt_gradient_zero", PASS if prompt_max == 0.0 else FAIL, f"max |grad| {prompt_max:.3e}"))

    pm.model.zero_grad(set_to_none=True)
    # Nothing of the first backward may outlive it: a gradient still held here would be counted in both peaks.
    del loss, hidden, position_grad, grads, mask
    _release()
    optimizers = measure_optimizers(pm, batch, teacher, chunk_size)
    ours = optimizers["edgethink_adamw_bf16_fp32_moments"]
    checks.append(Check("optimizer_edgethink", PASS if ours["status"] == "ok" else FAIL, json.dumps(ours)))
    halo = optimizers["halo_adamw_bf16_bf16_moments"]
    halo_expected = pm.tokenizer is not None  # the real run happens inside the Halo image
    checks.append(
        Check(
            "optimizer_halo",
            PASS if halo["status"] == "ok" else FAIL if halo_expected else SKIP,
            json.dumps(halo),
        )
    )
    refusal = record_dense_tower_refusal(pm.config)
    if refusal["status"] == "recorded":
        checks.append(
            Check("dense_tower_refusal_recorded", PASS, f"refused={refusal['refused']}: {refusal['refusal_text']}")
        )
    else:
        checks.append(
            Check(
                "dense_tower_refusal_recorded",
                FAIL if halo_expected else SKIP,
                f"{refusal['status']}: {refusal['detail']}",
            )
        )
    report = {
        "model": pm.label,
        "model_load": pm.load_notes,
        "wrapped_linears": wrapped,
        "trainable_params": trainable,
        "softcap": pm.softcap,
        "final_norm": None,
        "chunk_size": chunk_size,
        "loss": loss_value,
        "rows": [
            {
                "prompt_length": row["prompt_length"],
                "length": len(row["ids"]),
                "ended_on_stop": row["ended_on_stop"],
                "attempts": row["attempts"],
            }
            for row in rows
        ],
        "stop_token_grad_min": eos_min,
        "post_stop_grad_max": post_max,
        "optimizers": optimizers,
        "dense_tower_refusal": refusal,
    }
    return report, checks


def cmd_probe_model(args: argparse.Namespace) -> int:
    pm = _model_factory(args)()
    report, checks = run_model_probe(
        pm, seed=args.seed, max_new_tokens=args.max_new_tokens, attempts=args.eos_attempts, chunk_size=args.chunk_size,
        top_k=args.top_k,
    )
    if args.manifest and "optimizers" in report:
        refusal = report["dense_tower_refusal"]
        update_precision_manifest(
            args.manifest,
            {
                "optimizer": {
                    "peak_vram_bytes": {
                        name: {"allocated": entry["allocated"], "reserved": entry["reserved"]}
                        for name, entry in report["optimizers"].items()
                    }
                },
                "dense_gemma4_sync": {
                    "halo_refusal_observed": refusal.get("refused"),
                    "refusal_text": refusal.get("refusal_text"),
                },
                "hardware": hardware_facts(),
            },
            "probe-model",
        )
    return _finish("probe-model", report, checks, args.out)


# ---------------------------------------------------------------------------
# probe-sync
# ---------------------------------------------------------------------------


def push_named_parameters(model, sender) -> None:
    """What Halo's dense push does to a single-GPU model: every named parameter's storage, then the close."""
    sender.scope_co_load_groups(name for name, _ in model.named_modules())
    for name, param in model.named_parameters():
        sender.update_named_param(name, param.data)
    sender.finish_weight_update()


class ToyNamedTensorEngine:
    """In-process stand-in for a rollout engine that loads tensors by name.

    It starts from its own copy of the launch (unquantized) weights, ignores a name it does not know without an
    error, as the real engines do, and keeps a prefix cache of scored rows. ``drop_patterns`` makes it ignore
    matching names; ``stale_cache`` keeps the cache across an update until :meth:`reset_prefix_cache`. Both exist
    so the probe's failure paths can be tested.
    """

    def __init__(self, launch: ProbeModel, *, drop_patterns: Sequence[str] = (), stale_cache: bool = False) -> None:
        self._pm = launch
        self._params = dict(launch.model.named_parameters())
        self._pending: dict[str, Any] = {}
        self._cache: dict[tuple[int, ...], list[float]] = {}
        self.drop_patterns = tuple(drop_patterns)
        self.stale_cache = stale_cache
        self.ignored: list[str] = []
        self.version = 0

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None:
        list(module_names)

    def update_named_param(self, name: str, weights, *, owned: bool = False) -> None:
        self._pending[name] = weights.detach().clone()

    def finish_weight_update(self) -> None:
        with torch.no_grad():
            for name, tensor in self._pending.items():
                if name not in self._params or any(fnmatch.fnmatch(name, pattern) for pattern in self.drop_patterns):
                    self.ignored.append(name)
                    continue
                self._params[name].copy_(tensor.to(self._params[name].dtype))
        self._pending = {}
        self.version += 1
        if not self.stale_cache:
            self._cache.clear()

    def abort_weight_update(self) -> None:
        self._pending = {}

    def push(self, model):
        sender = SnappingSender(self, model)
        push_named_parameters(model, sender)
        sender.require_complete()
        return sender

    def score(self, token_ids: Sequence[int]) -> list[float]:
        key = tuple(token_ids)
        if key not in self._cache:
            self._cache[key] = trainer_logprobs(self._pm, token_ids)
        return list(self._cache[key])

    def reset_prefix_cache(self) -> str:
        self._cache.clear()
        return "reset"

    def close(self) -> None:
        pass


DNS_WAIT_SECONDS = 900.0
SERVER_WAIT_SECONDS = 900


def _wait_for_host_dns(
    base_url: str,
    timeout: float = DNS_WAIT_SECONDS,
    *,
    interval: float = 5.0,
    resolve: Optional[Callable[[str], str]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Block until the host of ``base_url`` resolves, and say how long it took.

    Halo's weight-sync client resolves the host in its constructor (``halo/weight_sync/clients/base.py``,
    ``socket.gethostbyname``) before it starts waiting for the server. In a Hugging Face Jobs network group the
    server's alias is not in DNS until the server job runs, so a trainer that starts first would fail on the
    lookup at once, however long it is willing to wait for the server itself.
    """
    host = urlparse(base_url).hostname
    if not host:
        raise ValueError(f"{base_url!r} has no host: it must include a scheme, as in http://localhost:8000")
    resolve = resolve or socket.gethostbyname
    started, attempts = clock(), 0
    while True:
        attempts += 1
        try:
            address = resolve(host)
        except socket.gaierror as error:
            waited = clock() - started
            if waited >= timeout:
                raise TimeoutError(
                    f"{host} did not resolve in {waited:.0f} s ({attempts} lookups): {error}. "
                    "Is the server job running in the same network group?"
                ) from error
            sleep(interval)
            continue
        return {"host": host, "address": address, "lookups": attempts, "seconds": round(clock() - started, 1)}


class LiveVLLMEngine:
    """A live vLLM server reached through Halo's weight-sync client. Needs the Halo image; not run on CPU.

    The push goes through Halo's own ``sync_weights_to_client`` with a :class:`SnappingSender` in front of the
    client. That function does not consult the dense-tower gate, so this probe can test whether vLLM loads the
    keys of dense Gemma 4 before any Halo file is changed.
    """

    def __init__(self, base_url: str, device: str, group_port: int = 0) -> None:
        from halo.weight_sync.registry import resolve_weight_sync_client  # noqa: PLC0415

        client_cls = resolve_weight_sync_client("vllm")
        self.dns = _wait_for_host_dns(base_url)
        print(f"server host {self.dns['host']} resolved after {self.dns['seconds']} s ({self.dns['lookups']} lookups)")
        self.client = client_cls(base_url=base_url, group_port=group_port, connection_timeout=SERVER_WAIT_SECONDS)
        self.client.init_communicator(device=device)

    def push(self, model):
        from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client  # noqa: PLC0415
        sender = SnappingSender(self.client, model)
        sync_weights_to_client(model, sender, True, True)
        sender.require_complete()
        return sender

    def score(self, token_ids: Sequence[int]) -> list[float]:
        return self.client.score_completion_logprobs(list(token_ids[:1]), list(token_ids[1:]))

    def reset_prefix_cache(self) -> str:
        """Halo's client has no such call: vLLM clears its cache in the ``/pause`` that opens each update. The
        server's own development route is tried so a server that exposes it is exercised; its absence is recorded."""
        try:
            reply = self.client.request("POST", "/reset_prefix_cache", retry=False, timeout=60, check=False)
        except Exception as error:
            return f"unavailable: {type(error).__name__}"
        return "reset" if reply.status_code == 200 else f"unavailable: HTTP {reply.status_code}"

    def close(self) -> None:
        self.client.close_communicator()


def perturb_master_weights(model, kinds: Sequence[str], scale: float, seed: int) -> int:
    """Add seeded noise of ``scale`` times the mean magnitude to the master weights of the given projections."""
    changed = 0
    with torch.no_grad():
        for index, (name, layer) in enumerate(sorted(wrapped_layers(model).items())):
            if name.rsplit(".", 1)[-1] not in kinds:
                continue
            weight = layer.weight
            generator = torch.Generator().manual_seed(seed * 7_919 + index)
            noise = torch.randn(weight.shape, generator=generator).to(weight.device)
            weight.copy_((weight.float() + noise * scale * weight.float().abs().mean()).to(weight.dtype))
            changed += 1
    return changed


def _gap(reference: Sequence[float], other: Sequence[float], confident: Sequence[bool]) -> dict[str, float]:
    gaps = [abs(a - b) for a, b, keep in zip(reference, other, confident) if keep]
    if not gaps or not all(math.isfinite(gap) for gap in gaps):
        return {"mean": math.inf, "max": math.inf, "positions": len(gaps)}
    return {"mean": sum(gaps) / len(gaps), "max": max(gaps), "positions": len(gaps)}


# The row every round is scored on: counting is predictable enough to leave many confident positions.
SYNC_ROW_TEXT = " ".join(str(n) for n in range(400))
# Gemma's tokenizer writes numbers digit by digit, so the counting row holds 11 distinct tokens, fewer than the
# rounds of a full probe. The first tokens of the never-seen control rows therefore also come from this text.
SYNC_FRESH_TOKEN_TEXT = (
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow."
)


def sync_rounds_planned(cycles: int, key_sweep: bool) -> int:
    """The initial push, the grouped rounds, one round per projection kind in a sweep, and the restore."""
    return 2 + cycles + (len(ATTENTION_KINDS + MLP_KINDS) if key_sweep else 0)


def fresh_first_tokens(row: Sequence[int], extra: Sequence[int] = ()) -> list[int]:
    """Distinct tokens other than the row's first, the row's own before ``extra``: one starts each control row."""
    return [int(token) for token in dict.fromkeys([*row, *extra]) if token != row[0]]


def build_sync_row(tokenizer: Any, row_tokens: int, rounds: int) -> tuple[list[int], list[int]]:
    """The scoring row and the first tokens of the control rows, from the tokenizer alone.

    Raises before any model is loaded or any server is waited for if the tokenizer leaves fewer distinct tokens
    than the probe has rounds.
    """
    row = [int(token) for token in tokenizer(SYNC_ROW_TEXT)["input_ids"]][:row_tokens]
    if len(row) < 2:
        raise ValueError(f"the probe row holds {len(row)} tokens; it needs a prompt token and something to score")
    fresh = fresh_first_tokens(row, [int(token) for token in tokenizer(SYNC_FRESH_TOKEN_TEXT)["input_ids"]])
    if len(fresh) < rounds:
        raise ValueError(
            f"the tokenizer yields {len(fresh)} distinct tokens for the control rows; {rounds} rounds each need one"
        )
    return row, fresh


def run_sync_probe(
    pm: ProbeModel,
    engine: Any,
    row: Sequence[int],
    *,
    fresh_tokens: Optional[Sequence[int]] = None,
    on_round: Optional[Callable[[dict[str, Any]], None]] = None,
    cycles: int = 3,
    key_sweep: bool = True,
    perturb_scale: float = 0.25,
    parity_tol_nats: float = 0.15,
    delta_rel_tol: float = 0.5,
    stale_tol_nats: float = 0.05,
    min_move_nats: float = 1e-4,
    seed: int = 0,
):
    """``pm`` is wrapped. One initial push, ``cycles`` grouped perturb-and-push rounds, then (``key_sweep``) one
    round per projection kind, then a restore. Every round is compared on the fixed ``row``. ``fresh_tokens`` are
    the first tokens of the control rows, one per round; by default they are the row's own distinct tokens.
    ``on_round`` is called with each round's record as soon as it exists, so a run that is cut short still leaves
    its finished rounds behind. Every push is timed (``push_seconds``).

    Three things are checked per round, each at positions the trainer scores above ``CONFIDENT_LOGPROB``:

    * parity: the engine's log-probs equal the trainer's;
    * the engine took the keys: the change in the engine's log-probs follows the change in the trainer's. A
      grouped round can hide one dropped projection kind behind the others, which is why the sweep perturbs
      one kind at a time: if the engine ignores that kind's tensors, its log-probs do not move at all
      (``engine_move`` of exactly zero names the kind; once one kind is wrong the other rounds drift too);
    * no stale prefix cache: ``row`` is scored before the push, so the engine holds it in its cache; after the
      push it must not be answered worse than a row the engine has never seen. If it is, an explicit reset has
      to repair it.
    """
    checks: list[Check] = []
    expected = len(wrapped_layers(pm.model))
    original = {name: layer.weight.detach().cpu().clone() for name, layer in wrapped_layers(pm.model).items()}
    all_kinds = ATTENTION_KINDS + MLP_KINDS
    records: list[dict[str, Any]] = []
    rounds_planned = sync_rounds_planned(cycles, key_sweep)
    first_tokens = fresh_first_tokens(row) if fresh_tokens is None else fresh_first_tokens(row[:1], fresh_tokens)
    if len(first_tokens) < rounds_planned:
        raise ValueError(
            f"the probe row holds {len(first_tokens)} distinct tokens besides its first; {rounds_planned} rounds "
            "each need one to build a row the engine has not seen"
        )

    def confident_under(*scores: Sequence[float]) -> list[bool]:
        return [all(value > CONFIDENT_LOGPROB for value in values) for values in zip(*scores)]

    def compare(label: str, kinds: Sequence[str], previous_trainer: Optional[list[float]]) -> list[float]:
        fresh_row = [first_tokens[len(records)]] + list(row[1:])  # a first token no earlier round used
        engine_before = engine.score(row)  # under the old weights: this puts the row into the engine's prefix cache
        push_started = time.monotonic()
        sender = engine.push(pm.model)
        push_seconds = round(time.monotonic() - push_started, 3)
        engine_unreset = engine.score(row)
        engine_fresh = engine.score(fresh_row)  # never scored before, so no cache entry can answer it
        reset = engine.reset_prefix_cache()
        engine_after = engine.score(row)
        trainer, trainer_fresh = trainer_logprobs(pm, row), trainer_logprobs(pm, fresh_row)

        confident = confident_under(trainer)
        parity = _gap(trainer, engine_after, confident)
        # Recorded for every position as well, so a round that leaves no confident position still says something.
        parity_all = _gap(trainer, engine_after, [True] * len(trainer))
        parity_unreset = _gap(trainer, engine_unreset, confident)
        parity_fresh = _gap(trainer_fresh, engine_fresh, confident_under(trainer_fresh))
        reset_changed = _gap(engine_after, engine_unreset, confident)
        stale = parity_unreset["mean"] - parity_fresh["mean"] > stale_tol_nats or reset_changed["max"] > stale_tol_nats
        repaired = reset == "reset" and parity["mean"] - parity_fresh["mean"] <= stale_tol_nats
        record: dict[str, Any] = {
            "cycle": label,
            "kinds": list(kinds),
            "push_seconds": push_seconds,
            "snapped": len(sender.snapped),
            "forwarded": len(sender.forwarded),
            "confident_positions": parity["positions"],
            "parity": parity,
            "parity_all_positions": parity_all,
            "parity_before_reset": parity_unreset,
            "parity_on_unseen_row": parity_fresh,
            "reset_prefix_cache": reset,
            "stale_prefix_cache": stale,
        }
        checks.append(
            Check(
                f"{label}/all_wrapped_weights_snapped",
                PASS if len(sender.snapped) == expected else FAIL,
                f"{len(sender.snapped)} of {expected} snapped, {len(sender.forwarded)} tensors forwarded",
            )
        )
        checks.append(
            Check(
                f"{label}/confident_logprob_parity",
                PASS if parity["positions"] > 0 and parity["mean"] <= parity_tol_nats else FAIL,
                f"mean {parity['mean']:.4g}, max {parity['max']:.4g} nats over {parity['positions']} positions "
                f"above {CONFIDENT_LOGPROB} (tolerance {parity_tol_nats}, uncalibrated)",
            )
        )
        measurable = parity_fresh["positions"] > 0  # without a confident unseen position there is no control
        checks.append(
            Check(
                f"{label}/no_stale_prefix_cache",
                PASS if measurable and (not stale or repaired) else FAIL,
                f"cached row {parity_unreset['mean']:.4g} nats from the trainer before a reset, unseen row "
                f"{parity_fresh['mean']:.4g} over {parity_fresh['positions']} positions; "
                f"reset_prefix_cache: {reset}; explicit reset required: {stale}",
            )
        )
        if previous_trainer is not None:
            both = confident_under(trainer, previous_trainer)
            trainer_delta = [new - old for new, old in zip(trainer, previous_trainer)]
            engine_delta = [new - old for new, old in zip(engine_after, engine_before)]
            trainer_move = _gap(trainer_delta, [0.0] * len(trainer_delta), both)
            engine_move = _gap(engine_delta, [0.0] * len(engine_delta), both)
            mismatch = _gap(trainer_delta, engine_delta, both)
            record |= {"trainer_move": trainer_move, "engine_move": engine_move, "delta_mismatch": mismatch}
            # The same three over every position, for a round whose confident positions have thinned out.
            everywhere, still = [True] * len(trainer_delta), [0.0] * len(trainer_delta)
            record |= {
                "trainer_move_all": _gap(trainer_delta, still, everywhere),
                "engine_move_all": _gap(engine_delta, still, everywhere),
                "delta_mismatch_all": _gap(trainer_delta, engine_delta, everywhere),
            }
            followed = (
                trainer_move["positions"] > 0
                and trainer_move["mean"] > min_move_nats
                and mismatch["mean"] <= delta_rel_tol * trainer_move["mean"]
            )
            checks.append(
                Check(
                    f"{label}/engine_took_the_keys",
                    PASS if followed else FAIL,
                    f"{', '.join(kinds)}: trainer moved {trainer_move['mean']:.4g} nats, engine "
                    f"{engine_move['mean']:.4g}; the two changes differ by {mismatch['mean']:.4g} nats "
                    f"(allowed {delta_rel_tol} of the trainer's move)",
                )
            )
        records.append(record)
        if on_round is not None:
            on_round(record)
        return trainer

    trainer = compare("initial", all_kinds, None)
    rounds = [("attention", ATTENTION_KINDS), ("mlp", MLP_KINDS), ("all", all_kinds)]
    plan = [(f"cycle{i + 1}_{rounds[min(i, 2)][0]}", rounds[min(i, 2)][1]) for i in range(cycles)]
    if key_sweep:
        plan += [(f"keys_{kind}", (kind,)) for kind in all_kinds]
    for step, (label, kinds) in enumerate(plan):
        perturb_master_weights(pm.model, kinds, perturb_scale, seed + step + 1)
        trainer = compare(label, kinds, trainer)

    with torch.no_grad():
        for name, layer in wrapped_layers(pm.model).items():
            layer.weight.copy_(original[name].to(layer.weight.device))
    compare("restore", all_kinds, trainer)
    ignored = getattr(engine, "ignored", None)
    pushes = [record["push_seconds"] for record in records]
    report = {
        "model": pm.label,
        "row_length": len(row),
        "perturb_scale": perturb_scale,
        "mean_push_seconds": round(sum(pushes) / len(pushes), 3),
        "total_push_seconds": round(sum(pushes), 3),
        "cycles": records,
        "engine_ignored_names": ignored,
    }
    return report, checks


def _print_round(record: dict[str, Any]) -> None:
    """One line per finished round on stdout, flushed: the job log keeps what a cut-short run measured."""
    print("probe-sync round " + json.dumps(_jsonable(record), sort_keys=True), flush=True)


def cmd_probe_sync(args: argparse.Namespace) -> int:
    if not args.cpu_toy and not args.vllm_url:
        raise SystemExit("probe-sync needs --vllm-url for the live engine, or --cpu-toy")
    fresh_tokens = None
    if not args.cpu_toy:
        # The row is built from the tokenizer alone, first: a row that cannot serve the probe must fail in
        # seconds, not after the model is loaded and the server has been waited for.
        tokenizer = _transformers().AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        rounds = sync_rounds_planned(args.cycles, not args.skip_key_sweep)
        row, fresh_tokens = build_sync_row(tokenizer, args.row_tokens, rounds)
        print(f"probe row: {len(row)} tokens, {len(set(row))} distinct; {len(fresh_tokens)} control-row tokens")
    pm = _model_factory(args)()
    if args.cpu_toy:
        engine = ToyNamedTensorEngine(build_toy_probe_model(args.seed))
        row = toy_sync_row(pm, args.seed)
    else:
        engine = LiveVLLMEngine(args.vllm_url, args.device, args.group_port)
    wrap_to_w3(pm)
    try:
        report, checks = run_sync_probe(
            pm,
            engine,
            row,
            fresh_tokens=fresh_tokens,
            on_round=_print_round,
            cycles=args.cycles,
            key_sweep=not args.skip_key_sweep,
            perturb_scale=args.perturb_scale,
            parity_tol_nats=args.parity_tol_nats,
            delta_rel_tol=args.delta_rel_tol,
            stale_tol_nats=args.stale_tol_nats,
            seed=args.seed,
        )
    finally:
        engine.close()
    report["server_dns"] = getattr(engine, "dns", None)
    return _finish("probe-sync", report, checks, args.out)


# ---------------------------------------------------------------------------
# probe-resume
# ---------------------------------------------------------------------------


def _resume_batches(pm: ProbeModel, steps: int, seed: int) -> list[dict[str, Any]]:
    """One fixed batch per step, derived from the step index alone."""
    allowed = [t for t in range(min(pm.vocab_size, 4096)) if t not in pm.stop_ids and t != pm.pad_id]
    batches = []
    for step in range(steps):
        generator = torch.Generator().manual_seed(seed * 9_973 + step)
        rows = []
        for index in range(2):
            prompt = [allowed[int(i)] for i in torch.randint(len(allowed), (4 + index,), generator=generator)]
            body = [allowed[int(i)] for i in torch.randint(len(allowed), (10 - 3 * index,), generator=generator)]
            rows.append({"ids": prompt + body + [pm.stop_ids[1]], "prompt_length": len(prompt)})
        batches.append(assemble_batch(rows, pm.pad_id, pm.device))
    return batches


def run_resume_probe(
    make_model: Callable[[], ProbeModel],
    checkpoint_path: Path,
    *,
    total_steps: int = 5,
    interrupt_after: int = 2,
    lr: float = 1e-3,
    seed: int = 0,
    chunk_size: int = 256,
    top_k: int = 16,
    keep_weights_below: int = 50_000_000,
):
    if not 0 < interrupt_after < total_steps:
        raise ValueError("interrupt_after must lie strictly between 0 and total_steps")

    def start():
        pm = make_model()
        batches = _resume_batches(pm, total_steps, seed)
        teachers = [teacher_topk(pm, batch, top_k, chunk_size) for batch in batches]  # BF16, before wrapping
        wrap_to_w3(pm)
        optimizer = AdamWBF16([p for p in pm.model.parameters() if p.requires_grad], lr=lr, seed=seed)
        scheduler = build_cosine_warmup_scheduler(optimizer, total_steps=total_steps, warmup_steps=1)
        return pm, batches, teachers, optimizer, scheduler

    def advance(state, first: int, last: int) -> list[float]:
        pm, batches, teachers, optimizer, scheduler = state
        losses = []
        for step in range(first, last):
            loss, _, _ = qad_loss(pm, batches[step], teachers[step], chunk_size)
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        return losses

    def fingerprint(pm: ProbeModel):
        layers = wrapped_layers(pm.model)
        small = sum(layer.weight.numel() for layer in layers.values()) <= keep_weights_below
        weights = {name: layer.weight.detach().cpu().clone() for name, layer in layers.items()} if small else None
        return compute_parameter_checksum(pm.model), weights

    state = start()
    continuous = advance(state, 0, total_steps)
    checksum_continuous, weights_continuous = fingerprint(state[0])
    # Dropped here, before the next model is built: two models with their optimizer state do not fit one GPU, and
    # a reference held by this frame would keep the first alive through the second load.
    state = None
    _release()

    state = start()
    before = advance(state, 0, interrupt_after)
    save_training_checkpoint(
        checkpoint_path, model=state[0].model, optimizer=state[3], scheduler=state[4], step=interrupt_after,
        version_id=interrupt_after, arm_name="gate12_probe_resume", bits=W3_BITS, group_size=W3_GROUP_SIZE,
    )
    state = None
    _release()

    state = start()  # a fresh model, optimizer and scheduler: nothing survives but the file
    metadata = load_training_checkpoint(checkpoint_path, model=state[0].model, optimizer=state[3], scheduler=state[4])
    resumed = advance(state, interrupt_after, total_steps)
    checksum_resumed, weights_resumed = fingerprint(state[0])
    state = None
    _release()

    max_diff = None
    if weights_continuous is not None and weights_resumed is not None:
        max_diff = max(
            float((weights_continuous[name].float() - weights_resumed[name].float()).abs().max())
            for name in weights_continuous
        )
    checks = [
        Check(
            "losses_before_interrupt_match",
            PASS if before == continuous[:interrupt_after] else FAIL,
            f"continuous {continuous[:interrupt_after]} against interrupted {before}",
        ),
        Check(
            "losses_after_resume_match",
            PASS if resumed == continuous[interrupt_after:] else FAIL,
            f"continuous {continuous[interrupt_after:]} against resumed {resumed}",
        ),
        Check(
            "weights_after_resume_identical",
            PASS if checksum_resumed == checksum_continuous and max_diff in (None, 0.0) else FAIL,
            f"parameter checksum {checksum_continuous[:16]} against {checksum_resumed[:16]}; max |diff| {max_diff}",
        ),
        Check(
            "checkpoint_step_recorded",
            PASS if metadata.get("step") == interrupt_after else FAIL,
            f"checkpoint records step {metadata.get('step')}",
        ),
        Check(
            "weights_moved",
            PASS if len(set(continuous)) > 1 else FAIL,
            f"{total_steps} losses, {len(set(continuous))} distinct",
        ),
    ]
    report = {
        "total_steps": total_steps,
        "interrupt_after": interrupt_after,
        "lr": lr,
        "losses_continuous": continuous,
        "losses_resumed": before + resumed,
        "checksum_continuous": checksum_continuous,
        "checksum_resumed": checksum_resumed,
        "max_abs_weight_diff": max_diff,
    }
    return report, checks


def cmd_probe_resume(args: argparse.Namespace) -> int:
    factory = _model_factory(args)
    checkpoint = Path(args.checkpoint) if args.checkpoint else REPO_ROOT / "artifacts" / "gate12" / "probe_resume.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # cuBLAS is deterministic only with a fixed workspace, read when its handle is first made.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        report, checks = run_resume_probe(factory, checkpoint, lr=args.lr, seed=args.seed, chunk_size=args.chunk_size)
    finally:
        if not args.keep_checkpoint and checkpoint.exists():
            checkpoint.unlink()
    return _finish("probe-resume", report, checks, args.out)


# ---------------------------------------------------------------------------
# check-packed
# ---------------------------------------------------------------------------


def pack_w3_codes(codes) -> Any:
    """Pack int8 codes in ``[-3, 3]`` at three bits each: eight codes to three bytes, little-endian."""
    flat = (codes.reshape(-1).to(torch.int32) + 3)
    if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) > 6):
        raise ValueError("codes fall outside the symmetric 7-level grid [-3, 3]")
    flat = torch.cat([flat, flat.new_zeros((-flat.numel()) % 8)]).reshape(-1, 8)
    word = sum(flat[:, i] << (3 * i) for i in range(8))
    return torch.stack([(word >> shift) & 0xFF for shift in (0, 8, 16)], dim=1).to(torch.uint8).reshape(-1)


def unpack_w3_codes(packed, shape: Sequence[int]) -> Any:
    count = math.prod(shape)
    triples = packed.to(torch.int32).reshape(-1, 3)
    word = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
    codes = torch.stack([(word >> (3 * i)) & 0x7 for i in range(8)], dim=1).reshape(-1)[:count]
    return (codes - 3).to(torch.int8).reshape(tuple(shape))


def probe_pack_exactness(model, deadline: float) -> dict[str, Any]:
    """Pack every wrapped layer to 3-bit codes and BF16 group scales, unpack, and compare with the snapped weight."""
    layers = wrapped_layers(model)
    done = code_count = packed_bytes = 0
    exact = True
    for name, layer in layers.items():
        if time.monotonic() > deadline:
            break
        snap = layer.snap_to_grid()
        packed = pack_w3_codes(snap.codes)
        restored = unpack_w3_codes(packed, snap.codes.shape)
        exact = exact and torch.equal(restored, snap.codes)
        exact = exact and torch.equal(dequantize(restored, snap.scales, layer.group_size), snap.snapped_weight)
        code_count += snap.codes.numel()
        packed_bytes += packed.numel() + snap.scales.numel() * 2
        done += 1
    return {
        "layers_checked": done,
        "layers_total": len(layers),
        "round_trip_exact": bool(exact and done == len(layers)),
        "timed_out": done < len(layers),
        "packed_bytes": packed_bytes,
        "bits_per_weight": 8 * packed_bytes / code_count if code_count else math.nan,
    }


def probe_runtime_candidates() -> dict[str, Any]:
    """Which runtime could serve a symmetric 7-level, group-128, BF16-scale grid natively. Read-only."""
    found: dict[str, Any] = {}
    try:
        from halo.kernels.lowp.spec import QuantFormat  # noqa: PLC0415

        formats = list(get_args(QuantFormat))
        # Halo's formats are block-scaled floats (docs/HALO_130_SEAM_AUDIT.md, section 2.1); none is an integer grid.
        integer = [name for name in formats if not re.search(r"fp\d", name)]
        found["halo_lowp"] = {"available": True, "formats": formats, "integer_formats": integer}
    except Exception as error:  # Halo imports only inside its image; anything else is "not available here"
        found["halo_lowp"] = {"available": False, "detail": f"{type(error).__name__}: {error}"}
    for distribution in ("compressed-tensors", "vllm"):
        found[distribution] = {"installed_version": _installed_version(distribution)}
    return found


def decide_packed_verdict(pack: dict[str, Any], runtime: Optional[dict[str, Any]]) -> tuple[str, list[str]]:
    """``packed_verified`` only on positive evidence for every condition; anything missing keeps the weaker claim."""
    reasons = []
    if not pack.get("round_trip_exact"):
        reasons.append("3-bit pack and unpack did not reproduce every snapped weight" if not pack.get("timed_out")
                       else "the pack round trip did not finish inside the time box")
    runtime = runtime or {}
    for key, reason in (
        ("served_natively_packed", "no runtime was shown to hold the weights as packed 3-bit codes while serving"),
        (
            "logprob_parity_verified",
            "no log-prob parity against the snapped BF16 reference was measured on a packed runtime",
        ),
        ("grid_exact", "no runtime was shown to reproduce the symmetric 7-level g=128 BF16-scale grid exactly"),
    ):
        if runtime.get(key) is not True:
            reasons.append(reason)
    return ("packed_verified", []) if not reasons else ("token_efficiency_only", reasons)


def hardware_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"sku": None, "gpu_count": 0, "driver_version": None, "cuda_version": None,
                             "platform": f"{platform.system()} {platform.machine()}"}
    if torch is not None and torch.cuda.is_available():
        facts |= {
            "sku": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "driver_version": _driver_version(),
            "cuda_version": torch.version.cuda,
        }
    return facts


def update_precision_manifest(path: Any, patch: dict[str, Any], command: str) -> dict[str, Any]:
    """Merge ``patch`` into the precision manifest, key by key, and stamp who wrote it."""
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))

    def merge(target: dict[str, Any], source: dict[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = value

    merge(manifest, patch)
    manifest["status"] = "probed"
    manifest["updated_utc"] = _utc_now()
    manifest["updated_by"] = f"scripts/edgethink/gate12_probe.py {command}"
    path.write_text(json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8")
    return manifest


def run_packed_probe(
    pm: ProbeModel,
    *,
    timebox_seconds: float,
    manifest_path: Optional[Any] = None,
    runtime_probe: Optional[Callable[[ProbeModel, float], dict[str, Any]]] = None,
):
    """``pm`` is wrapped. ``runtime_probe(pm, deadline)`` may return evidence from a live packed runtime with the
    boolean keys ``served_natively_packed``, ``logprob_parity_verified`` and ``grid_exact``."""
    started = time.monotonic()
    deadline = started + timebox_seconds
    pack = probe_pack_exactness(pm.model, deadline)
    candidates = probe_runtime_candidates()
    runtime: Optional[dict[str, Any]] = None
    if runtime_probe is not None and time.monotonic() < deadline:
        runtime = runtime_probe(pm, deadline)
    timed_out = pack["timed_out"] or time.monotonic() > deadline
    verdict, reasons = decide_packed_verdict(pack, None if timed_out else runtime)
    status = "timed_out" if timed_out else "completed"
    evidence = {"pack": pack, "runtime_candidates": candidates, "runtime": runtime, "reasons": reasons,
                "model": pm.label, "elapsed_seconds": round(time.monotonic() - started, 3)}
    checks = [
        Check(
            "pack_round_trip_exact",
            PASS if pack["round_trip_exact"] else FAIL,
            f"{pack['layers_checked']} of {pack['layers_total']} layers, "
            f"{pack['bits_per_weight']:.4f} bits per weight",
        ),
        Check(
            "inside_time_box",
            PASS if not timed_out else WARN,
            f"{evidence['elapsed_seconds']} s of {timebox_seconds} s",
        ),
        Check("packed_runtime_verdict", PASS, f"{verdict}" + (f": {'; '.join(reasons)}" if reasons else "")),
    ]
    if manifest_path is not None:
        update_precision_manifest(
            manifest_path,
            {
                "packed_runtime": {
                    "verdict": verdict,
                    "probe_status": status,
                    "probe_timebox_seconds": timebox_seconds,
                    "probed_utc": _utc_now(),
                    "evidence": evidence,
                },
                "hardware": hardware_facts(),
            },
            "check-packed",
        )
    return {"verdict": verdict, "probe_status": status, **evidence}, checks


def cmd_check_packed(args: argparse.Namespace) -> int:
    if args.cpu_toy and args.manifest is None:
        manifest = None  # a toy result is never written into the tracked manifest
    else:
        manifest = Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
    pm = _model_factory(args)()
    wrap_to_w3(pm)
    report, checks = run_packed_probe(pm, timebox_seconds=args.timebox_seconds, manifest_path=manifest)
    report["manifest"] = None if manifest is None else str(manifest)
    return _finish("check-packed", report, checks, args.out)


# ---------------------------------------------------------------------------
# check-attn: the per-tower attention dictionary, on a model built without weights
# ---------------------------------------------------------------------------

ATTN_CHECK_LABELS = ("sdpa", "sdpa_flex_sliding")
ATTN_CHECK_AUTO_CLASSES = ("AutoModelForImageTextToText", "AutoModelForCausalLM")
# "per_tower" is what gemma4_attn_implementation returns and the one the verdict rests on. The others are recorded
# beside it: the dictionary with the root key the other way, without a vision entry, and the single string Halo
# passes, which is expected to fail on the audio tower.
ATTN_CHECK_VARIANTS = ("per_tower", "per_tower_other_root", "per_tower_vision_default", "single_string")


def attn_check_variant(config: Any, label: str, variant: str) -> Any:
    if variant == "per_tower":
        return gemma4_attn_implementation(config, label)
    if variant == "per_tower_other_root":
        return gemma4_attn_implementation(config, label, set_root=not GEMMA4_ATTN_SETS_ROOT)
    if variant == "per_tower_vision_default":
        return gemma4_attn_implementation(config, label, vision_attn=None)
    if variant == "single_string":
        return label
    raise ValueError(f"unknown variant {variant!r}")


def build_on_meta(auto_class: str, config: Any, attn_implementation: Any) -> Any:
    """The model of ``config`` with its parameters on the meta device: every module is built, no weight is held."""
    transformers = _transformers()
    kwargs = {"attn_implementation": attn_implementation, dtype_keyword(transformers.__version__): torch.bfloat16}
    with torch.device("meta"):
        return getattr(transformers, auto_class).from_config(config, **kwargs)


def run_attn_check(
    load_config: Callable[[], Any],
    build_model: Callable[[str, Any, Any], Any],
    *,
    labels: Sequence[str] = ATTN_CHECK_LABELS,
    auto_classes: Sequence[str] = ATTN_CHECK_AUTO_CLASSES,
    expected_wrapped: int = EXPECTED_WRAPPED_LINEARS,
    target_prefixes: Sequence[str] = TARGET_PREFIXES,
):
    """Build the model under every label and variant and say whether the per-tower dictionary does its job.

    ``load_config()`` returns a fresh config each time, because a build writes the attention implementation into
    it. For each label the ``per_tower`` build must succeed under every Auto class with the text tower on the
    label, the vision tower on SDPA and the audio tower on eager, and the W3 wrapper must find the expected number
    of decoder linears with no violation.
    """
    builds: list[dict[str, Any]] = []
    for label in labels:
        for variant in ATTN_CHECK_VARIANTS:
            for auto_class in auto_classes if variant == "per_tower" else auto_classes[:1]:
                config = load_config()
                attn = attn_check_variant(config, label, variant)
                entry: dict[str, Any] = {
                    "label": label, "variant": variant, "auto_class": auto_class, "attn_implementation": attn,
                    "built": False,
                }
                model = None
                try:
                    model = build_model(auto_class, config, attn)
                    entry |= {
                        "built": True,
                        "model_class": type(model).__name__,
                        "towers": tower_attn_implementations(model.config),
                        "text_attention_effective": text_tower_attention(model.config),
                    }
                    if variant == "per_tower":
                        prefixes = tuple(target_prefixes)
                        manifest = wrap_decoder_linears(
                            model, bits=W3_BITS, group_size=W3_GROUP_SIZE, allowed_target_prefixes=prefixes
                        )
                        entry["wrapped_linears"] = manifest["wrap"]["num_wrapped_modules"]
                        entry["manifest_violations"] = len(manifest["summary"]["violations"])
                except Exception as error:  # every failure is a finding of this check
                    entry["error"] = f"{type(error).__name__}: {error}"[:1500]
                builds.append(entry)
                del model
                gc.collect()

    def good(entry: dict[str, Any]) -> bool:
        towers = entry.get("towers") or {}
        return bool(
            entry["built"]
            and "error" not in entry
            and towers.get("text_config") == entry["label"]
            and entry.get("text_attention_effective") == entry["label"]
            and towers.get("audio_config") == GEMMA4_AUDIO_ATTN
            and towers.get("vision_config", GEMMA4_VISION_ATTN) == GEMMA4_VISION_ATTN
            and entry.get("wrapped_linears") == expected_wrapped
            and entry.get("manifest_violations") == 0
        )

    def brief(entry: dict[str, Any]) -> str:
        if not entry["built"] or "error" in entry:
            return f"{entry['auto_class']}: {entry.get('error', 'not built')[:300]}"
        return (
            f"{entry['auto_class']} -> {entry['model_class']}, towers {entry['towers']}"
            + (f", {entry['wrapped_linears']} wrapped" if "wrapped_linears" in entry else "")
        )

    checks: list[Check] = []
    for label in labels:
        mine = [entry for entry in builds if entry["label"] == label]
        primary = [entry for entry in mine if entry["variant"] == "per_tower"]
        checks.append(
            Check(
                f"per_tower_attention[{label}]",
                PASS if primary and all(good(entry) for entry in primary) else FAIL,
                "; ".join(brief(entry) for entry in primary),
            )
        )
        single = [entry for entry in mine if entry["variant"] == "single_string"]
        refused = bool(single) and all(not entry["built"] and "Audio" in entry.get("error", "") for entry in single)
        checks.append(
            Check(
                f"single_label_refused_by_audio_tower[{label}]",
                PASS if refused else WARN,
                ("reproduces the load failure: " if refused else "does NOT reproduce the load failure: ")
                + "; ".join(brief(entry) for entry in single),
            )
        )
        for variant in ("per_tower_other_root", "per_tower_vision_default"):
            others = [entry for entry in mine if entry["variant"] == variant]
            checks.append(Check(f"recorded_{variant}[{label}]", PASS, "; ".join(brief(entry) for entry in others)))
    return {"builds": builds, "root_key_set": GEMMA4_ATTN_SETS_ROOT}, checks


def cmd_check_attn(args: argparse.Namespace) -> int:
    if torch is None:
        raise SystemExit("check-attn needs torch and a transformers that knows the model (the Halo image)")
    transformers = _transformers()
    resolve_build_config = _halo_attr(_MODEL_PREPARATION, "resolve_build_config")

    def load_config() -> Any:
        if resolve_build_config is not None:
            return resolve_build_config(args.model, revision=args.revision, trust_remote_code=False)
        return transformers.AutoConfig.from_pretrained(args.model, revision=args.revision)

    # sdpa_flex_sliding is Halo's own registry entry; Halo registers it at the load, on CUDA only.
    register = _halo_attr("halo.models.attention.sdpa_flex_sliding", "register_flex_sliding_attention")
    registered = register() if register is not None else None
    resolved_here, source = resolve_attn_implementation(load_config(), "sdpa")
    labels = [label for label in args.labels.split(",") if label]
    report, checks = run_attn_check(
        load_config, build_on_meta, labels=labels, expected_wrapped=EXPECTED_WRAPPED_LINEARS
    )
    report |= {
        "model": f"{args.model}@{args.revision[:8]}",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "flex_sliding_registered": registered,
        "halo_resolves_sdpa_to_here": resolved_here,
        "halo_resolution_source": source,
    }
    return _finish("check-attn", report, checks, args.out)


# ---------------------------------------------------------------------------
# check-push: Halo's weight push over the wrapped model, with no weights and no engine
# ---------------------------------------------------------------------------


class RecordingSender:
    """Halo's four-method sender protocol, keeping names and shapes and sending nothing."""

    def __init__(self) -> None:
        self.scoped_modules = 0
        self.sent: list[tuple[str, tuple[int, ...]]] = []
        self.finished = self.aborted = False

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None:
        self.scoped_modules = sum(1 for _ in module_names)

    def update_named_param(self, name: str, weights: Any, *, owned: bool = False) -> None:
        self.sent.append((name, tuple(weights.shape)))

    def finish_weight_update(self) -> None:
        self.finished = True

    def abort_weight_update(self) -> None:
        self.aborted = True


def run_push_check(model: Any, push: Callable[[Any, Any], None], expected_wrapped: int = EXPECTED_WRAPPED_LINEARS):
    """Run a weight push over a wrapped model into a sender that records, and say what the engine would be sent.

    ``push(model, sender)`` is Halo's ``sync_weights_to_client``. Two passes: one into a bare recorder, which shows
    the names and shapes Halo emits for a model whose linears are ``STEQuantizedLinear`` (its forwarder renames
    keys to the checkpoint's own and may hold tensors for a converter); one through a :class:`SnappingSender`,
    which must snap every wrapped layer exactly once. On the meta device the snapping sender can match by name
    only, which is stricter than a live push, where it matches the parameter's storage first.
    """
    layers = wrapped_layers(model)
    wrapped = {f"{name}.weight": tuple(layer.weight.shape) for name, layer in layers.items()}
    parameters = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    recorder, error = RecordingSender(), None
    try:
        push(model, recorder)
    except Exception as failure:  # the finding this check exists for
        error = f"{type(failure).__name__}: {failure}"[:1500]
        error_trace = traceback.format_exc().splitlines()[-30:]
    sent = dict(recorder.sent)
    names = [name for name, _ in recorder.sent]
    under_module_name = sorted(name for name in wrapped if name in sent)
    reshaped = sorted(name for name in under_module_name if sent[name] != wrapped[name])
    renamed = [name for name in names if name not in parameters]
    unsent = sorted(name for name in parameters if name not in sent)
    checks = [
        Check(
            "halo_push_runs_on_wrapped_model",
            PASS if error is None and recorder.finished and not recorder.aborted else FAIL,
            error or f"{len(names)} tensors emitted for {len(parameters)} parameters, update closed",
        ),
        Check(
            "wrapped_weights_emitted_under_module_names",
            PASS if len(under_module_name) == expected_wrapped == len(wrapped) else WARN if error is None else FAIL,
            f"{len(under_module_name)} of {len(wrapped)} wrapped weights emitted as <module path>.weight "
            f"(expected {expected_wrapped}); {len(renamed)} emitted names are not parameter names {renamed[:3]}",
        ),
        Check(
            "wrapped_weights_keep_their_shape",
            PASS if under_module_name and not reshaped else FAIL,
            f"{len(reshaped)} of {len(under_module_name)} changed shape on the way {reshaped[:3]}",
        ),
    ]
    snapping: dict[str, Any] = {"status": "not_run"}
    if error is None:
        inner = RecordingSender()
        sender = SnappingSender(inner, model)
        try:
            push(model, sender)
            sender.require_complete()
            snapping = {"status": "complete", "snapped": len(sender.snapped), "forwarded": len(sender.forwarded)}
            checks.append(
                Check(
                    "snapping_sender_snaps_every_wrapped_layer",
                    PASS if len(sender.snapped) == expected_wrapped else FAIL,
                    f"{len(sender.snapped)} snapped exactly once, {len(sender.forwarded)} tensors forwarded",
                )
            )
        except Exception as failure:
            snapping = {"status": "failed", "error": f"{type(failure).__name__}: {failure}"[:1500]}
            checks.append(Check("snapping_sender_snaps_every_wrapped_layer", FAIL, snapping["error"]))
    report = {
        "parameters": len(parameters),
        "wrapped": len(wrapped),
        "emitted": len(names),
        "emitted_distinct": len(sent),
        "scoped_modules": recorder.scoped_modules,
        "wrapped_under_module_name": len(under_module_name),
        "renamed_examples": renamed[:10],
        "unsent_parameter_examples": unsent[:10],
        "unsent_parameters": len(unsent),
        "first_emitted": names[:5],
        "snapping_sender": snapping,
        "error": error,
        "error_trace": None if error is None else error_trace,
    }
    return report, checks


def cmd_check_push(args: argparse.Namespace) -> int:
    if torch is None:
        raise SystemExit("check-push needs torch, transformers and Halo (the Halo image)")
    transformers = _transformers()
    resolve_build_config = _halo_attr(_MODEL_PREPARATION, "resolve_build_config")
    config = (
        resolve_build_config(args.model, revision=args.revision, trust_remote_code=False)
        if resolve_build_config is not None
        else transformers.AutoConfig.from_pretrained(args.model, revision=args.revision)
    )
    label, source = resolve_attn_implementation(config, "sdpa")
    model = build_on_meta("AutoModelForImageTextToText", config, gemma4_attn_implementation(config, label))
    wrap_decoder_linears(model, bits=W3_BITS, group_size=W3_GROUP_SIZE, allowed_target_prefixes=TARGET_PREFIXES)
    sync_weights_to_client = _halo_attr("halo.trainers.grpo.rollout.weight_push", "sync_weights_to_client")
    if sync_weights_to_client is None:
        raise SystemExit("Halo's sync_weights_to_client does not import here: check-push needs the Halo image")
    report, checks = run_push_check(model, lambda module, sender: sync_weights_to_client(module, sender, True, True))
    report |= {
        "model": f"{args.model}@{args.revision[:8]}",
        "model_class": type(model).__name__,
        "attn_implementation": label,
        "attn_implementation_source": source,
        "transformers": transformers.__version__,
        "device": "meta",
    }
    return _finish("check-push", report, checks, args.out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(
        name: str, handler: Callable[[argparse.Namespace], int], needs_model: bool = True
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--out", default=None, help="write the JSON report here")
        if needs_model:
            sub.add_argument("--cpu-toy", action="store_true", help="run on the toy model, on CPU")
            sub.add_argument("--model", default=MODEL_ID)
            sub.add_argument("--revision", default=MODEL_REVISION)
            sub.add_argument("--device", default="cuda:0")
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--chunk-size", type=int, default=256)
        return sub

    env = add("check-env", cmd_check_env, needs_model=False)
    env.add_argument("--repo", default=str(REPO_ROOT))
    env.add_argument("--base-commit", default=EXPECTED_BASE_COMMIT)
    env.add_argument(
        "--container-runtime",
        action="store_true",
        help="inside the Halo container, for a checkout mounted without .git: skip the git-history checks",
    )
    env.add_argument("--image-root", default=os.environ.get("HALO_IMAGE_ROOT", "/workspace"))

    attn = add("check-attn", cmd_check_attn, needs_model=False)
    attn.add_argument("--model", default=MODEL_ID)
    attn.add_argument("--revision", default=MODEL_REVISION)
    attn.add_argument("--labels", default=",".join(ATTN_CHECK_LABELS), help="comma-separated text-tower labels")

    push = add("check-push", cmd_check_push, needs_model=False)
    push.add_argument("--model", default=MODEL_ID)
    push.add_argument("--revision", default=MODEL_REVISION)

    model = add("probe-model", cmd_probe_model)
    model.add_argument("--max-new-tokens", type=int, default=64)
    model.add_argument("--eos-attempts", type=int, default=50)
    model.add_argument("--top-k", type=int, default=64)
    model.add_argument("--manifest", default=None, help="precision manifest to update with the measurements")

    sync = add("probe-sync", cmd_probe_sync)
    sync.add_argument("--vllm-url", default=None)
    sync.add_argument("--group-port", type=int, default=0)
    sync.add_argument("--cycles", type=int, default=3)
    sync.add_argument("--perturb-scale", type=float, default=0.25)
    sync.add_argument("--parity-tol-nats", type=float, default=0.15)
    sync.add_argument("--delta-rel-tol", type=float, default=0.5)
    sync.add_argument("--stale-tol-nats", type=float, default=0.05)
    sync.add_argument("--skip-key-sweep", action="store_true", help="skip the round per projection kind")
    sync.add_argument("--row-tokens", type=int, default=600)

    resume = add("probe-resume", cmd_probe_resume)
    resume.add_argument("--lr", type=float, default=1e-3)
    resume.add_argument("--checkpoint", default=None)
    resume.add_argument("--keep-checkpoint", action="store_true")

    packed = add("check-packed", cmd_check_packed)
    packed.add_argument("--timebox-seconds", type=float, default=600.0)
    packed.add_argument("--manifest", default=None, help=f"default {DEFAULT_MANIFEST.relative_to(REPO_ROOT)}")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
