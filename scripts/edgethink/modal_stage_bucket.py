"""Copy files between the Modal Volume and the private Hugging Face bucket, cloud to cloud.

    python scripts/edgethink/modal_stage_bucket.py --create-secret        # once: the token, from this machine
    python -m modal run scripts/edgethink/modal_stage_bucket.py --bucket <user>/edgethink-runs \
        --weights runs/<run>/checkpoint-<step>/model.safetensors --aux-dir checkpoints/<export> \
        --dest checkpoints/<name>
    python -m modal run scripts/edgethink/modal_stage_bucket.py --bucket <user>/edgethink-runs \
        --source calibration/<job> --fetch <file>,<file> --sha256 <file>=<hex>,<file>=<hex> --dest calibration/<job>

A CPU container mounts the Volume and reads the bucket back as private. To the bucket it copies the weights file
and the base model's configuration and tokenizer files (``AUX_FILES`` of ``--aux-dir``) into ``<dest>/`` and returns
each file's size and SHA-256. From the bucket (``--fetch``) it copies files of ``<source>/`` into ``<dest>/`` of the
Volume and keeps one only if its SHA-256 there is the one in the bucket's ``checksums.json`` and the one given.
The Hugging Face token reaches the container as the Modal secret ``edgethink-hf-token``; ``--create-secret``
stores it there from this machine's login and never prints it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from huggingface_hub import get_token

SCRIPTS = Path(__file__).resolve().parent
REMOTE_SCRIPTS = "/opt/edgethink/scripts/edgethink"  # where the image holds the helper this module imports
for entry in (str(SCRIPTS), REMOTE_SCRIPTS):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_probe_sync as jobs  # noqa: E402

try:
    import modal
except ImportError:  # the tests and the container's helpers do not need it
    modal = None

APP_NAME = "edgethink-stage-bucket"
VOLUME_NAME = "edgethink-runs"
VOLUME_MOUNT = "/mnt/halo"
SECRET_NAME = "edgethink-hf-token"
TOKEN_VARIABLE = "HF_TOKEN"
HUB_CLI = "huggingface_hub==2.5.0"  # the release whose `hf buckets` commands the job runners use
AUX_FILES = (
    "README.md", "chat_template.jinja", "config.json", "generation_config.json", "processor_config.json",
    "tokenizer.json", "tokenizer_config.json",
)  # fmt: skip
TIMEOUT_SECONDS = 3600
CHECKSUMS_FILE = "checksums.json"  # beside the files of a bucket directory: name -> sha256 and bytes


def volume_file(relative: str) -> Path:
    """A path under the Volume's mount. Raises ``ValueError`` for an absolute path or one that leaves the Volume."""
    if not relative or relative.startswith(("/", "\\")) or ".." in Path(relative).parts or ":" in relative:
        raise ValueError(f"{relative!r} is not a path inside the Volume")
    return Path(VOLUME_MOUNT) / relative


def staged_files(weights: Path, aux_dir: Path) -> list[Path]:
    """The weights file, then ``AUX_FILES`` of ``aux_dir``. Raises ``ValueError`` when one of them is missing."""
    files = [weights, *(aux_dir / name for name in AUX_FILES)]
    missing = [str(path) for path in files if not path.is_file()]
    if weights.suffix != ".safetensors":
        raise ValueError(f"{weights} is not a .safetensors file")
    if missing:
        raise ValueError(f"not on the Volume: {missing}")
    return files


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_to_bucket(
    files: Sequence[Path], bucket: str, dest: str, *, run_cli: jobs.Runner = jobs.run_cli
) -> dict[str, Any]:
    """Copy ``files`` to ``<dest>/`` of the bucket and return their sizes and digests.

    Raises ``RuntimeError`` when the bucket does not read back as private, before anything is copied, and when a
    copy fails.
    """
    record = jobs.require_private_bucket(bucket, run_cli)
    copied: dict[str, Any] = {}
    for path in files:
        started = time.monotonic()
        destination = jobs.bucket_uri(bucket, f"{dest}/{path.name}")
        entry = {"bytes": path.stat().st_size, "sha256": sha256_of(path)}
        result = run_cli(["hf", "buckets", "cp", str(path), destination])
        if result.returncode != 0:
            detail = result.stderr.strip()[-300:]
            raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {detail}")
        copied[path.name] = entry | {"seconds": round(time.monotonic() - started, 1)}
        print(f"copied {path.name}: {entry['bytes']:,} bytes in {copied[path.name]['seconds']} s", flush=True)
    return {"bucket": record.get("id", bucket), "private": True, "dest": dest, "files": copied}


def parse_digests(text: str) -> dict[str, str]:
    """``name=hex,name=hex`` as a mapping. Raises ``ValueError`` on a pair that is not a name and a SHA-256."""
    digests: dict[str, str] = {}
    for pair in filter(None, (part.strip() for part in text.split(","))):
        name, _, digest = pair.partition("=")
        if not name or not re.fullmatch(r"[0-9a-f]{64}", digest) or name in digests:
            raise ValueError(f"{pair!r} is not <file>=<64 lowercase hex digits>, each file once")
        digests[name] = digest
    return digests


def copy_from_bucket(
    bucket: str,
    source: str,
    names: Sequence[str],
    dest: Path,
    expected: Mapping[str, str],
    *,
    run_cli: jobs.Runner = jobs.run_cli,
) -> dict[str, Any]:
    """Copy ``names`` of ``<source>/`` of the bucket, and its ``checksums.json``, into ``dest`` and verify each.

    A file stays in ``dest`` only when its SHA-256 there is both the one ``checksums.json`` records for it and the
    one ``expected`` gives. Raises ``ValueError`` when ``expected`` lacks one of ``names``, before anything is
    copied, and ``RuntimeError`` when the bucket does not read back as private, also before any copy, when a copy
    fails, and when a digest is missing from ``checksums.json`` or differs; that file is removed first.
    """
    absent = [name for name in names if name not in expected]
    if absent or not names:
        raise ValueError(f"no expected SHA-256 was given for {absent}" if absent else "no file was named")
    record = jobs.require_private_bucket(bucket, run_cli)
    dest.mkdir(parents=True, exist_ok=True)

    def copy(name: str) -> Path:
        origin, target = jobs.bucket_uri(bucket, f"{source}/{name}"), dest / name
        result = run_cli(["hf", "buckets", "cp", origin, str(target)])
        if result.returncode != 0 or not target.is_file():
            detail = result.stderr.strip()[-300:]
            raise RuntimeError(f"download of {origin} failed (exit {result.returncode}): {detail}")
        return target

    recorded = json.loads(copy(CHECKSUMS_FILE).read_text(encoding="utf-8"))
    copied: dict[str, Any] = {}
    for name in names:
        started = time.monotonic()
        target = copy(name)
        digest, listed = sha256_of(target), (recorded.get(name) or {}).get("sha256")
        if digest != listed or digest != expected[name]:
            target.unlink()
            raise RuntimeError(
                f"{name}: SHA-256 {digest} on the Volume, {listed} in {CHECKSUMS_FILE} of the bucket, "
                f"{expected[name]} expected; the copy was removed"
            )
        copied[name] = {
            "bytes": target.stat().st_size, "sha256": digest, "matches_checksums_file": True,
            "matches_expected": True, "seconds": round(time.monotonic() - started, 1),
        }  # fmt: skip
        print(f"copied {name}: {copied[name]['bytes']:,} bytes in {copied[name]['seconds']} s, verified", flush=True)
    return {
        "bucket": record.get("id", bucket), "private": True, "source": source, "dest": str(dest),
        "checksums_file_sha256": sha256_of(dest / CHECKSUMS_FILE), "files": copied,
    }  # fmt: skip


def create_secret() -> None:
    """Store this machine's Hugging Face token as the Modal secret. The value is never printed."""
    token = get_token()
    if not token:
        raise SystemExit("no Hugging Face token on this machine: hf auth login")
    modal.Secret.objects.create(SECRET_NAME, {TOKEN_VARIABLE: token}, allow_existing=True)
    print(f"Modal secret {SECRET_NAME} holds {TOKEN_VARIABLE} ({len(token)} characters, not shown)")


if modal is not None:
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, version=2)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(HUB_CLI)
        .add_local_file(SCRIPTS / "hf_jobs_probe_sync.py", f"{REMOTE_SCRIPTS}/hf_jobs_probe_sync.py")
    )

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name(SECRET_NAME, required_keys=[TOKEN_VARIABLE])],
        cpu=4,
        memory=8192,
        timeout=TIMEOUT_SECONDS,
    )
    def stage(bucket: str, weights: str, aux_dir: str, dest: str) -> dict[str, Any]:
        return copy_to_bucket(staged_files(volume_file(weights), volume_file(aux_dir)), bucket, dest)

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name(SECRET_NAME, required_keys=[TOKEN_VARIABLE])],
        cpu=4,
        memory=8192,
        timeout=TIMEOUT_SECONDS,
    )
    def fetch_to_volume(
        bucket: str, source: str, names: list[str], dest: str, expected: dict[str, str]
    ) -> dict[str, Any]:
        try:
            return copy_from_bucket(bucket, source, names, volume_file(dest), expected)
        finally:
            volume.commit()

    @app.local_entrypoint()
    def main(
        bucket: str, dest: str, weights: str = "", aux_dir: str = "", out: str = "", source: str = "",
        fetch: str = "", sha256: str = "",
    ) -> None:
        jobs.check_bucket(bucket)
        to_volume = bool(fetch)
        if (to_volume and (weights or aux_dir or not source)) or (not to_volume and not (weights and aux_dir)):
            raise SystemExit("give --weights and --aux-dir (to the bucket), or --source, --fetch and --sha256")
        names = [name.strip() for name in fetch.split(",") if name.strip()]
        expected = parse_digests(sha256)
        for relative in (dest,) if to_volume else (weights, aux_dir):
            volume_file(relative)  # refused here, before a container starts
        record = jobs.require_private_bucket(bucket)
        print(f"bucket {record.get('id', bucket)}: private")
        started = time.monotonic()
        if to_volume:
            report = fetch_to_volume.remote(bucket, source, names, dest, expected)
            report |= {"direction": "bucket_to_volume"}
        else:
            report = stage.remote(bucket, weights, aux_dir, dest)
            report |= {"weights": weights, "aux_dir": aux_dir}
        report |= {"seconds": round(time.monotonic() - started, 1)}
        print(json.dumps(report, indent=2))
        if out:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--create-secret", action="store_true", help="store this machine's token as the Modal secret")
    args = parser.parse_args(argv)
    if not args.create_secret:
        parser.error("the copy runs with `python -m modal run`; the only local command is --create-secret")
    create_secret()
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
