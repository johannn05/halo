"""CPU tests of the Volume-to-bucket copy: which files it takes, the private-bucket check before any copy, and
what it reports. No Modal and no Hugging Face: the ``hf`` command is a stand-in."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import modal_stage_bucket as stage  # noqa: E402

BUCKET = "someone/edgethink-runs"


class FakeHF:
    """Records every ``hf`` command and answers ``buckets info`` with ``private``."""

    def __init__(self, *, private=True, fail_on: str = ""):
        self.private, self.fail_on, self.commands = private, fail_on, []

    def __call__(self, command):
        command = list(command)
        self.commands.append(command)
        if command[:3] == ["hf", "buckets", "info"]:
            return subprocess.CompletedProcess(command, 0, json.dumps({"id": BUCKET, "private": self.private}), "")
        failed = bool(self.fail_on) and command[3].endswith(self.fail_on)
        return subprocess.CompletedProcess(command, 1 if failed else 0, "", "connection reset" if failed else "")


def _volume(tmp_path: Path) -> tuple[Path, Path]:
    checkpoint, export = tmp_path / "runs" / "checkpoint-9", tmp_path / "checkpoints" / "export"
    checkpoint.mkdir(parents=True)
    export.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"master weights")
    (checkpoint / "optimizer.pt").write_bytes(b"training state")
    for name in stage.AUX_FILES:
        (export / name).write_text(f"base {name}", encoding="utf-8")
    (export / "model.safetensors").write_bytes(b"snapped weights")      # the export's own weights are not taken
    (export / "export_report.json").write_text("{}", encoding="utf-8")
    return checkpoint / "model.safetensors", export


def test_the_copy_takes_the_master_weights_and_the_base_files_and_nothing_else(tmp_path):
    weights, export = _volume(tmp_path)
    files = stage.staged_files(weights, export)
    assert files[0] == weights and [path.name for path in files[1:]] == list(stage.AUX_FILES)
    assert all(path.parent == export for path in files[1:])
    (export / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="not on the Volume.*tokenizer.json"):
        stage.staged_files(weights, export)
    with pytest.raises(ValueError, match="is not a .safetensors file"):
        stage.staged_files(weights.with_name("optimizer.pt"), export)

    assert stage.volume_file("runs/x/model.safetensors") == Path("/mnt/halo") / "runs" / "x" / "model.safetensors"
    for outside in ("/etc/passwd", "../other", "runs/../../x", "C:/x", ""):
        with pytest.raises(ValueError, match="not a path inside the Volume"):
            stage.volume_file(outside)


def test_files_are_copied_under_the_destination_with_their_sizes_and_digests(tmp_path):
    weights, export = _volume(tmp_path)
    hub = FakeHF()
    report = stage.copy_to_bucket(stage.staged_files(weights, export), BUCKET, "checkpoints/master", run_cli=hub)
    assert hub.commands[0] == ["hf", "buckets", "info", BUCKET, "--json"]           # read back before any copy
    copies = hub.commands[1:]
    assert len(copies) == 1 + len(stage.AUX_FILES) and all(c[:3] == ["hf", "buckets", "cp"] for c in copies)
    assert copies[0][3:] == [str(weights), f"hf://buckets/{BUCKET}/checkpoints/master/model.safetensors"]
    assert copies[-1][4] == f"hf://buckets/{BUCKET}/checkpoints/master/tokenizer_config.json"
    assert report["private"] is True and report["dest"] == "checkpoints/master"
    assert report["files"]["model.safetensors"]["bytes"] == len(b"master weights")
    assert report["files"]["model.safetensors"]["sha256"] == hashlib.sha256(b"master weights").hexdigest()
    assert set(report["files"]) == {"model.safetensors", *stage.AUX_FILES}


def test_nothing_is_copied_to_a_bucket_that_is_not_private_and_a_failed_copy_stops_the_rest(tmp_path):
    weights, export = _volume(tmp_path)
    files = stage.staged_files(weights, export)
    public = FakeHF(private=False)
    with pytest.raises(RuntimeError, match="is not private"):
        stage.copy_to_bucket(files, BUCKET, "checkpoints/master", run_cli=public)
    assert len(public.commands) == 1

    broken = FakeHF(fail_on="config.json")                            # the fourth file: after README and template
    with pytest.raises(RuntimeError, match="config.json failed .exit 1.: connection reset"):
        stage.copy_to_bucket(files, BUCKET, "checkpoints/master", run_cli=broken)
    assert [command[3] for command in broken.commands[1:]] == [str(path) for path in files[:4]]


def test_the_token_goes_to_the_modal_secret_and_is_never_printed(monkeypatch, capsys):
    created = []

    class Objects:
        def create(self, name, values, *, allow_existing=False):
            created.append((name, values, allow_existing))

    monkeypatch.setattr(stage, "modal", type("Modal", (), {"Secret": type("Secret", (), {"objects": Objects()})}))
    monkeypatch.setattr(stage, "get_token", lambda: "hf_not_a_real_token")
    stage.create_secret()
    assert created == [("edgethink-hf-token", {"HF_TOKEN": "hf_not_a_real_token"}, True)]
    printed = capsys.readouterr().out
    assert "hf_not_a_real_token" not in printed and "19 characters" in printed
    monkeypatch.setattr(stage, "get_token", lambda: None)
    with pytest.raises(SystemExit, match="no Hugging Face token"):
        stage.create_secret()


class FakeBucket:
    """A bucket directory held in memory: ``buckets cp`` from it writes the file, ``buckets info`` says private."""

    def __init__(self, files: dict, *, private=True):
        self.files, self.private, self.commands = files, private, []

    def __call__(self, command):
        command = list(command)
        self.commands.append(command)
        if command[:3] == ["hf", "buckets", "info"]:
            return subprocess.CompletedProcess(command, 0, json.dumps({"id": BUCKET, "private": self.private}), "")
        name = command[3].rsplit("/", 1)[-1]
        if name not in self.files:
            return subprocess.CompletedProcess(command, 1, "", "404 not found")
        Path(command[4]).write_bytes(self.files[name])
        return subprocess.CompletedProcess(command, 0, "", "")


def _bucket_dir(**changed) -> tuple[dict, dict]:
    """Two files with their ``checksums.json``, and the digests a caller expects of them."""
    files = {"factors.safetensors": b"clip factors", "moments.safetensors": b"second moments"}
    digests = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    listed = {name: {"sha256": digest, "bytes": len(files[name])} for name, digest in digests.items()}
    files["checksums.json"] = json.dumps(listed).encode("utf-8")
    return files | changed, digests


def test_files_from_the_bucket_land_on_the_volume_only_with_both_digests_right(tmp_path):
    files, digests = _bucket_dir()
    hub, dest = FakeBucket(files), tmp_path / "calibration" / "act_full"
    report = stage.copy_from_bucket(BUCKET, "calibration/act_full", list(digests), dest, digests, run_cli=hub)
    assert hub.commands[0] == ["hf", "buckets", "info", BUCKET, "--json"]           # read back before any copy
    origin = f"hf://buckets/{BUCKET}/calibration/act_full"
    assert hub.commands[1] == ["hf", "buckets", "cp", f"{origin}/checksums.json", str(dest / "checksums.json")]
    assert [command[3] for command in hub.commands[2:]] == [f"{origin}/{name}" for name in digests]
    assert (dest / "factors.safetensors").read_bytes() == b"clip factors"
    assert report["private"] is True and report["source"] == "calibration/act_full"
    assert report["files"]["moments.safetensors"] == {
        "bytes": len(b"second moments"), "sha256": digests["moments.safetensors"], "matches_checksums_file": True,
        "matches_expected": True, "seconds": report["files"]["moments.safetensors"]["seconds"],
    }  # fmt: skip
    assert report["checksums_file_sha256"] == hashlib.sha256(files["checksums.json"]).hexdigest()


def test_a_file_whose_digest_differs_from_either_record_is_removed_and_stops_the_copy(tmp_path):
    files, digests = _bucket_dir()
    names = list(digests)

    corrupted = FakeBucket(files | {"factors.safetensors": b"clip factorz"})         # not what checksums.json lists
    with pytest.raises(RuntimeError, match="factors.safetensors: SHA-256 .* the copy was removed"):
        stage.copy_from_bucket(BUCKET, "c", names, tmp_path / "a", digests, run_cli=corrupted)
    assert not (tmp_path / "a" / "factors.safetensors").exists()
    assert len(corrupted.commands) == 3                                             # the second file was never asked

    other = digests | {"moments.safetensors": hashlib.sha256(b"another calibration").hexdigest()}
    with pytest.raises(RuntimeError, match="moments.safetensors: SHA-256"):          # checksums.json agrees, we do not
        stage.copy_from_bucket(BUCKET, "c", names, tmp_path / "b", other, run_cli=FakeBucket(files))
    assert (tmp_path / "b" / "factors.safetensors").exists() and not (tmp_path / "b" / "moments.safetensors").exists()

    unlisted = files | {"checksums.json": json.dumps({"factors.safetensors": {"sha256": "0" * 64}}).encode()}
    with pytest.raises(RuntimeError, match="factors.safetensors: SHA-256"):
        stage.copy_from_bucket(BUCKET, "c", names, tmp_path / "c", digests, run_cli=FakeBucket(unlisted))
    with pytest.raises(RuntimeError, match="moments.safetensors: SHA-256 .* None in checksums.json"):
        stage.copy_from_bucket(BUCKET, "c", names[1:], tmp_path / "d", digests, run_cli=FakeBucket(unlisted))


def test_nothing_is_fetched_without_an_expected_digest_from_a_public_bucket_or_when_a_file_is_absent(tmp_path):
    files, digests = _bucket_dir()
    names = list(digests)
    hub = FakeBucket(files)
    with pytest.raises(ValueError, match="no expected SHA-256 was given for .'moments.safetensors'."):
        stage.copy_from_bucket(BUCKET, "c", names, tmp_path / "a", {names[0]: digests[names[0]]}, run_cli=hub)
    with pytest.raises(ValueError, match="no file was named"):
        stage.copy_from_bucket(BUCKET, "c", [], tmp_path / "a", digests, run_cli=hub)
    assert hub.commands == [] and not (tmp_path / "a").exists()

    public = FakeBucket(files, private=False)
    with pytest.raises(RuntimeError, match="is not private"):
        stage.copy_from_bucket(BUCKET, "c", names, tmp_path / "b", digests, run_cli=public)
    assert len(public.commands) == 1 and not (tmp_path / "b").exists()

    del files["moments.safetensors"]
    with pytest.raises(RuntimeError, match="download of .*moments.safetensors failed .exit 1.: 404 not found"):
        stage.copy_from_bucket(BUCKET, "c", names, tmp_path / "c", digests, run_cli=FakeBucket(files))


def test_digests_on_the_command_line_are_one_sha256_per_file():
    first, second = "a" * 64, "0123456789abcdef" * 4
    assert stage.parse_digests(f"x.safetensors={first}, y.json={second}") == {"x.safetensors": first, "y.json": second}
    assert stage.parse_digests("") == {}
    for bad in ("x=abc", f"x={first.upper()}", f"={first}", f"x={first},x={second}", "x"):
        with pytest.raises(ValueError, match="is not <file>=<64 lowercase hex digits>"):
            stage.parse_digests(bad)
