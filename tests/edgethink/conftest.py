"""Fixtures and reporting for the Gemma EdgeThink tests.

Kept beside the tests so Halo's root ``tests/conftest.py`` stays untouched.
"""

from __future__ import annotations

import pytest

_METRICS: dict[str, float] = {}


@pytest.fixture
def record_metric():
    """Record a named number to be printed in the terminal summary."""

    def _record(name: str, value: float) -> None:
        _METRICS[name] = float(value)

    return _record


@pytest.fixture
def single_rank_mesh(tmp_path):
    """A one-rank CPU device mesh for real ``DTensor`` objects, or a skip where this torch build cannot form one."""
    dist = pytest.importorskip("torch.distributed")
    try:
        from torch.distributed.device_mesh import init_device_mesh

        if not dist.is_available() or dist.is_initialized():
            pytest.skip("torch.distributed unavailable or already initialized")
        dist.init_process_group(
            backend="gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1
        )
    except pytest.skip.Exception:
        raise
    except Exception as error:  # pragma: no cover - depends on the torch build
        pytest.skip(f"cannot form a single-rank process group: {error}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def pytest_terminal_summary(terminalreporter):
    if not _METRICS:
        return
    terminalreporter.section("numerical parity metrics")
    for name in sorted(_METRICS):
        terminalreporter.write_line(f"{name}: {_METRICS[name]:.6e}")
