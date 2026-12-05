"""Check when a training call freezes and unfreezes Python's garbage collector.

The runner's gc module is replaced by a recorder, so no test freezes the pytest
process. Inside _checkpoint_memory_scope with nothing frozen at entry, the
first block cleanup that collects (_Run._collect_checkpoint_garbage) collects
and then freezes, once; later cleanups only collect; a cleanup with nothing
pending neither collects nor freezes. At exit, normal or failed, the scope
unfreezes and then collects, and the failure still propagates. When the caller
had frozen objects before entry, the scope never freezes or unfreezes, so the
caller's objects stay frozen, even when code inside the scope freezes once more.
Reached outside a scope, a cleanup never freezes.
"""

import pytest

from marl_battlegrounds.training import runner


class _Recorder:
    def __init__(self, frozen: int = 0) -> None:
        self.calls: list[str] = []
        self.frozen = frozen

    def collect(self) -> int:
        self.calls.append("collect")
        return 0

    def freeze(self) -> None:
        self.calls.append("freeze")
        self.frozen += 1000

    def unfreeze(self) -> None:
        self.calls.append("unfreeze")
        self.frozen = 0

    def get_freeze_count(self) -> int:
        return self.frozen


def _run(pending: bool = True) -> runner._Run:  # pyright: ignore[reportPrivateUsage]
    run = object.__new__(runner._Run)  # pyright: ignore[reportPrivateUsage]
    run._checkpoint_cleanup_pending = pending  # pyright: ignore[reportPrivateUsage]
    run.host = {"save_seconds": 0.0}
    return run


def _cleanup(run: runner._Run, pending: bool = True) -> None:  # pyright: ignore[reportPrivateUsage]
    run._checkpoint_cleanup_pending = pending  # pyright: ignore[reportPrivateUsage]
    run._collect_checkpoint_garbage()  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    fake = _Recorder()
    monkeypatch.setattr(runner, "gc", fake)
    return fake


def test_the_first_cleanup_collects_then_freezes_once_and_exit_unfreezes_then_collects(
    recorder: _Recorder,
) -> None:
    run = _run()
    with runner._checkpoint_memory_scope():  # pyright: ignore[reportPrivateUsage]
        _cleanup(run, pending=False)
        assert recorder.calls == ["collect"]
        _cleanup(run)
        _cleanup(run)
    assert recorder.calls == [
        "collect",  # scope entry
        "collect",
        "freeze",
        "collect",
        "unfreeze",
        "collect",
    ]
    assert recorder.frozen == 0


def test_a_failure_inside_the_scope_still_unfreezes_then_collects(
    recorder: _Recorder,
) -> None:
    run = _run()
    with (
        pytest.raises(RuntimeError, match="planted"),
        runner._checkpoint_memory_scope(),  # pyright: ignore[reportPrivateUsage]
    ):
        _cleanup(run)
        raise RuntimeError("planted")
    assert recorder.calls == ["collect", "collect", "freeze", "unfreeze", "collect"]
    assert recorder.frozen == 0


def test_a_callers_frozen_objects_stay_frozen_and_the_scope_never_freezes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Recorder(frozen=7)
    monkeypatch.setattr(runner, "gc", fake)
    run = _run()
    with runner._checkpoint_memory_scope():  # pyright: ignore[reportPrivateUsage]
        _cleanup(run)
        _cleanup(run)
    assert fake.calls == ["collect", "collect", "collect", "collect"]
    assert fake.frozen == 7


def test_a_freeze_inside_the_scope_does_not_unfreeze_the_callers_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Recorder(frozen=7)
    monkeypatch.setattr(runner, "gc", fake)
    with runner._checkpoint_memory_scope():  # pyright: ignore[reportPrivateUsage]
        fake.freeze()  # a callback or library freezing during training
    assert "unfreeze" not in fake.calls
    assert fake.frozen == 1007


def test_a_cleanup_outside_a_scope_never_freezes(recorder: _Recorder) -> None:
    run = _run()
    _cleanup(run)
    _cleanup(run)
    assert recorder.calls == ["collect", "collect"]
    assert recorder.frozen == 0
