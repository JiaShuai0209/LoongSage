"""Strict engine termination tests (MC-G-03): actor and process must be proven dead."""

from __future__ import annotations

import sys
import threading
import types
from types import SimpleNamespace

import pytest

_ORIGINAL: dict[str, object] = {}
rg = None


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def setup_module(module):
    global rg
    for name in [
        "ray",
        "requests",
        "omegaconf",
        "coda.backends.sglang.engine",
        "coda.backends.replica_group",
    ]:
        _ORIGINAL[name] = sys.modules.get(name)

    class RayError(Exception):
        pass

    class RayActorError(RayError):
        pass

    class RayTaskError(RayError):
        pass

    class GetTimeoutError(RayError):
        pass

    _stub(
        "ray",
        exceptions=SimpleNamespace(
            RayError=RayError,
            RayActorError=RayActorError,
            RayTaskError=RayTaskError,
            GetTimeoutError=GetTimeoutError,
        ),
    )
    _stub("requests", post=None)
    _stub("omegaconf", DictConfig=object)
    _stub("coda.backends.sglang.engine", SglangEngine=object)
    import importlib

    # Ensure the package attribute is not bound to a stale real module.
    sys.modules.pop("coda.backends.replica_group", None)
    rg = importlib.import_module("coda.backends.replica_group")


def teardown_module(module):
    for name, original in _ORIGINAL.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


class _Remote:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *args, **kwargs):
        return self.fn


class _FakeEngine:
    def __init__(self, *, process_exited=True, actor_alive_after_kill=False):
        self.alive = True
        self.killed = False
        self.kill_error = None
        self.process_exited = process_exited
        self.actor_alive_after_kill = actor_alive_after_kill
        self.shutdown = _Remote(lambda: None)
        self.confirm_shutdown = _Remote(lambda: self.process_exited)
        self.health_generate = _Remote(self._health)

    def _health(self):
        if self.alive:
            raise rg.ray.exceptions.RayTaskError("HTTP 503 from live actor")
        raise rg.ray.exceptions.RayActorError("actor gone")


class _FakeRay:
    def __init__(self):
        self.exceptions = sys.modules["ray"].exceptions

    def get(self, ref, timeout=None):
        if callable(ref):
            return ref()
        return ref

    def kill(self, engine):
        if engine.kill_error is not None:
            raise engine.kill_error
        engine.killed = True
        if engine.actor_alive_after_kill:
            engine.alive = True
        elif engine.process_exited:
            engine.alive = False


def _make_group(engines, *, monkeypatch_ray=None):
    group = object.__new__(rg.ReplicaGroup)
    group.config = SimpleNamespace(
        rollout=SimpleNamespace(num_gpus_per_node=1),
        agentflow=SimpleNamespace(router=SimpleNamespace(ip="127.0.0.1", port=1)),
    )
    group.replica_config = SimpleNamespace(num_gpus_per_replica=1)
    group.all_engines = list(engines)
    group.worker_urls = [None] * len(engines)
    group.lock = threading.Lock()
    group._confirmed_exited_slots = set()
    fake_ray = monkeypatch_ray or _FakeRay()
    rg.ray = fake_ray
    return group, fake_ray


def test_confirm_actor_exited_does_not_treat_live_task_error_as_dead():
    fake_ray = _FakeRay()
    rg.ray = fake_ray
    engine = _FakeEngine()
    engine.alive = True
    assert rg._confirm_actor_exited(engine, timeout=0.01) is False
    engine.alive = False
    assert rg._confirm_actor_exited(engine, timeout=0.5) is True


def test_terminate_engine_live_actor_http_task_error_does_not_clear_or_rebuild():
    engine = _FakeEngine(process_exited=True, actor_alive_after_kill=True)
    group, fake_ray = _make_group([engine])
    with pytest.raises(RuntimeError, match="actor exit not confirmed"):
        group.terminate_engine(
            0,
            confirm_fn=lambda actor: rg._confirm_actor_exited(actor, timeout=0.01),
        )
    assert group.all_engines[0] is engine
    assert not group.confirm_engine_exited(0)
    assert engine.killed is True


def test_terminate_engine_process_still_alive_blocks_kill_and_clear():
    engine = _FakeEngine(process_exited=False)
    group, fake_ray = _make_group([engine])
    with pytest.raises(RuntimeError, match="server process still alive"):
        group.terminate_engine(0)
    assert group.all_engines[0] is engine
    assert engine.killed is False
    assert not group.confirm_engine_exited(0)


def test_terminate_engine_rejects_slot_precleared_by_unconfirmed_path():
    group, fake_ray = _make_group([None])
    with pytest.raises(RuntimeError, match="already empty without an exit confirmation"):
        group.terminate_engine(0)
    assert not group.confirm_engine_exited(0)

    # Strict path succeeds only with process exit + actor death, then marks confirmed.
    engine = _FakeEngine(process_exited=True)
    group, fake_ray = _make_group([engine])
    group.terminate_engine(0)
    assert group.all_engines[0] is None
    assert group.confirm_engine_exited(0) is True
