"""Default RL Trainer loop tests under stubs (no ray/omegaconf/megatron)."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import types
from types import SimpleNamespace

import pytest

_ORIGINAL: dict[str, object] = {}
trainer_mod = None


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class _TimeMarkerAcc:
    def __init__(self, step=0):
        self.step = step

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __call__(self, name):
        return contextlib.nullcontext()

    def inverse_timer(self, name):
        return contextlib.nullcontext()

    def elapsed(self, name):
        return 0.0


@contextlib.contextmanager
def _time_marker(name, step):
    yield


def setup_module(module):
    global trainer_mod
    names = [
        "ray",
        "hydra",
        "omegaconf",
        "coda.controller.rollout_sampler",
        "coda.resource_scheduler",
        "coda.data_factory.data_source",
        "coda.agentflow.agent_flow",
        "coda.agentflow.trajectory_store",
        "coda.data_factory.data_processor",
        "coda.controller.train_manager",
        "coda.controller.rollout_manager",
        "coda.controller.teacher_manager",
        "coda.controller.sft_sampler",
        "coda.utils.tracking",
        "coda.controller.trainer",
    ]
    for name in names:
        _ORIGINAL[name] = sys.modules.get(name)
    _stub("ray", get=lambda refs: refs, wait=lambda *a, **k: ([], []), init=lambda **k: None, is_initialized=lambda: True)
    _stub("hydra", main=lambda **kwargs: (lambda fn: fn))
    _stub("omegaconf", DictConfig=object, OmegaConf=object)
    _stub("coda.controller.rollout_sampler", RolloutSampler=object)
    _stub("coda.resource_scheduler", ResourceScheduler=object)
    _stub("coda.data_factory.data_source", RolloutDataSourceWithBuffer=object)
    _stub("coda.agentflow.agent_flow", AgentFlow=object)
    _stub("coda.agentflow.trajectory_store", TrajectoryGroup=object)
    _stub(
        "coda.data_factory.data_processor",
        split_traj_group_by_dp=lambda *a, **k: [],
        put_dp_shards_to_ray=lambda *a, **k: [],
    )
    _stub("coda.controller.train_manager", TrainManager=object)
    _stub("coda.controller.rollout_manager", RolloutManager=object)
    _stub("coda.controller.teacher_manager", TeacherManager=object)
    _stub("coda.controller.sft_sampler", SFTSampler=object, validate_config=lambda cfg: None)
    _stub(
        "coda.utils.tracking",
        configure_tracking=lambda cfg: None,
        time_marker=_time_marker,
        TimeMarkerAcc=_TimeMarkerAcc,
        track=lambda data, step: None,
    )
    for name in ("coda.controller.rollout_sampler", "coda.controller.trainer"):
        sys.modules.pop(name, None)
    # Reinstall stubs after popping trainer only.
    _stub("coda.controller.rollout_sampler", RolloutSampler=object)
    import importlib

    trainer_mod = importlib.import_module("coda.controller.trainer")


def teardown_module(module):
    for name, original in _ORIGINAL.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


class _Sampler:
    def __init__(self):
        self.steps = []
        self.step = 0
        self.paused = 0
        self.resumed = 0
        self.stopped = 0
        self.rollout_loop_started = 0

    async def __call__(self, step):
        self.steps.append(step)
        return []

    async def rollout_loop(self):
        self.rollout_loop_started += 1

    def pause(self):
        self.paused += 1

    def resume(self):
        self.resumed += 1

    def stop(self):
        self.stopped += 1


class _TrainManager:
    def __init__(self):
        self.trained = []

    def async_train(self, step, refs):
        self.trained.append(step)
        return []


class _RolloutManager:
    def __init__(self):
        self.health_pause = 0
        self.health_resume = 0

    def _health_monitoring_pause(self):
        self.health_pause += 1

    def health_monitoring_resume(self):
        self.health_resume += 1

    def offload_kv(self):
        pass

    def onload_kv(self):
        pass


def _make_trainer(total_steps, *, sync_impl, fully_async=False):
    trainer = object.__new__(trainer_mod.Trainer)
    trainer.config = SimpleNamespace(total_steps=total_steps)
    trainer.is_fully_async = fully_async
    trainer.is_colocated = False
    trainer.teacher_manager = None
    trainer.rollout_sampler = _Sampler()
    trainer.train_manager = _TrainManager()
    trainer.rollout_manager = _RolloutManager()
    trainer.resume_datasource = lambda: 0
    saves = []
    finalized = []
    processed = []
    trainer.save_ckpt = lambda step: saves.append(step)
    trainer._finalize_training = lambda: finalized.append(True)
    trainer._process_traj_for_train = lambda groups, mode, step, current_weight_version: (
        processed.append((step, current_weight_version)) or []
    )
    trainer._sync_weights_to_version = sync_impl
    return trainer, saves, finalized, processed


def test_default_train_loop_initial_sync_after_train_sync_and_no_last_step_sync():
    syncs = []

    def sync_impl(target, step=None):
        syncs.append((target, step))
        return target

    trainer, saves, finalized, processed = _make_trainer(3, sync_impl=sync_impl)
    asyncio.run(trainer.train_loop())
    assert syncs == [(1, 0), (2, 1), (3, 2)]
    assert trainer.train_manager.trained == [1, 2, 3]
    assert saves == [1, 2, 3]
    assert trainer.rollout_sampler.steps == [1, 2, 3]
    assert finalized == [True]


def test_default_train_loop_failure_stops_before_next_round():
    syncs = []

    def sync_impl(target, step=None):
        syncs.append((target, step))
        if target == 2:
            raise trainer_mod.__dict__.get("WeightSyncFailStop", RuntimeError)("stop")
        return target

    source_func = trainer_mod.Trainer._execute_weight_sync_recovery
    fail_stop = source_func.__globals__.get("WeightSyncFailStop", RuntimeError)

    def sync_fail(target, step=None):
        syncs.append((target, step))
        if target == 2:
            raise fail_stop("simulated failure")
        return target

    trainer, saves, finalized, processed = _make_trainer(3, sync_impl=sync_fail)
    with pytest.raises(Exception, match="simulated failure"):
        asyncio.run(trainer.train_loop())
    assert syncs == [(1, 0), (2, 1)]
    assert trainer.train_manager.trained == [1]
    assert saves == [1]
    assert finalized == []
    assert trainer.rollout_sampler.steps == [1]


def test_fully_async_train_loop_is_callable_and_last_step_does_not_sync():
    syncs = []

    def sync_impl(target, step=None):
        syncs.append((target, step))
        return target

    trainer, saves, finalized, processed = _make_trainer(
        2, sync_impl=sync_impl, fully_async=True
    )
    asyncio.run(trainer.train_loop())
    assert syncs == [(1, 0), (2, 1)]
    assert trainer.train_manager.trained == [1, 2]
    assert saves == [1, 2]
    assert trainer.rollout_sampler.paused == 2
    assert trainer.rollout_sampler.resumed == 1
    assert trainer.rollout_sampler.stopped == 1
    assert trainer.rollout_sampler.rollout_loop_started == 1
    assert finalized == [True]
