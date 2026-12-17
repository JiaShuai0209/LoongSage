"""Engine update_weights_from_channel result checks (stubbed SGLang/Ray)."""

from __future__ import annotations

import sys
import types

import pytest


_ORIGINAL: dict[str, object] = {}
SglangEngine = None


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def setup_module(module):
    global SglangEngine
    for name in [
        "requests",
        "omegaconf",
        "ray",
        "sglang",
        "sglang.srt",
        "sglang.srt.server_args",
        "sglang.srt.utils",
        "sglang.srt.utils.auth",
        "coda.backends.sglang.engine",
    ]:
        _ORIGINAL[name] = sys.modules.get(name)
    _stub("requests", exceptions=types.SimpleNamespace(HTTPError=Exception))
    _stub("omegaconf", DictConfig=object, ListConfig=object, OmegaConf=object)
    _stub("ray")
    _stub("sglang")
    _stub("sglang.srt")
    _stub("sglang.srt.server_args", ServerArgs=lambda **kwargs: types.SimpleNamespace(**kwargs))
    _stub("sglang.srt.utils", kill_process_tree=lambda pid: None)
    _stub("sglang.srt.utils.auth", admin_auth_headers=lambda: {})
    from coda.backends.sglang import engine as engine_mod

    SglangEngine = engine_mod.SglangEngine


def teardown_module(module):
    for name, original in _ORIGINAL.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def _engine(responses):
    engine = SglangEngine.__new__(SglangEngine)
    engine.node_rank = 0
    engine.tp_size = 1
    engine._cache_flushed = True
    calls = []

    def make_request(endpoint, payload=None, timeout=None):
        calls.append(endpoint)
        action = responses[endpoint]
        if isinstance(action, BaseException):
            raise action
        return action

    engine._make_request = make_request
    return engine, calls


def _meta():
    return {
        "world_size": 2,
        "train_world_size": 1,
        "engine_id": 0,
        "rank_base": 0,
        "attempt_id": 4,
        "target_version": 9,
        "weight_version": "9",
        "delta_enabled": True,
    }


def test_engine_returns_structured_success_after_update_and_end():
    engine, calls = _engine(
        {
            "begin_weight_update": {"success": True, "message": "Success"},
            "update_weights_from_tensor": {"success": True, "message": "Success"},
            "end_weight_update": {"success": True, "message": "Success"},
        }
    )
    result = engine.update_weights_from_channel(_meta())
    assert calls == [
        "begin_weight_update",
        "update_weights_from_tensor",
        "end_weight_update",
    ]
    assert result["success"] is True
    assert result["update_success"] is True
    assert result["end_success"] is True
    assert result["attempt_id"] == 4
    assert result["target_version"] == 9
    assert result["engine_id"] == 0
    assert result["rank_base"] == 0
    assert isinstance(result["recv_apply_seconds"], float)
    assert result["recv_apply_seconds"] >= 0.0


@pytest.mark.parametrize(
    "update_response,end_response,update_ok,end_ok",
    [
        ({"success": False, "message": "bad update"}, {"success": True, "message": "ok"}, False, True),
        ({"success": True, "message": "ok"}, {"success": False, "message": "bad end"}, True, False),
    ],
)
def test_engine_reports_failure_when_either_response_fails(
    update_response, end_response, update_ok, end_ok
):
    engine, _calls = _engine(
        {
            "begin_weight_update": {"success": True, "message": "Success"},
            "update_weights_from_tensor": update_response,
            "end_weight_update": end_response,
        }
    )
    result = engine.update_weights_from_channel(_meta())
    assert result["update_success"] is update_ok
    assert result["end_success"] is end_ok
    assert result["success"] is False
    assert result["message"]


def test_engine_end_weight_update_exception_is_not_swallowed():
    engine, calls = _engine(
        {
            "begin_weight_update": {"success": True, "message": "Success"},
            "update_weights_from_tensor": {"success": True, "message": "Success"},
            "end_weight_update": RuntimeError("end exploded"),
        }
    )
    with pytest.raises(RuntimeError, match="end exploded"):
        engine.update_weights_from_channel(_meta())
    assert calls == [
        "begin_weight_update",
        "update_weights_from_tensor",
        "end_weight_update",
    ]


def test_engine_update_exception_returns_failure_after_end():
    engine, calls = _engine(
        {
            "begin_weight_update": {"success": True, "message": "Success"},
            "update_weights_from_tensor": ConnectionError("lost"),
            "end_weight_update": {"success": True, "message": "Success"},
        }
    )
    result = engine.update_weights_from_channel(_meta())
    assert calls[-1] == "end_weight_update"
    assert result["success"] is False
    assert result["update_success"] is False
    assert "lost" in result["update_message"]
