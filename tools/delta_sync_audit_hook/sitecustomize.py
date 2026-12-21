"""Import hook for the offline on-machine delta-sync audit.

Activated by ``AUDIT_DIR`` / ``AUDIT_FULL_DIR`` / ``AUDIT_VERSIONS`` in the
process environment.  It installs lazy wrappers (via a ``sys.meta_path``
finder so import order does not matter):

* ``coda.backends.sglang.direct_write.apply_stream``: after a delta round
  whose ``target_version`` is in ``AUDIT_VERSIONS``, dump the model's
  parameter/buffer bytes to ``$AUDIT_DIR/delta/v<ver>/tp<tp>_pid<pid>/``.
* ``sglang.srt.model_executor.model_runner.ModelRunner.load_model``: after the
  initial full load, dump to ``$AUDIT_FULL_DIR/tp<tp>_pid<pid>/`` if set.
* logs the resolved origin of the first ``coda.*`` submodule imported in the
  process, so worker logs prove which checkout is in use (``coda`` itself is
  a namespace package without ``__file__``).

Dumps use ``tools/delta_sync_audit.py`` (raw bytes + manifest.json), bytewise
comparable with ``tools/delta_sync_audit.py compare``.  Its location comes from
``AUDIT_TOOL`` (absolute path) when set, else from two levels up this file.
"""

from __future__ import annotations

import os
import sys
import traceback
from importlib.machinery import PathFinder

_AUDIT_MODULE = None


def _log(message: str) -> None:
    print(f"[delta_sync_audit_hook] {message}", file=sys.stderr, flush=True)


def _audit_module():
    global _AUDIT_MODULE
    if _AUDIT_MODULE is not None:
        return _AUDIT_MODULE
    import importlib.util

    tool = os.environ.get("AUDIT_TOOL")
    if tool:
        candidate = tool
    else:
        candidate = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "delta_sync_audit.py",
        )
    spec = importlib.util.spec_from_file_location("_delta_sync_audit", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _AUDIT_MODULE = module
    return module


def _audit_versions() -> set[int]:
    raw = os.environ.get("AUDIT_VERSIONS", "").strip()
    if not raw:
        return set()
    return {int(part.strip()) for part in raw.split(",") if part.strip()}


def _parallel_RT():
    """Return (tp_rank, pid); raise on any failure (caller logs and skips dump)."""
    tp = None
    for importer in (
        lambda: __import__(
            "sglang.srt.runtime_context", fromlist=["get_parallel"]
        ).get_parallel(),
        lambda: __import__(
            "sglang.srt.runtime_context", fromlist=["get_parallel"]
        )._PARALLEL,
    ):
        try:
            parallel = importer()
            tp = int(getattr(parallel, "tp_rank"))
            break
        except Exception:
            continue
    if tp is None:
        raise RuntimeError("cannot resolve sglang tp_rank")
    return tp, os.getpid()


def _wrap_apply_stream(dw) -> None:
    if getattr(dw.apply_stream, "_audit_wrapped", False):
        return
    original = dw.apply_stream

    def wrapped_apply_stream(model, frames, recording, *args, **kwargs):
        result = original(model, frames, recording, *args, **kwargs)
        try:
            control = kwargs.get("control")
            if control is None and args:
                control = args[0]
            target = getattr(control, "target_version", None)
            audit_dir = os.environ.get("AUDIT_DIR")
            if target is not None and int(target) in _audit_versions() and audit_dir:
                tp, pid = _parallel_RT()
                out = os.path.join(
                    audit_dir, "delta", f"v{int(target)}", f"tp{tp}_pid{pid}"
                )
                _audit_module().dump_model(model, out)
                _log(f"dumped delta v{target} tp={tp} pid={pid} -> {out}")
        except Exception:
            _log("delta dump failed:\n" + traceback.format_exc())
        return result

    wrapped_apply_stream._audit_wrapped = True
    dw.apply_stream = wrapped_apply_stream


def _wrap_load_model(mr) -> None:
    if getattr(mr.ModelRunner.load_model, "_audit_wrapped", False):
        return
    original = mr.ModelRunner.load_model

    def wrapped_load_model(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        try:
            full_dir = os.environ.get("AUDIT_FULL_DIR")
            if full_dir:
                tp, pid = _parallel_RT()
                out = os.path.join(full_dir, f"tp{tp}_pid{pid}")
                _audit_module().dump_model(self.model, out)
                _log(f"dumped full tp={tp} pid={pid} -> {out}")
        except Exception:
            _log("full dump failed:\n" + traceback.format_exc())
        return result

    wrapped_load_model._audit_wrapped = True
    mr.ModelRunner.load_model = wrapped_load_model


_POST_HOOKS = {
    "coda.backends.sglang.direct_write": _wrap_apply_stream,
    "sglang.srt.model_executor.model_runner": _wrap_load_model,
}
_HANDLED: set[str] = set()
_LOGGED_ORIGIN = False


def _maybe_wrap(fullname: str) -> None:
    if fullname in _HANDLED:
        return
    _HANDLED.add(fullname)
    try:
        hook = _POST_HOOKS[fullname]
        module = sys.modules.get(fullname)
        if module is not None:
            hook(module)
    except Exception:
        _log(f"post-import hook for {fullname} failed:\n" + traceback.format_exc())


class _AuditFinder:
    """Wrap PathFinder for the few modules whose attributes are patched."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        global _LOGGED_ORIGIN
        want_wrap = fullname in _POST_HOOKS and fullname not in _HANDLED
        if not want_wrap and not (fullname.startswith("coda.") and not _LOGGED_ORIGIN):
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None:
            return spec
        if fullname.startswith("coda.") and not _LOGGED_ORIGIN and spec.origin:
            _LOGGED_ORIGIN = True
            _log(f"coda origin={spec.origin}")
        if not want_wrap or spec.loader is None:
            return spec
        loader = spec.loader

        class _Loader:
            def create_module(self, spec):
                return loader.create_module(spec)

            def exec_module(self, module):
                loader.exec_module(module)
                _maybe_wrap(fullname)

        spec.loader = _Loader()
        return spec


def _install() -> None:
    if not (os.environ.get("AUDIT_DIR") or os.environ.get("AUDIT_FULL_DIR")):
        _POST_HOOKS.pop("coda.backends.sglang.direct_write", None)
        _POST_HOOKS.pop("sglang.srt.model_executor.model_runner", None)
    if not any(f is _AuditFinder for f in sys.meta_path):
        sys.meta_path.insert(0, _AuditFinder)


_install()
