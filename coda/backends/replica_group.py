"""Replica group."""

import logging
import threading
import time
 
import ray
import requests
from typing import Any
from omegaconf import DictConfig
 
from coda.backends.sglang.engine import SglangEngine
 
logger = logging.getLogger(__name__)

# Port scan start per worker type. A probe only checks that a port is free *now*,
# so prefill and decode starting on the same node need disjoint ranges. All bases
# stay below the kernel ephemeral range: SGLang later binds port+5.. too, and an
# outbound connection could be handed one of those first.
_BASE_PORT_BY_WORKER_TYPE = {
    "regular": 2000,
    "prefill": 4000,
    "decode": 6000,
}


def _confirm_actor_exited(actor, timeout: float = 10.0) -> bool:
    """Return True only on explicit RayActorError proof that the actor is dead.

    A live actor may raise a RayTaskError (e.g. health_generate HTTP failure),
    and timeouts/unreachable errors are not proof of exit: those keep polling
    until the deadline and then return False (fail closed).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            ray.get(actor.health_generate.remote(timeout=0.5), timeout=1.0)
        except ray.exceptions.RayActorError:
            return True
        except (ray.exceptions.RayError, TimeoutError, OSError, RuntimeError):
            pass
        time.sleep(0.2)
    return False


class ReplicaGroup:
    """A replica group of homogeneous rollout engines with the same configuration.

    All engines in a replica group share the same num_gpus_per_replica / scheduler.
    A RolloutManager may contain multiple ReplicaGroups (e.g. prefill vs decode
    in PD disaggregation).
    """
 
    def __init__(self, config: DictConfig, replica_config: DictConfig, scheduler: Any, num_engines: int,
                  worker_type: str = "regular", rank_offset: int = 0):
        self.config = config
        self.replica_config = replica_config
        self.scheduler = scheduler
        self.worker_type = worker_type
        self.rank_offset = rank_offset

        self.num_new_engines = 0
        self.all_engines = num_engines * [None]
        # Bundle index (into scheduler.reorder_bundle_list) each engine slot was placed on.
        # Recorded on first allocation so a recovered engine lands back on the same GPUs.
        self.engine_bundle_indices: list[int | None] = num_engines * [None]
        # Worker URL each engine slot registered with the router (None for non-leader nodes).
        # kill_engine uses it to remove the worker from the router without asking the actor.
        self.worker_urls: list[str | None] = num_engines * [None]
        # Serializes kill_engine (health monitor thread) with recovery (trainer thread): recovery
        # never sees a half-killed engine, nor rebuilds on GPUs an old engine still holds.
        self.lock = threading.Lock()
        # Slots cleared by the strict terminate_engine path after explicit
        # actor-death + server-process-exit confirmation.
        self._confirmed_exited_slots: set[int] = set()
 
    @property
    def _nodes_per_engine(self):
        """Calculate the number of nodes per engine.
 
        Returns:
            int: Number of nodes required per engine.
        """
        return max(1, self.replica_config.num_gpus_per_replica // self.config.rollout.num_gpus_per_node)
 
    @property
    def engines(self):
        """Node-0 engines only (for multi-node serving)."""
        return self.all_engines[:: self._nodes_per_engine]
 
    def start_engines(
        self,
        recover: bool = False,
    ) -> tuple[list[tuple[int, Any]], list]:
        """Create Ray actors for the empty slots, allocate ports, and fire ``engine.init()`` without waiting.

        The new actors are not written into ``all_engines``: the health monitor must not see an
        engine before its ``init()`` has returned. The caller ``ray.get()``s the init handles and
        then calls ``publish_engines``.

        Returns:
            ``(new_engines, init_handles)``: ``new_engines`` is a list of ``(slot, actor)``.
        """

        num_gpu_per_engine = min(self.replica_config.num_gpus_per_replica, self.config.rollout.num_gpus_per_node)

        assert self.config.rollout.backend == "sglang"

        env_vars = SglangEngine.runtime_env_vars()
        env_vars.update(dict(self.config.rollout.env_vars))
        rollout_worker_cls = ray.remote(runtime_env={"env_vars": env_vars})(SglangEngine)
 
        rollout_engines = []
        for i in range(len(self.all_engines)):
            if self.all_engines[i] is not None:
                continue
 
            global_rank = self.rank_offset + i

            # When recovering, reuse the bundle this slot was originally placed on so the
            # engine comes back on the same GPUs; otherwise take the next bundles from the
            # scheduler cursor (which already accounts for train/teacher allocations).
            pinned_bundle_index = -1
            if recover and self.engine_bundle_indices[i] is not None:
                pinned_bundle_index = self.engine_bundle_indices[i]

            rollout_actor_cls, bundle_index = self.scheduler.schedule(
                rollout_worker_cls, num_gpu_per_engine, bundle_index=pinned_bundle_index
            )
            self.engine_bundle_indices[i] = bundle_index

            # sglang needs the physical GPU id of the bundle the engine actually landed on.
            base_gpu_id = self.scheduler.reorder_bundle_list[bundle_index]["gpu_id"]

            rollout_engine = rollout_actor_cls.remote(
                self.config,
                rank=global_rank,
                worker_type=self.worker_type,
                base_gpu_id=base_gpu_id,
                engine_args=self.replica_config.sglang_args,
                num_gpus_per_replica=self.replica_config.num_gpus_per_replica,
            )
 
            rollout_engines.append((global_rank, rollout_engine))

        new_engines = [(rank - self.rank_offset, engine) for rank, engine in rollout_engines]
        if not rollout_engines:
            return new_engines, []

        addr_and_ports = _allocate_rollout_engine_addr_and_ports(
            rollout_engines=rollout_engines,
            num_gpus_per_node=self.config.rollout.num_gpus_per_node,
            num_gpus_per_replica=self.replica_config.num_gpus_per_replica,
            worker_type=self.worker_type,
            rank_offset=self.rank_offset,
            base_port=_BASE_PORT_BY_WORKER_TYPE[self.worker_type],
        )
 
        init_handles = [
            engine.init.remote(
                **(addr_and_ports[rank]),
                router_ip=self.config.agentflow.router.ip,
                router_port=self.config.agentflow.router.port,
            )
            for rank, engine in rollout_engines
        ]
        return new_engines, init_handles

    def publish_engines(self, new_engines: list[tuple[int, Any]], worker_urls: list[str | None]) -> None:
        """Write engines returned by ``start_engines`` into their slots, after their init() returned.

        Args:
            new_engines: ``(slot, actor)`` pairs returned by ``start_engines``.
            worker_urls: The init() results for ``new_engines``, in the same order.
        """
        for (slot, engine), worker_url in zip(new_engines, worker_urls, strict=True):
            self.all_engines[slot] = engine
            self.worker_urls[slot] = worker_url
            self._confirmed_exited_slots.discard(slot)
        self.num_new_engines = len(new_engines)

    def _remove_worker_from_router(self, worker_url: str, timeout: float = 30.0) -> None:
        """Ask the router to stop routing to ``worker_url``. Failures are logged, not raised."""
        router = self.config.agentflow.router
        try:
            response = requests.post(
                f"http://{router.ip}:{router.port}/remove_worker",
                json={"worker_url": worker_url},
                timeout=timeout,
            )
            if response.status_code == 404:
                logger.info(f"Worker {worker_url} already removed from router (404).")
            else:
                response.raise_for_status()
                logger.info(f"Removed worker {worker_url} from router")
        except Exception as e:
            logger.warning(f"Failed to remove worker {worker_url} from router (e: {e})")

    def kill_engine(self, rollout_engine_id: int, shutdown_timeout: float = 180.0):
        """Strict engine termination (same fail-closed path as Controller recovery)."""
        return self.terminate_engine(rollout_engine_id, shutdown_timeout)

    def terminate_engine(
        self,
        rollout_engine_id: int,
        shutdown_timeout: float = 180.0,
        *,
        confirm_fn=None,
        process_confirm_fn=None,
    ) -> None:
        """Kill an engine fail-closed and confirm actor death and process exit.

        Requires: shutdown request succeeds, the SGLang server process is
        confirmed exited, ray.kill succeeds, and the actor is confirmed dead
        (RayActorError).  A slot already cleared without going through this
        confirmation is rejected rather than treated as exited.
        """
        slots = range(
            rollout_engine_id * self._nodes_per_engine,
            (rollout_engine_id + 1) * self._nodes_per_engine,
        )
        confirm = confirm_fn or _confirm_actor_exited
        with self.lock:
            errors: list[str] = []
            for i in slots:
                if self.worker_urls[i] is not None:
                    self._remove_worker_from_router(self.worker_urls[i])
            for i in slots:
                engine = self.all_engines[i]
                if engine is None:
                    if i in self._confirmed_exited_slots:
                        continue
                    errors.append(
                        f"slot {i}: already empty without an exit confirmation"
                    )
                    continue
                try:
                    ray.get(engine.shutdown.remote(), timeout=shutdown_timeout)
                except ray.exceptions.RayError as exc:
                    errors.append(
                        f"slot {i}: shutdown failed: {type(exc).__name__}: {exc}"
                    )
                    continue
                try:
                    if process_confirm_fn is not None:
                        process_exited = bool(process_confirm_fn(engine))
                    else:
                        process_exited = bool(
                            ray.get(engine.confirm_shutdown.remote(), timeout=10.0)
                        )
                except (ray.exceptions.RayError, TimeoutError, OSError) as exc:
                    errors.append(
                        f"slot {i}: process exit confirmation failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
                if not process_exited:
                    errors.append(f"slot {i}: server process still alive after shutdown")
                    continue
                try:
                    ray.kill(engine)
                except ray.exceptions.RayError as exc:
                    errors.append(
                        f"slot {i}: ray.kill failed: {type(exc).__name__}: {exc}"
                    )
                    continue
                if not confirm(engine):
                    errors.append(f"slot {i}: actor exit not confirmed")
                    continue
                self.all_engines[i] = None
                self.worker_urls[i] = None
                self._confirmed_exited_slots.add(i)
            if errors:
                raise RuntimeError(
                    f"engine {rollout_engine_id} kill not confirmed: {errors}"
                )

    def confirm_engine_exited(self, rollout_engine_id: int) -> bool:
        slots = range(
            rollout_engine_id * self._nodes_per_engine,
            (rollout_engine_id + 1) * self._nodes_per_engine,
        )
        return all(
            self.all_engines[i] is None
            and i in self._confirmed_exited_slots
            for i in slots
        )

    def offload(self, tags: list[str] | None = None):
        """Fire release_memory_occupation on all engines (non-blocking).

        Returns a list of Ray ObjectRefs.
        """
        return [
            engine.release_memory_occupation.remote(tags=tags)
            for engine in self.engines
            if engine is not None
        ]

    def onload(self, tags: list[str] | None = None):
        """Fire resume_memory_occupation on all engines (non-blocking).
 
        Returns a list of Ray ObjectRefs.
        """
        return [engine.resume_memory_occupation.remote(tags=tags) for engine in self.engines if engine is not None]

 
def _allocate_rollout_engine_addr_and_ports(
    rollout_engines,
    num_gpus_per_node,
    num_gpus_per_replica,
    worker_type="regular",
    rank_offset=0,
    base_port=2000,
):
    """Allocate network addresses and ports for rollout engines.
 
    Args:
        rollout_engines: List of rollout engine tuples (rank, engine).
        num_gpus_per_node: Number of GPUs per node.
        num_gpus_per_replica: Number of GPUs per replica.
        worker_type: Worker type ("regular", "prefill", or "decode").
        rank_offset: Rank offset for this sglang engine.
        base_port: Base port number for allocation.
 
    Returns:
        dict: maps rank to a dict of address/ports
    """
    # Ports per engine, offset from ``port``: +0 server, +1 nccl, +2 prefill bootstrap, +3 dist_init.
    num_node_per_replica = max(1, num_gpus_per_replica // num_gpus_per_node)
    addr_and_ports: dict[int, dict] = {}
    # Probe ports on each engine's own node, keeping one scan cursor per host so
    # engines sharing a node get disjoint port blocks before any of them binds.
    next_port_by_host: dict[str, int] = {}
    for rank, engine in rollout_engines:
        # consecutive=0 returns the IP without scanning for a free port.
        host, _ = ray.get(engine.get_ip_port.remote(base_port, 0))
        _, port = ray.get(engine.get_ip_port.remote(next_port_by_host.get(host, base_port), 4))
        next_port_by_host[host] = port + 100
        # A multi-node replica's first rank hosts dist_init; the rest join it. The
        # head is always started too, since kill_engine tears down whole replicas.
        head_rank = rank - (rank - rank_offset) % num_node_per_replica
        entry = {
            "host": host,
            "port": port,
            "nccl_port": port + 1,
            "dist_init_addr": (
                f"{host}:{port + 3}" if head_rank == rank
                else addr_and_ports[head_rank]["dist_init_addr"]
            ),
        }
        if worker_type == "prefill":
            entry["disaggregation_bootstrap_port"] = port + 2
        addr_and_ports[rank] = entry
        logger.info("Ports for engine %d: %s", rank, entry)
    return addr_and_ports