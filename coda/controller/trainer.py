"""training entry """
import asyncio
import threading
import ray
import hydra
import os
import pickle
import logging
import signal
import sys
import time
import torch
from enum import Enum
from omegaconf import DictConfig, OmegaConf
from typing import Optional

from coda.controller.rollout_sampler import RolloutSampler
from coda.resource_scheduler import ResourceScheduler
from coda.data_factory.data_source import RolloutDataSourceWithBuffer
from coda.agentflow.agent_flow import AgentFlow
from coda.agentflow.trajectory_store import TrajectoryGroup
from coda.data_factory.data_processor import (
    split_traj_group_by_dp,
    put_dp_shards_to_ray,
)
from coda.controller.train_manager import TrainManager
from coda.controller.rollout_manager import RolloutManager
from coda.controller.teacher_manager import TeacherManager
from coda.controller.sft_sampler import SFTSampler, validate_config
from coda.controller.weight_sync_commit import (
    WeightSyncCommitStateMachine,
    WeightSyncSettings,
    build_weight_sync_channel_meta,
    collect_with_timeout,
)
from coda.delta_sync.config import parse_delta_sync_config
from coda.delta_sync.metrics import (
    format_weight_sync_log,
    merge_weight_sync_metrics,
)
from coda.delta_sync.table_adapter import resolve_global_weight_sync_mode
from coda.delta_sync.receiver_rules import merge_receiver_rules
from coda.delta_sync.reports import WeightSyncReport
from coda.delta_sync.types import FullSendReason
from coda.transfer_mesh import ChannelMeta, TransferMode
from coda.utils.checkpoint_utils import get_tracker_file, resolve_dist_ckpt_dir, should_save
from coda.utils.tracking import (
    TimeMarkerAcc,
    configure_tracking,
    set_run_tag,
    time_marker,
    track,
)
from coda.utils import logging_utils
from coda.utils import replica_utils
from coda.utils.multimodal_config import validate_multimodal_config

logger = logging.getLogger(__name__)


def _weight_sync_audit_run(config: DictConfig) -> bool:
    """Whether this run dumps audit snapshots (AUDIT_DIR/AUDIT_FULL_DIR)."""
    if os.environ.get("AUDIT_DIR") or os.environ.get("AUDIT_FULL_DIR"):
        return True
    for section in ("rollout", "trainer"):
        try:
            env_vars = config[section].get("env_vars") or {}
            if env_vars.get("AUDIT_DIR") or env_vars.get("AUDIT_FULL_DIR"):
                return True
        except Exception:
            continue
    return False


def normalize_data_sources(config: DictConfig) -> DictConfig:
    """Normalize config to ensure data_sources is a properly merged list.

    Each entry in data_sources inherits missing keys from data_source.
    """
    defaults = config.data_source

    merged = []
    for ds in config.data_sources:
        merged_ds = OmegaConf.merge(defaults, ds)
        merged.append(merged_ds)

    config.data_sources = merged
    logger.info("Normalized %d data source(s)", len(merged))
    return config


class Mode(str, Enum):
    """Training mode enum."""
    DEFAULT = "default"
    TRAIN_ONLY = "train-only"
    ROLLOUT_ONLY = "rollout-only"
    SFT = "sft"


class Trainer:
    """Main training orchestrator with multi-data-source support."""

    def __init__(self, config: DictConfig):
        self.config = config
        train_world_size = self.config.trainer.num_gpus_per_node * self.config.trainer.num_nodes
        # num_gpu_per_dp = tensor_model_parallel_size * pipeline_model_parallel_size * context_parallel_size
        # https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py
        num_gpu_per_dp = self.config.megatron.model.tensor_model_parallel_size * \
            self.config.megatron.model.pipeline_model_parallel_size * \
            self.config.megatron.model.context_parallel_size
        if num_gpu_per_dp == 0:
            raise ValueError(
                f"Invalid model parallelism config: product of "
                f"tensor_parallel({self.config.megatron.model.tensor_model_parallel_size}), "
                f"pipeline_parallel({self.config.megatron.model.pipeline_model_parallel_size}), "
                f"context_parallel({self.config.megatron.model.context_parallel_size}) must be > 0"
            )
        if train_world_size % num_gpu_per_dp != 0:
            raise ValueError(
                f"trainer GPUs ({train_world_size}) must be divisible by "
                f"TP*PP*CP ({num_gpu_per_dp})"
            )
        self.dp_size = train_world_size // num_gpu_per_dp
        self.is_sft = Mode(self.config.run_mode) == Mode.SFT
        self._validate_config()
        self.is_colocated = self.config.colocate
        self.is_fully_async = self.config.fully_async.enable
        self._init_tracking()

        self.scheduler = ResourceScheduler(self.config)

        # Create one RolloutDataSourceWithBuffer per data source unit
        self.datasources: list[RolloutDataSourceWithBuffer] = []
        for ds_index, ds_cfg in enumerate(self.config.data_sources):
            ds = RolloutDataSourceWithBuffer(ds_cfg, self.config, ds_index=ds_index)
            self.datasources.append(ds)

        # SFT tokenizes dataset conversations itself; AgentFlow would start the router.
        agent_flow = None if self.is_sft else AgentFlow(self.config)

        self.train_manager = TrainManager(self.config, self.scheduler)
        ray.get(self.train_manager.async_init())
        self._weight_sync_capabilities = []
        self._weight_sync_mode_override = None
        self._weight_sync_fallback_reason = None
        if Mode(self.config.run_mode) not in (Mode.TRAIN_ONLY, Mode.SFT):
            self._weight_sync_capabilities = list(
                self.train_manager.get_weight_sync_capability()
            )
            configured_mode = parse_delta_sync_config(self.config).mode
            global_cap = resolve_global_weight_sync_mode(
                configured_mode, self._weight_sync_capabilities
            )
            if global_cap.mode is not configured_mode:
                self._weight_sync_mode_override = global_cap.mode
                self._weight_sync_fallback_reason = global_cap.full_send_reason
                self.train_manager.apply_weight_sync_mode(
                    global_cap.mode, global_cap.full_send_reason
                )
                logger.warning(
                    "[init] delta sync falls back to mode %s for the whole run: %s",
                    global_cap.mode.value,
                    global_cap.detail,
                )

        if self.is_colocated:
            logger.info("[init] colocated mode: offloading train workers ...")
            # Release the params too: the rollout engines start after this point and
            # sglang sizes its KV pool exactly once, from the free memory it observes
            # then, so anything we still hold shrinks that pool for the whole run.
            self.train_manager.offload(move_params=True)
            logger.info("[init] train workers offloaded")

        self.teacher_manager = None
        if self.config.opd.enable:
            self.teacher_manager = TeacherManager(self.config, self.scheduler)
            ray.get(self.teacher_manager.async_init())
            if self.is_colocated:
                logger.info("[init] colocated mode: offloading teacher workers ...")
                self.teacher_manager.offload()
                logger.info("[init] teacher workers offloaded")

        # train-only mode replays rollout data from disk and sft mode trains on
        # dataset conversations; neither runs inference, so skip creating the
        # rollout engines (which would launch the whole sglang cluster and load weights).
        self.rollout_manager = None
        self.rollout_sampler = None
        self.sft_sampler = SFTSampler(self.config, self.datasources) if self.is_sft else None
        self._weight_sync_state: WeightSyncCommitStateMachine | None = None
        self._merged_receiver_rules: dict | None = None
        self._last_weight_sync_train_values: list = []
        self._last_weight_sync_rollout_values: list = []
        if Mode(self.config.run_mode) not in (Mode.TRAIN_ONLY, Mode.SFT):
            self.rollout_manager = RolloutManager(self.config, self.scheduler)
            self.rollout_sampler = RolloutSampler(self.config, self.datasources, agent_flow)
            self.channel_master_addr, self.channel_gloo_port = self.scheduler.get_gloo_master_address()
            self.rollout_manager.clear_num_new_engines()
            self._init_weight_sync_state()

    def _validate_config(self) -> None:
        if self.config.run_mode == Mode.ROLLOUT_ONLY:
            # Rollout-only never trains: build the train workers without DDP/optimizer,
            # and skip the critic (it only serves advantages / value updates).
            self.config.trainer.forward_only = True
            self.config.critic.enable = False
        elif self.config.trainer.forward_only and self.config.trainer.save_freq > 0:
            raise ValueError(
                "trainer.forward_only has no optimizer and never updates weights, "
                "so saving is not supported; set trainer.save_freq <= 0"
            )
        if Mode(self.config.run_mode) == Mode.SFT:
            validate_config(self.config)

        if self.config.fully_async.enable:
            if self.config.colocate:
                raise ValueError("fully_async and colocate cannot be enabled at the same time")
            if Mode(self.config.run_mode) in (Mode.ROLLOUT_ONLY, Mode.TRAIN_ONLY):
                raise ValueError("fully_async cannot be used with rollout_only or train_only mode")
            if self.config.rollout.sampler.num_oversample != 0:
                raise ValueError("in fully async mode, rollout.sampler.num_oversample must be 0")
            if self.config.fully_async.stale_steps < 0:
                raise ValueError(f"fully_async.stale_steps ({self.config.fully_async.stale_steps}) must be >= 0")

            # Fully-async mode currently supports only a single data source.
            if len(self.config.data_sources) != 1:
                raise ValueError(f"fully_async supports only one data source, got {len(self.config.data_sources)}")

        partial_rollout = self.config.rollout.partial
        mask_offpolicy = self.config.rollout.mask_offpolicy_in_partial_rollout
        if mask_offpolicy and not partial_rollout:
            raise ValueError(
                "rollout.mask_offpolicy_in_partial_rollout requires rollout.partial=true"
            )

        # Validate multi-datasource batch-size divisibility constraint.
        data_sources = self.config.data_sources
        mini_batch_size = self.config.trainer.mini_batch_size
        total_trajs = sum(
            int(ds.num_prompts_per_step) * int(ds.num_trajectories_per_prompt)
            for ds in data_sources
        )
        
        if total_trajs <= 0:
            raise ValueError(
                f"Total trajectories ({total_trajs}) must be > 0. "
            )
        if mini_batch_size <= 0:
            raise ValueError(
                f"trainer.mini_batch_size ({mini_batch_size}) must be > 0."
            )
        if total_trajs % mini_batch_size != 0:
            raise ValueError(
                f"Total trajectories ({total_trajs}) is not divisible by "
                f"trainer.mini_batch_size ({mini_batch_size}). "
            )
        
        num_mini_batch = total_trajs // mini_batch_size
        for idx, ds in enumerate(data_sources):
            n_prompts = int(ds.num_prompts_per_step)
            if n_prompts % (self.dp_size * num_mini_batch) != 0:
                raise ValueError(
                    f"data_sources[{idx}] num_prompts_per_step ({n_prompts}) is not divisible by "
                    f"(dp_size * num_mini_batch) = ({self.dp_size} * {num_mini_batch}) = "
                    f"{self.dp_size * num_mini_batch}. "
                )

        if int(self.config.rollout.eval.interval) > 0 and not any(
            ds.dataset.eval_prompt_data_path for ds in self.config.data_sources
        ):
            raise ValueError(
                "rollout.eval.interval > 0 requires at least one dataset with eval_prompt_data_path"
            )

        self._validate_read_only_ckpt_paths()

    def _validate_read_only_ckpt_paths(self) -> None:
        """Fail fast on unusable ref / teacher dist checkpoint dirs.

        The workers check these too, but only after the placement group is
        reserved and every model is built. Checking on the driver first turns a
        typo into a seconds-long failure.
        """
        if self.config.algorithm.ref_kl.enable:
            resolve_dist_ckpt_dir(self.config.ref_dist_ckpt_path, "ref_dist_ckpt_path")
        if self.config.opd.enable:
            for idx, teacher in enumerate(self.config.opd.teachers):
                resolve_dist_ckpt_dir(
                    teacher.get("dist_ckpt_path"), f"opd.teachers[{idx}].dist_ckpt_path"
                )

    def _init_tracking(self) -> None:
        """Initialize tracking system.

        ``configure_tracking`` writes the per-backend run ids back into
        ``self.config.tracking``, so the workers that later receive this config
        attach to these runs instead of creating their own.
        """
        configure_tracking(self.config)
        if _weight_sync_audit_run(self.config):
            set_run_tag("audit", "true")
            logger.info("[weight_sync] audit run: tagging mlflow audit=true, skipping weight_sync metrics")

    def _weight_sync_settings(self) -> WeightSyncSettings:
        train_world_size = self.config.trainer.num_gpus_per_node * self.config.trainer.num_nodes
        rollout_world_size = replica_utils.rollout_num_gpus(self.config.rollout)
        rollout_engine_count = len(self.rollout_manager.rollout_engine_targets())
        settings = WeightSyncSettings.from_config(
            self.config,
            train_world_size=train_world_size,
            rollout_world_size=rollout_world_size,
            rollout_engine_count=rollout_engine_count,
            mode_override=self._weight_sync_mode_override,
        )
        return settings

    def _init_weight_sync_state(self) -> None:
        self._weight_sync_state = WeightSyncCommitStateMachine(self._weight_sync_settings())
        self._merged_receiver_rules = None

    @staticmethod
    def _ray_wait(refs, timeout):
        ready, pending = ray.wait(refs, num_returns=len(refs), timeout=timeout)
        return ready, pending

    def _build_channel_meta_for_plan(self, plan) -> ChannelMeta:
        settings = self._weight_sync_state.settings
        train_world_size = self.config.trainer.num_gpus_per_node * self.config.trainer.num_nodes
        rollout_world_size = replica_utils.rollout_num_gpus(self.config.rollout)
        world_size = train_world_size + rollout_world_size
        recreate = bool(plan.recreate or self.rollout_manager.num_new_engines > 0)
        if recreate:
            logger.info(
                "[channel_meta] refreshing gloo master address (recreate=%s, new_engines=%d)",
                plan.recreate,
                self.rollout_manager.num_new_engines,
            )
            self.channel_master_addr, self.channel_gloo_port = (
                self.scheduler.get_gloo_master_address()
            )
            self.rollout_manager.clear_num_new_engines()
        meta = build_weight_sync_channel_meta(
            plan,
            settings,
            world_size=world_size,
            train_world_size=train_world_size,
            master_addr=self.channel_master_addr,
            gloo_port=self.channel_gloo_port,
            recreate=recreate,
        )
        logger.info("[channel_meta] ChannelMeta: %s", meta)
        return meta

    def _max_report_pickle_kb(self, items) -> float:
        """Max pickle size (KB) of returned report values; -1 if unpicklable."""
        max_kb = 0.0
        for item in items:
            value = getattr(item, "value", None)
            if value is None:
                continue
            try:
                max_kb = max(max_kb, len(pickle.dumps(value)) / 1024.0)
            except Exception:
                if not getattr(self, "_weight_sync_pickle_warned", False):
                    self._weight_sync_pickle_warned = True
                    logger.warning(
                        "[ws_timing] report pickle size unavailable; recording -1"
                    )
                return -1.0
        return max_kb

    def _update_merged_receiver_rules(self, train_values) -> None:
        rules_list = []
        for value in train_values:
            if not isinstance(value, WeightSyncReport):
                raise TypeError(
                    f"training value must be WeightSyncReport, got {type(value).__name__}"
                )
            for report in value.rollout_reports:
                if report.receiver_rules is not None:
                    rules_list.append(report.receiver_rules)
        if not rules_list:
            return
        merged = merge_receiver_rules(rules_list)
        if merged.manifest_digest:
            self._merged_receiver_rules = merged.to_dict()

    def _sync_weights_to_version(self, target_version: int, step: int | None = None) -> int:
        state = self._weight_sync_state
        if state is None:
            raise RuntimeError("weight sync state is not initialized")
        total_start = time.perf_counter()
        recovery_seconds = 0.0
        t_recover = time.perf_counter()
        if self.config.rollout.use_fault_tolerance:
            logger.info("[channel_meta] recovering faulty engines ...")
            t0 = time.perf_counter()
            self.rollout_manager.recover_faulty_engines()
            recovery_seconds += time.perf_counter() - t0
        recover_s = time.perf_counter() - t_recover
        t_begin = time.perf_counter()
        new_engines = self.rollout_manager.num_new_engines > 0
        plan = state.begin_round(
            target_version=target_version,
            new_engines=new_engines,
            receiver_rules=self._merged_receiver_rules,
            rollout_targets=self.rollout_manager.rollout_engine_targets(),
        )
        begin_round_s = time.perf_counter() - t_begin
        t0 = time.perf_counter()
        meta = self._build_channel_meta_for_plan(plan)
        build_meta_s = time.perf_counter() - t0
        if plan.recreate:
            recovery_seconds += build_meta_s
        dispatch_wall = time.time()
        t_dispatch = time.perf_counter()
        train_refs = self.train_manager.async_update_weights(meta)
        rollout_refs = self.rollout_manager.async_update_weights(
            meta, weight_version=plan.target_version
        )
        dispatch_s = time.perf_counter() - t_dispatch
        t_collect = time.perf_counter()
        results, timed_out = collect_with_timeout(
            [("train", train_refs), ("rollout", rollout_refs)],
            wait_fn=self._ray_wait,
            get_fn=ray.get,
            timeout_seconds=state.settings.timeout_seconds,
        )
        collect_update_s = time.perf_counter() - t_collect
        collect_wall = time.time()
        train_items = results.get("train", [])
        rollout_items = results.get("rollout", [])
        t_eval = time.perf_counter()
        outcome = state.evaluate_round(
            plan,
            train_results=train_items,
            rollout_results=rollout_items,
            timed_out=timed_out,
        )
        if not outcome.success:
            state.fail_round(plan, outcome)
        evaluate_s = time.perf_counter() - t_eval
        train_values = [item.value for item in train_items if item.value is not None]
        rollout_values = [item.value for item in rollout_items if item.value is not None]
        t_commit = time.perf_counter()
        commit_refs = self.train_manager.async_commit_weight_version(
            plan.target_version, plan.attempt_id
        )
        commit_results, commit_timed_out = collect_with_timeout(
            [("commit", commit_refs)],
            wait_fn=self._ray_wait,
            get_fn=ray.get,
            timeout_seconds=state.settings.timeout_seconds,
        )
        if commit_timed_out:
            logger.error(
                "[weight_sync] commit barrier timed out for target=%s attempt=%s",
                plan.target_version,
                plan.attempt_id,
            )
        state.commit_round(plan, commit_results.get("commit", []))
        commit_s = time.perf_counter() - t_commit
        self._last_weight_sync_train_values = train_values
        self._last_weight_sync_rollout_values = rollout_values
        t_rules = time.perf_counter()
        self._update_merged_receiver_rules(train_values)
        rules_s = time.perf_counter() - t_rules
        total_seconds = time.perf_counter() - total_start
        steady_seconds = max(total_seconds - recovery_seconds, 0.0)
        track_step = step if step is not None else plan.round_number
        t_merge = time.perf_counter()
        sync_metrics = merge_weight_sync_metrics(
            train_values,
            rollout_values,
            recovery_seconds=recovery_seconds,
        )
        sync_metrics["timing/update_weights"] = round(steady_seconds, 4)
        track(sync_metrics, track_step)
        merge_track_s = time.perf_counter() - t_merge
        report_kb = self._max_report_pickle_kb(train_items)
        rollout_report_kb = self._max_report_pickle_kb(rollout_items)
        total_end = time.perf_counter()
        logged_total = total_end - total_start
        measured = (
            recover_s
            + begin_round_s
            + build_meta_s
            + dispatch_s
            + collect_update_s
            + evaluate_s
            + commit_s
            + rules_s
            + merge_track_s
        )
        logger.info(
            "[ws_timing] controller target=%s total=%.4f recover=%.4f begin_round=%.4f "
            "build_meta=%.4f dispatch=%.4f collect_update=%.4f evaluate=%.4f "
            "commit=%.4f rules=%.4f merge_track=%.4f other=%.4f "
            "report_kb=%.3f rollout_report_kb=%.3f t_start_wall=%.3f t_end_wall=%.3f",
            plan.target_version,
            logged_total,
            recover_s,
            begin_round_s,
            build_meta_s,
            dispatch_s,
            collect_update_s,
            evaluate_s,
            commit_s,
            rules_s,
            merge_track_s,
            max(logged_total - measured, 0.0),
            report_kb,
            rollout_report_kb,
            dispatch_wall,
            collect_wall,
        )
        logger.info(
            "[step %s] weight sync target=%s update_weights=%.4fs %s",
            track_step,
            plan.target_version,
            steady_seconds,
            format_weight_sync_log(
                train_values,
                rollout_values,
                recovery_seconds=recovery_seconds,
            ),
        )
        return plan.target_version

    async def train_loop(self) -> None:
        """training loop: shared setup, then dispatch to the mode-specific loop."""
        # resume_datasource returns the last completed step (0 if fresh);
        # +1 because we are starting a new training round.
        start_step = current_weight_version = self.resume_datasource() + 1

        if start_step > self.config.total_steps:
            logger.info(
                "Training already complete: start_step=%d > total_steps=%d.",
                start_step, self.config.total_steps,
            )
            return

        self._initial_weight_sync(current_weight_version)

        if self.is_fully_async:
            await self._fully_async_train_loop(start_step, current_weight_version)
        else:
            await self._sync_train_loop(start_step, current_weight_version)

        self._finalize_training()

    async def _fully_async_train_loop(self, start_step: int, current_weight_version: int) -> None:
        """Fully-async loop: a background rollout thread keeps generating while the trainer trains.

        Each step the trainer pulls the whole step's groups and trains once on
        them (mini-batches are split inside the train worker, as in sync mode),
        so the step-start weights are exactly the policy pushed to rollout at
        the previous boundary.

        fully_async and colocate are mutually exclusive (see _validate_config),
        so there is no offload/onload handling here.
        """
        self.rollout_sampler.step = start_step
        rollout_thread = threading.Thread(
            target=lambda: asyncio.run(self.rollout_sampler.rollout_loop()), daemon=True)
        rollout_thread.start()

        for step in range(start_step, self.config.total_steps + 1):
            with time_marker("step", step=step):
                with TimeMarkerAcc(step=step) as timers:
                    with timers("rollout"):
                        groups = await self.rollout_sampler(step)

                    with timers("process_traj"):
                        refs = self._process_traj_for_train(
                            groups, Mode.DEFAULT, step,
                            current_weight_version=current_weight_version,
                        )

                    if self.teacher_manager is not None:
                        with timers("teacher"):
                            refs = self.teacher_manager.compute_teacher(refs)

                    with timers.inverse_timer("wait"), timers("train"):
                        ray.get(self.train_manager.async_train(step, refs))

                    with timers("pause_delay"):
                        self.rollout_sampler.pause()

                # Fraction of the step the trainer spent NOT training (waiting
                # for / preparing rollout data, pausing) vs training.
                wait = timers.elapsed("wait")
                train = timers.elapsed("train")
                if wait + train > 0:
                    track({"perf/wait_ratio": wait / (wait + train)}, step=step)

                with time_marker("save_ckpt", step=step):
                    self.save_ckpt(step)

                if step == self.config.total_steps:
                    break

                current_weight_version = self._sync_weights_after_train(step, current_weight_version)
                self.rollout_sampler.resume()

        self.rollout_sampler.stop()
        rollout_thread.join(timeout=30)

    async def _sync_train_loop(self, start_step: int, current_weight_version: int) -> None:
        """Synchronous loop: rollout the whole step, then train on it."""
        for step in range(start_step, self.config.total_steps + 1):
            with time_marker("step", step=step):
                with time_marker("rollout", step=step):
                    accepted_traj_group_list = await self.rollout_sampler(step)

                with time_marker("process_traj", step=step):
                    splited_batch_refs = self._process_traj_for_train(
                        accepted_traj_group_list, Mode.DEFAULT, step,
                        current_weight_version=current_weight_version,
                    )

                if self.is_colocated:
                    with time_marker("offload_rollout", step=step):
                        self.rollout_manager._health_monitoring_pause()
                        self.rollout_manager.offload()

                splited_batch_refs = self._compute_teacher(splited_batch_refs, step)

                if self.is_colocated:
                    with time_marker("onload_train", step=step):
                        self.train_manager.onload()

                with time_marker("train", step=step):
                    ray.get(self.train_manager.async_train(step, splited_batch_refs))

                with time_marker("save_ckpt", step=step):
                    self.save_ckpt(step)

                if step == self.config.total_steps:
                    break

                if self.is_colocated:
                    with time_marker("offload_train", step=step):
                        self.train_manager.offload()
                    with time_marker("onload_rollout_weights", step=step):
                        self.rollout_manager.onload_weights()

                current_weight_version = self._sync_weights_after_train(step, current_weight_version)

                if self.is_colocated:
                    with time_marker("onload_rollout_kv", step=step):
                        self.rollout_manager.onload_kv()
                        self.rollout_manager.health_monitoring_resume()

    def _sync_weights_after_train(self, step: int, current_weight_version: int) -> int:
        """Bump the weight version and push the new weights to the rollout engines."""
        target_version = current_weight_version + 1
        self._sync_weights_to_version(target_version, step=step)
        return target_version

    def _compute_teacher(self, splited_batch_refs: list, step: int) -> list:
        """Run teacher inference, onloading/offloading the teacher when colocated."""
        if self.teacher_manager is None:
            return splited_batch_refs

        if self.is_colocated:
            with time_marker("onload_teacher", step=step):
                self.teacher_manager.onload()
        with time_marker("teacher", step=step):
            splited_batch_refs = self.teacher_manager.compute_teacher(splited_batch_refs)
        if self.is_colocated:
            with time_marker("offload_teacher", step=step):
                self.teacher_manager.offload()
        return splited_batch_refs

    def _initial_weight_sync(self, current_weight_version: int) -> None:
        """Push the trainer's weights to the rollout engines once, before the first step. """
        self.rollout_manager._health_monitoring_pause()
        if self.is_colocated:
            self.rollout_manager.offload_kv()
        self._sync_weights_to_version(
            current_weight_version, step=max(current_weight_version - 1, 0)
        )
        if self.is_colocated:
            self.rollout_manager.onload_kv()
        self.rollout_manager.health_monitoring_resume()

    async def rollout_only_loop(self) -> None:
        """rollout only loop."""
        start_step = current_weight_version = self.resume_datasource() + 1

        if start_step > self.config.total_steps:
            logger.info(
                "Rollout only already complete: start_step=%d > total_steps=%d.",
                start_step, self.config.total_steps,
            )
            return

        self._initial_weight_sync(current_weight_version)

        for step in range(start_step, self.config.total_steps + 1):
            with time_marker("step", step=step):
                # ROLLOUT_ONLY mode: run rollouts and persist the split batch
                # to disk so a downstream TRAIN_ONLY worker can consume it.
                with time_marker("rollout", step=step):
                    accepted_traj_group_list = await self.rollout_sampler(step)

                with time_marker("process_traj", step=step):
                    self._process_traj_for_train(
                        accepted_traj_group_list, Mode.ROLLOUT_ONLY, step,
                        current_weight_version=current_weight_version,
                    )

    async def train_only_loop(self) -> None:
        """Train-only loop: consumes rollout batches pre-generated by ROLLOUT_ONLY."""
        start_step = current_weight_version = self.resume_datasource() + 1

        if start_step > self.config.total_steps:
            logger.info(
                "Train only already complete: start_step=%d > total_steps=%d.",
                start_step, self.config.total_steps,
            )
            return

        for step in range(start_step, self.config.total_steps + 1):
            with time_marker("step", step=step):
                # Batches are loaded from disk inside _process_traj_for_train (TRAIN_ONLY branch).
                with time_marker("process_traj", step=step):
                    splited_batch_refs = self._process_traj_for_train(
                        [], Mode.TRAIN_ONLY, step, current_weight_version)

                # Run teacher inference before training.
                splited_batch_refs = self._compute_teacher(splited_batch_refs, step)

                if self.is_colocated:
                    with time_marker("onload_train", step=step):
                        self.train_manager.onload()

                with time_marker("train", step=step):
                    ray.get(self.train_manager.async_train(step, splited_batch_refs))
                                      
                current_weight_version += 1

                with time_marker("save_ckpt", step=step):
                    self.save_ckpt(step)

                if self.is_colocated:
                    with time_marker("offload_train", step=step):
                        self.train_manager.offload(move_params=True)

        self._finalize_training()

    async def sft_loop(self) -> None:
        """SFT loop: dataset conversations go straight to training, no inference or weight sync."""
        start_step = current_weight_version = self.resume_datasource() + 1

        if start_step > self.config.total_steps:
            logger.info(
                "SFT already complete: start_step=%d > total_steps=%d.",
                start_step, self.config.total_steps,
            )
            return

        for step in range(start_step, self.config.total_steps + 1):
            with time_marker("step", step=step):
                with time_marker("process_traj", step=step):
                    groups = self.sft_sampler(step)
                    splited_batch_refs = self._process_traj_for_train(
                        groups, Mode.SFT, step, current_weight_version)

                with time_marker("train", step=step):
                    ray.get(self.train_manager.async_train(step, splited_batch_refs))

                current_weight_version += 1

                with time_marker("save_ckpt", step=step):
                    self.save_ckpt(step)

        self._finalize_training()

    def _process_traj_for_train(
        self,
        batch: list[TrajectoryGroup],
        mode: Mode,
        step: int,
        current_weight_version: int,
    ) -> list:
        """Split batch by data parallelism."""

        if mode == Mode.TRAIN_ONLY:
            splited_batch = self._load_batch_from_disk(step)
            self._set_current_weight_version(splited_batch, current_weight_version)              
            splited_batch_refs = put_dp_shards_to_ray(splited_batch, self.dp_size)
            return splited_batch_refs

        total_trajs = sum(len(g.trajectories) for g in batch)
        num_mini_batch = total_trajs // self.config.trainer.mini_batch_size
        self._set_current_weight_version(batch, current_weight_version)
        splited_batch = split_traj_group_by_dp(batch, self.dp_size, num_mini_batch)

        if mode == Mode.ROLLOUT_ONLY:
            self._save_batch_to_disk(splited_batch, step)
            return []

        splited_batch_refs = put_dp_shards_to_ray(splited_batch, self.dp_size)
        return splited_batch_refs

    def _set_current_weight_version(
        self,
        batch: list[TrajectoryGroup] | list[list[TrajectoryGroup]],
        current_weight_version: int,
    ) -> None:
        """Annotate trajectories with the trainer-side current model version."""
        groups = (
            [group for shard in batch for group in shard]
            if batch and isinstance(batch[0], list) else batch
        )

        traj_count = 0
        for group in groups:
            for traj in group.trajectories:
                traj.metadata["current_weight_version"] = current_weight_version
                traj_count += 1
        logger.info(
            "[_set_current_weight_version] annotate train batch: current_weight_version=%s groups=%d trajectories=%d",
            current_weight_version,
            len(groups),
            traj_count,
        )

    def _save_batch_to_disk(self, batch: list[list[TrajectoryGroup]], step: int):
        dest_dir = self.config.rollout_data_path
        logger.info("[step %s] saving rollout data to disk at %s", step, dest_dir)
        os.makedirs(dest_dir, exist_ok=True)

        torch.save(batch, os.path.join(dest_dir, f"step_{step}.pt"))

    def _load_batch_from_disk(self, step: int) -> list[list[TrajectoryGroup]]:
        src_dir = self.config.rollout_data_path
        logger.info("[step %s] loading rollout data from disk at %s", step, src_dir)
        src_file = os.path.join(src_dir, f"step_{step}.pt")

        if not os.path.isfile(src_file):
            raise FileNotFoundError(
                f"Rollout data file not found: {src_file}. "
                f"Ensure ROLLOUT_ONLY mode was executed for step {step} before TRAIN_ONLY."
            )
        try:
            batch = torch.load(src_file, map_location='cpu', weights_only=False)
            return batch
        except Exception as e:
            raise ValueError(f"Failed to load TrajectoryGroup from {src_file}: {e}") from e

    def resume_datasource(self) -> int:
        """Return the last completed step, or 0 if no checkpoint exists.

        Callers add 1 to get the next step to run. On resume, each
        datasource's cursor and unused-prompt buffer are also rehydrated.
        """
        latest_step_file = get_tracker_file(self.config.checkpoint_path)
        if not os.path.isfile(latest_step_file):
            return 0
        with open(latest_step_file, "r") as fp:
            saved_step = int(fp.readline().strip())
        for ds in self.datasources:
            ds.load(saved_step)
        return saved_step

    def save_ckpt(self, step: int) -> None:
        """Save on cadence or at the final step, so training always ends with a save."""
        if not should_save(self.config, step):
            return
        save_checkpoint = self.config.trainer.save_checkpoint
        save_hf = self.config.trainer.save_hf
        if not save_checkpoint and not save_hf:
            logger.info("save_checkpoint and save_hf are both disabled, not saving anything.")
            return
        pipeline_groups = []
        if self.is_fully_async:
            # fully_async supports only one datasource for now
            pipeline_groups = self.rollout_sampler.snapshot_pipeline_buf()
        ray.get(self.train_manager.async_save_model(step, checkpoint=save_checkpoint, hf=save_hf))
        for ds in self.datasources:
            ds.save(step, additional_groups=pipeline_groups)

    def _finalize_training(self) -> None:
        """Drain queued async saves so the last save's tracker write lands on disk.

        The loop itself already issues the final save; this only flushes.
        """
        if self.config.trainer.save_freq <= 0:
            return
        ray.get(self.train_manager.async_save_model(None))

    def delete_all_sandboxes(self) -> None:
        """Delete every live sandbox before the process exits; never raises."""
        if self.rollout_sampler is None:
            return
        try:
            self.rollout_sampler.agentflow.delete_all_sandboxes(
                float(self.config.agentflow.sandbox_cleanup_timeout_seconds))
        except Exception:
            logger.exception("[shutdown] sandbox cleanup failed")


def _extend_sigterm_grace(seconds: float) -> None:
    """Give shutdown `seconds` before SIGTERM turns into SIGABRT.

    Ray's failure-signal handler arms a 3s alarm on SIGTERM and the process is
    aborted when it fires -- less than deleting a few hundred sandboxes takes.
    Re-arming the alarm keeps that watchdog, with a budget cleanup can live with.
    """
    def handler(signum, frame) -> None:
        signal.alarm(int(seconds))
        sys.exit(signum)  # what ray.init's own SIGTERM handler does

    signal.signal(signal.SIGTERM, handler)


@hydra.main(config_path="../../conf", config_name=None, version_base=None)
def main(config: Optional[DictConfig] = None) -> None:
    """main entry point."""
    assert len(config) > 0, "config is none, specify the config file with --config-name=xxx"
    OmegaConf.set_struct(config, False)
    OmegaConf.resolve(config)
    normalize_data_sources(config)
    logging_utils.configure_logger(level=config.log_level)
    validate_multimodal_config(config)

    # Load user extensions from coda/custom/ so their @register_* decorators run
    # before any registry lookup. Imported here rather than at module scope so a
    # custom module is free to import any coda module.
    import coda.custom  # noqa: F401,PLC0415

    # Hydra is done parsing; keep a credential passed as an override out of anything
    # that copies sys.argv (wandb records it in the run's config and metadata).
    logging_utils.redact_argv()

    logger.info("main config: %s", logging_utils.redacted_config_yaml(config))

    if not ray.is_initialized():
        ray.init(log_to_driver=True)
    _extend_sigterm_grace(float(config.agentflow.sandbox_cleanup_timeout_seconds) + 30.0)

    trainer = Trainer(config)

    mode_str = config.run_mode
    mode = Mode(mode_str)

    async def run() -> None:
        try:
            if mode == Mode.TRAIN_ONLY:
                await trainer.train_only_loop()
            elif mode == Mode.ROLLOUT_ONLY:
                await trainer.rollout_only_loop()
            elif mode == Mode.SFT:
                await trainer.sft_loop()
            else:
                await trainer.train_loop()
        finally:
            # Normal end, crash, SIGTERM, or SIGINT.
            # Keep cleanup inside the coroutine so it runs before asyncio.run
            # joins executor threads that may still be waiting for sandbox creation.
            trainer.delete_all_sandboxes()

    asyncio.run(run())

if __name__ == "__main__":
    main()