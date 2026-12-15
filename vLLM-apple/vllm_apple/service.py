from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from .adaptive_state_allocation import (
    AdaptiveStateBackend,
    AdaptiveStateCoordinator,
    AdaptiveStateDecision,
)
from .context_reevaluation import (
    ContextCapacityReevaluator,
    disabled_context_reevaluation_snapshot,
)
from .device_contention import ContentionProfile, install_contention_profile
from .device_placement import DevicePlacementPlan
from .elastic_memory import (
    ElasticMemoryController,
    ElasticMemoryDecision,
    disabled_elastic_memory_snapshot,
)
from .events import EventBus
from .execution import AppleChipProfile, AppleExecutionPlan, AppleExecutionPlanner, WorkloadPhase
from .inference_request import InferenceRequestContext
from .kernel_context import InferenceKernelContext, PagedAttentionKernelSelection
from .kernel_profile import PagedAttentionShape
from .memory_admission import MemoryPressureAdmissionError, MemoryPressureAdmissionGate
from .memory_budget import MemoryBudgetSnapshot, UnifiedMemoryBudgetLedger
from .memory_telemetry import MemoryTelemetrySnapshot, UnifiedMemoryTelemetry
from .metal_probe import MetalThreadConfiguration
from .metal_tuning import MetalTuningReport
from .operator_dispatch import OperatorDispatcher
from .profile import build_profile
from .runtime_errors import RuntimeFailure, classify_runtime_failure
from .scheduler import BasicScheduler, PlanApplicationDecision, Reservation, ScheduleRequest
from .scheduling_preference import load_scheduling_preference, save_scheduling_preference
from .semantic_cache import SemanticAnchor, SemanticAnchorKind, semantic_prefix_boundaries
from .semantic_state import (
    SemanticRestoreResult,
    SemanticStateCoordinator,
    disabled_semantic_state_snapshot,
)
from .startup_progress import StartupProgress
from .types import (
    GIB,
    MemoryPressure,
    ModelMemorySpec,
    PowerMode,
    RuntimeProfile,
    RuntimeState,
    StateMemorySpec,
    ThermalState,
)
from .vllm_metal_v2_orchestration import NativeV2IdleTuningCoordinator
from .vllm_metal_v2_preference import (
    load_native_v2_preference,
    save_native_v2_preference,
)
from .vllm_metal_v2_tuning import VLLMMetalV2TuningProfile


class InferenceUnavailableError(RuntimeError):
    pass


class InferenceEngine(Protocol):
    @property
    def ready(self) -> bool: ...

    def models(self) -> list[dict[str, Any]]: ...

    def chat_completions(self, request: dict[str, Any]) -> dict[str, Any]: ...

    def open_chat_stream(self, request: dict[str, Any]) -> AbstractContextManager[BinaryIO]: ...


class UnavailableInferenceEngine:
    @property
    def ready(self) -> bool:
        return False

    def models(self) -> list[dict[str, Any]]:
        return []

    def chat_completions(self, request: dict[str, Any]) -> dict[str, Any]:
        raise InferenceUnavailableError("no inference backend is loaded")

    def open_chat_stream(self, request: dict[str, Any]) -> AbstractContextManager[BinaryIO]:
        raise InferenceUnavailableError("no inference backend is loaded")


@dataclass(frozen=True, slots=True)
class ServiceSnapshot:
    state: RuntimeState
    control_ready: bool
    inference_ready: bool
    profile: RuntimeProfile
    scheduler: dict[str, int]
    last_error: str | None
    failure: dict[str, object] | None
    events: dict[str, int]
    semantic_cache: dict[str, int | bool]
    elastic_memory: dict[str, int | bool | str | None]
    execution_plan: dict[str, str | int | bool | None]
    device_placement: dict[str, object]
    device_resources: dict[str, object]
    scheduling_observability: dict[str, object]
    memory_telemetry: dict[str, int | float | str | None]
    memory_budget: dict[str, object]
    memory_admission: dict[str, int | float | str | None]
    token_estimation: dict[str, int | str | None]
    context_reevaluation: dict[str, int | str | bool | None]
    kv_calibration: dict[str, int | float | str | bool | None]
    native_v2_tuning: dict[str, str | int | bool | None]
    startup_progress: dict[str, object]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "control_ready": self.control_ready,
            "inference_ready": self.inference_ready,
            "profile": self.profile.to_dict(),
            "scheduler": self.scheduler,
            "last_error": self.last_error,
            "failure": self.failure,
            "events": self.events,
            "semantic_cache": self.semantic_cache,
            "elastic_memory": self.elastic_memory,
            "execution_plan": self.execution_plan,
            "device_placement": self.device_placement,
            "device_resources": self.device_resources,
            "scheduling_observability": self.scheduling_observability,
            "memory_telemetry": self.memory_telemetry,
            "memory_budget": self.memory_budget,
            "memory_admission": self.memory_admission,
            "token_estimation": self.token_estimation,
            "context_reevaluation": self.context_reevaluation,
            "kv_calibration": self.kv_calibration,
            "native_v2_tuning": self.native_v2_tuning,
            "startup_progress": self.startup_progress,
        }


class RuntimeService:
    def __init__(
        self,
        engine: InferenceEngine | None = None,
        profile: RuntimeProfile | None = None,
        event_bus: EventBus | None = None,
        semantic_state: SemanticStateCoordinator | None = None,
        memory_telemetry: UnifiedMemoryTelemetry | None = None,
        model_memory_spec: ModelMemorySpec | None = None,
        state_memory_spec: StateMemorySpec | None = None,
        configured_context_tokens: int | None = None,
        kv_calibration: dict[str, int | float | str | bool | None] | None = None,
        execution_chip_profile: AppleChipProfile | None = None,
        contention_profile: ContentionProfile | None = None,
        adaptive_state_backend: AdaptiveStateBackend | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._execution_chip_profile = execution_chip_profile
        self._configured_context_tokens = configured_context_tokens
        self._state = RuntimeState.STARTING
        self._startup_progress = StartupProgress(1, "initializing", 0, 6, "startup.initializing")
        self._last_error: str | None = None
        self._failure: RuntimeFailure | None = None
        self._pending_operator_dispatcher: OperatorDispatcher | None = None
        self._pending_device_placement_plan: DevicePlacementPlan | None = None
        self._device_placement_control: Callable[[str], bool] | None = None
        self._device_contention_control: Callable[[str], bool] | None = None
        self._active_metal_tuning: MetalTuningReport | None = None
        self._pending_metal_tuning: MetalTuningReport | None = None
        self._tokenizer_fallbacks = 0
        self._last_prompt_tokens: int | None = None
        self.events = event_bus or EventBus()
        self.profile = profile or build_profile()
        memory = self.profile.hardware.memory
        self.memory_telemetry = memory_telemetry or UnifiedMemoryTelemetry(
            memory.total_bytes, memory.available_bytes, memory.source, memory.pressure
        )
        telemetry_before_update = self.memory_telemetry.snapshot()
        self.memory_telemetry.update_os(
            available_bytes=telemetry_before_update.unified_available_bytes,
            control_resident_bytes=memory.process_resident_bytes,
        )
        self.memory_admission = MemoryPressureAdmissionGate()
        self.memory_admission.refresh(self.memory_telemetry.snapshot())
        # Scheduler reservations cover transient work only. Retain the larger of
        # 1 GiB or 8% as an unreservable emergency margin.
        telemetry_capacity = self.memory_telemetry.snapshot()
        emergency_margin = max(GIB, int(telemetry_capacity.unified_total_bytes * 0.08))
        scheduler_capacity = max(
            0, telemetry_capacity.unified_available_bytes - emergency_margin
        )
        self.scheduler = BasicScheduler(self.profile.hardware, scheduler_capacity)
        if contention_profile is not None:
            installed = install_contention_profile(
                self.scheduler.device_resources, contention_profile
            )
            if installed != len(contention_profile.evidence):
                raise ValueError("contention profile was not fully qualified")
        self.native_v2_tuning = NativeV2IdleTuningCoordinator(
            self.scheduler,
            publish=self.events.publish,
        )
        self._native_v2_preference_path: Path | None = None
        self._scheduling_preference_path: Path | None = None
        self._native_v2_restore: Callable[[str], bool] | None = None
        self.memory_budget = UnifiedMemoryBudgetLedger(memory.total_bytes)
        self._state_memory_spec = state_memory_spec or (
            model_memory_spec.as_state_memory_spec()
            if model_memory_spec is not None
            else None
        )
        if self._state_memory_spec is not None:
            state = self._state_memory_spec
            self.memory_budget.update("weights", state.weights_bytes, source="model_spec")
            self.memory_budget.update(
                "recurrent", state.recurrent_state_bytes, source="model_spec"
            )
            self.memory_budget.update(
                "experts", state.expert_working_set_bytes, source="model_spec"
            )
            self.memory_budget.update(
                "ngram", state.ngram_working_set_bytes, source="model_spec"
            )
            self.memory_budget.update(
                "mtp", state.mtp_working_set_bytes, source="model_spec"
            )
            self.memory_budget.update("window", 0, source="request_projection")
        self.context_reevaluator = (
            ContextCapacityReevaluator(
                configured_context_tokens,
                model_memory_spec.kv_bytes_per_token,
                model_memory_spec.weights_bytes,
            )
            if model_memory_spec is not None and configured_context_tokens is not None
            else None
        )
        self.kv_calibration = kv_calibration or {
            "enabled": False,
            "status": "not_configured",
            "backend": None,
            "evaluation_id": None,
            "calibrated_bytes_per_token": None,
            "maximum_observed_context": None,
            "sample_count": None,
            "safety_margin_ratio": None,
        }
        self.engine = engine or UnavailableInferenceEngine()
        self._engine_closed = False
        self._engine_close_lock = threading.Lock()
        self.semantic_state = semantic_state
        self.elastic_memory = (
            ElasticMemoryController(semantic_state) if semantic_state is not None else None
        )
        self.adaptive_state = (
            AdaptiveStateCoordinator(adaptive_state_backend)
            if adaptive_state_backend is not None else None
        )
        self._state = RuntimeState.READY if self.engine.ready else RuntimeState.DEGRADED
        self._startup_progress = self._progress_for_state(self._state)
        self.events.publish(
            "runtime.state",
            {"state": self._state.value, "inference_ready": self.engine.ready},
        )

    def close(self) -> bool:
        """Cache completed shutdown, allowing an incomplete close to be retried."""
        if not self._engine_close_lock.acquire(blocking=False):
            return False
        try:
            if self._engine_closed:
                return True
            close = getattr(self.engine, "close", None)
            self._engine_closed = not callable(close) or close() is not False
            return self._engine_closed
        finally:
            self._engine_close_lock.release()

    @property
    def state(self) -> RuntimeState:
        with self._lock:
            return self._state

    def set_state(self, state: RuntimeState) -> None:
        with self._lock:
            self._state = state
            self._startup_progress = self._progress_for_state(state)
            if state != RuntimeState.FAILED:
                self._last_error = None
                self._failure = None
        self.events.publish(
            "runtime.state",
            {"state": state.value, "inference_ready": self.engine.ready},
        )
        self.events.publish("runtime.startup_progress", self._startup_progress.to_dict())

    def set_startup_progress(
        self, stage: str, completed_units: int, total_units: int, message_key: str
    ) -> StartupProgress:
        progress = StartupProgress(1, stage, completed_units, total_units, message_key)
        with self._lock:
            self._startup_progress = progress
        self.events.publish("runtime.startup_progress", progress.to_dict())
        return progress

    def set_failure(self, error: BaseException | str | RuntimeFailure) -> RuntimeFailure:
        failure = error if isinstance(error, RuntimeFailure) else classify_runtime_failure(error)
        with self._lock:
            self._last_error = failure.message_key
            self._failure = failure
            self._state = RuntimeState.FAILED
            self._startup_progress = self._progress_for_state(RuntimeState.FAILED)
        self.events.publish(
            "runtime.failure",
            {"state": RuntimeState.FAILED.value, "failure": failure.to_dict()},
        )
        self.events.publish("runtime.startup_progress", self._startup_progress.to_dict())
        return failure

    def apply_operating_state(
        self, thermal_state: ThermalState, power_mode: PowerMode
    ) -> bool:
        if not isinstance(thermal_state, ThermalState) or not isinstance(power_mode, PowerMode):
            raise TypeError("operating state values must use the declared enums")
        with self._lock:
            previous = self.profile.hardware
            if (
                previous.thermal_state is thermal_state
                and previous.power_mode is power_mode
            ):
                return False
            hardware = replace(
                previous,
                thermal_state=thermal_state,
                power_mode=power_mode,
            )
            updated_profile = replace(self.profile, hardware=hardware)
            # Publish while holding the snapshot lock to preserve transition order.
            # Commit only after publication succeeds so monitor retries remain effective.
            self.events.publish(
                "runtime.operating_state",
                {
                    "thermal_state": thermal_state.value,
                    "power_mode": power_mode.value,
                    "previous_thermal_state": previous.thermal_state.value,
                    "previous_power_mode": previous.power_mode.value,
                },
            )
            self.profile = updated_profile
            self.scheduler.update_adaptive_inputs(
                thermal=thermal_state, power=power_mode
            )
            if self.context_reevaluator is not None:
                if self.context_reevaluator.update_thermal_state(thermal_state):
                    self.events.publish(
                        "runtime.context_reevaluation",
                        self.context_reevaluator.snapshot().to_dict(),
                    )
        return True

    def snapshot(self) -> ServiceSnapshot:
        with self._lock:
            semantic_cache = (
                self.semantic_state.snapshot()
                if self.semantic_state is not None
                else disabled_semantic_state_snapshot()
            )
            telemetry = self.memory_telemetry.snapshot()
            scheduler = self.scheduler.memory.snapshot()
            self._sync_memory_budget(telemetry, semantic_cache, scheduler)
            return ServiceSnapshot(
                state=self._state,
                control_ready=self._state not in {RuntimeState.FAILED, RuntimeState.STOPPED},
                inference_ready=self.engine.ready,
                profile=self.profile,
                scheduler=scheduler,
                last_error=self._last_error,
                failure=self._failure.to_dict() if self._failure is not None else None,
                events=self.events.snapshot(),
                semantic_cache=semantic_cache,
                elastic_memory=self._elastic_memory_snapshot(),
                execution_plan=self.scheduler.execution_plan_snapshot(),
                device_placement=self.scheduler.device_placement_snapshot(),
                device_resources=self.scheduler.device_resources.snapshot(),
                scheduling_observability=self.scheduler.scheduling_observability_snapshot(),
                memory_telemetry=telemetry.to_dict(),
                memory_budget=self.memory_budget.snapshot().to_dict(),
                memory_admission=self.memory_admission.snapshot().to_dict(),
                token_estimation=self.token_estimation_snapshot(),
                context_reevaluation=(
                    self.context_reevaluator.snapshot().to_dict()
                    if self.context_reevaluator is not None
                    else disabled_context_reevaluation_snapshot()
                ),
                kv_calibration=dict(self.kv_calibration),
                native_v2_tuning=self.native_v2_tuning.snapshot().to_dict(),
                startup_progress=self._startup_progress.to_dict(),
            )

    @staticmethod
    def _progress_for_state(state: RuntimeState) -> StartupProgress:
        mapping = {
            RuntimeState.STARTING: ("initializing", 0),
            RuntimeState.PROFILING: ("profiling", 2),
            RuntimeState.LOADING_MODEL: ("loading_model", 4),
            RuntimeState.READY: ("ready", 6),
            RuntimeState.DEGRADED: ("degraded", 6),
            RuntimeState.FAILED: ("failed", 6),
            RuntimeState.STOPPING: ("stopping", 6),
            RuntimeState.STOPPED: ("stopped", 6),
        }
        stage, completed = mapping[state]
        return StartupProgress(1, stage, completed, 6, f"startup.{stage}")

    def _sync_memory_budget(
        self,
        telemetry: MemoryTelemetrySnapshot,
        semantic_cache: dict[str, int | bool],
        scheduler: dict[str, int],
    ) -> None:
        kv_used = telemetry.kv_used_bytes
        kv_source = telemetry.kv_source
        self.memory_budget.update("kv", kv_used, source=kv_source if kv_used is not None else None)
        self.memory_budget.update(
            "prefix",
            int(semantic_cache["resident_bytes"])
            + (self._state_memory_spec.prefix_state_bytes if self._state_memory_spec else 0),
            source="state_spec+semantic_state" if self._state_memory_spec else "semantic_state",
        )
        self.memory_budget.update(
            "scratch",
            scheduler["reserved_bytes"]
            + (
                self._state_memory_spec.scratch_workspace_bytes
                if self._state_memory_spec
                else 0
            ),
            source="state_spec+scheduler_reservations"
            if self._state_memory_spec
            else "scheduler_reservations",
        )
        iogpu = telemetry.iogpu_bytes
        allocator = telemetry.allocator_current_bytes
        if iogpu is not None:
            self.memory_budget.update(
                "metal_heap", iogpu, source=telemetry.iogpu_source
            )
        elif allocator is not None:
            self.memory_budget.update(
                "metal_heap", allocator, source=telemetry.allocator_source
            )
        else:
            self.memory_budget.update("metal_heap", None, source=None)

    def memory_budget_snapshot(self) -> MemoryBudgetSnapshot:
        telemetry = self.memory_telemetry.snapshot()
        semantic_cache = (
            self.semantic_state.snapshot()
            if self.semantic_state is not None
            else disabled_semantic_state_snapshot()
        )
        scheduler = self.scheduler.memory.snapshot()
        self._sync_memory_budget(telemetry, semantic_cache, scheduler)
        return self.memory_budget.snapshot()

    def record_memory_budget_component(
        self, name: str, current_bytes: int | None, *, source: str | None
    ) -> None:
        self.memory_budget.update(name, current_bytes, source=source)

    def token_estimation_snapshot(self) -> dict[str, int | str | None]:
        tokenizer_snapshot = getattr(self.engine, "tokenizer_snapshot", None)
        backend = tokenizer_snapshot() if callable(tokenizer_snapshot) else {}
        with self._lock:
            return {
                "source": "backend_tokenizer" if self._last_prompt_tokens is not None else "fallback",
                "measured": int(backend.get("measured", 0)),
                "failures": int(backend.get("failures", 0)),
                "fallbacks": self._tokenizer_fallbacks,
                "last_prompt_tokens": self._last_prompt_tokens,
                "cache_capacity": int(backend.get("cache_capacity", 0)),
                "cache_entries": int(backend.get("cache_entries", 0)),
                "cache_hits": int(backend.get("cache_hits", 0)),
                "cache_misses": int(backend.get("cache_misses", 0)),
                "cache_evictions": int(backend.get("cache_evictions", 0)),
                "cache_expirations": int(backend.get("cache_expirations", 0)),
                "single_flight_capacity": int(backend.get("single_flight_capacity", 0)),
                "single_flight_active": int(backend.get("single_flight_active", 0)),
                "single_flight_leaders": int(backend.get("single_flight_leaders", 0)),
                "single_flight_followers": int(backend.get("single_flight_followers", 0)),
                "single_flight_bypasses": int(backend.get("single_flight_bypasses", 0)),
                "single_flight_timeouts": int(backend.get("single_flight_timeouts", 0)),
            }

    def install_contention_profile(self, profile: ContentionProfile) -> bool:
        def install() -> bool:
            installed = install_contention_profile(
                self.scheduler.device_resources, profile
            )
            return installed == len(profile.evidence)

        applied, result = self.scheduler.at_safe_point(install)
        return applied and result is True

    def configure_device_contention_control(
        self, control: Callable[[str], bool]
    ) -> None:
        if not callable(control):
            raise ValueError("device contention control must be callable")
        with self._lock:
            self._device_contention_control = control

    def control_device_contention(
        self, action: str
    ) -> tuple[bool, dict[str, object]]:
        if action not in {"reload", "rollback"}:
            raise ValueError("unsupported device contention action")
        with self._lock:
            control = self._device_contention_control
        accepted = control(action) if control is not None else False
        messages = {
            "en": "Device contention profile update accepted."
            if accepted else "Device contention profile update is not available.",
            "ja": "デバイス競合profileの更新を受け付けました。"
            if accepted else "デバイス競合profileの更新は利用できません。",
            "zh-Hans": "已接受设备争用配置更新。"
            if accepted else "设备争用配置更新不可用。",
        }
        return accepted, {
            "action": action,
            "message_key": (
                "device_contention_update_accepted"
                if accepted else "device_contention_update_unavailable"
            ),
            "messages": messages,
            **self.scheduler.device_resources.snapshot(),
        }

    def control_scheduling_preference(self, preference: str) -> dict[str, object]:
        with self._lock:
            if self._scheduling_preference_path is not None:
                save_scheduling_preference(preference, self._scheduling_preference_path)
            transition = self.scheduler.set_scheduling_preference(preference)
            snapshot = self.scheduler.scheduling_observability_snapshot()
        self.events.publish(
            "runtime.scheduling_preference",
            {"status": "updated", "preference": preference, "transition": transition},
        )
        return {
            "accepted": True,
            "transition": transition,
            "scheduling_observability": snapshot,
        }

    def configure_scheduling_preference(self, path: Path) -> str:
        with self._lock:
            self._scheduling_preference_path = path
            status = "default"
            try:
                preference = load_scheduling_preference(path)
                status = "restored"
            except FileNotFoundError:
                preference = "automatic"
            except (OSError, ValueError, UnicodeError):
                preference = "automatic"
                status = "invalid"
            self.scheduler.set_scheduling_preference(preference)
        self.events.publish(
            "runtime.scheduling_preference",
            {"status": status, "preference": preference},
        )
        return preference

    def chat_schedule_request(self, request: dict[str, Any]) -> ScheduleRequest:
        raw_batch = request.get("n", 1)
        batch_size = (
            raw_batch
            if isinstance(raw_batch, int) and not isinstance(raw_batch, bool) and raw_batch > 0
            else 1
        )
        raw_output = request.get("max_completion_tokens", request.get("max_tokens", 0))
        output_tokens = (
            raw_output
            if isinstance(raw_output, int) and not isinstance(raw_output, bool) and raw_output > 0
            else 0
        )
        estimator = getattr(self.engine, "estimate_prompt_tokens", None)
        prompt_tokens = estimator(request) if callable(estimator) else None
        if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens < 0:
            prompt_tokens = None
        with self._lock:
            if prompt_tokens is None:
                self._tokenizer_fallbacks += 1
                self._last_prompt_tokens = None
            else:
                self._last_prompt_tokens = prompt_tokens
        return ScheduleRequest(
            "paged_attention",
            0,
            batch_size=batch_size,
            phase=WorkloadPhase.DECODE,
            estimated_context_tokens=(prompt_tokens or 0) + output_tokens,
        )

    def record_framework_memory(
        self, current_bytes: int, *, source: str, peak_bytes: int | None = None
    ) -> None:
        self.memory_telemetry.update_allocator(current_bytes, source=source, peak_bytes=peak_bytes)

    def record_kv_cache_memory(
        self, used_bytes: int, capacity_bytes: int, *, source: str
    ) -> None:
        self.memory_telemetry.update_kv_cache(used_bytes, capacity_bytes, source=source)
        if self.context_reevaluator is not None and self.context_reevaluator.update(
            capacity_bytes, source=source
        ):
            snapshot = self.context_reevaluator.snapshot()
            self.events.publish("runtime.context_reevaluation", snapshot.to_dict())

    def record_kv_cache_ratio(self, usage_ratio: float, *, source: str) -> None:
        self.memory_telemetry.update_kv_ratio(usage_ratio, source=source)

    def record_backend_resident_memory(self, resident_bytes: int, *, source: str) -> None:
        self.memory_telemetry.update_backend_resident(resident_bytes, source=source)
        self.memory_admission.refresh(self.memory_telemetry.snapshot())

    def record_iogpu_memory(self, current_bytes: int, *, source: str) -> None:
        self.memory_telemetry.update_iogpu(current_bytes, source=source)
        self.memory_admission.refresh(self.memory_telemetry.snapshot())

    def record_os_memory(
        self,
        *,
        available_bytes: int,
        control_resident_bytes: int,
        backend_resident_bytes: int | None = None,
        source: str | None = None,
    ) -> None:
        self.memory_telemetry.update_os(
            available_bytes=available_bytes,
            control_resident_bytes=control_resident_bytes,
            backend_resident_bytes=backend_resident_bytes,
            source=source,
        )
        self.memory_admission.refresh(self.memory_telemetry.snapshot())

    def admit_schedule(self, request: ScheduleRequest) -> Reservation:
        admission_request = request
        if self._state_memory_spec is not None and request.estimated_context_tokens > 0:
            state = self._state_memory_spec
            tokens = request.estimated_context_tokens
            window_tokens = (
                min(tokens, state.attention_window_tokens)
                if state.attention_window_tokens is not None
                else tokens
            )
            retrieval_tokens = (
                min(tokens, state.sparse_retrieval_tokens)
                if state.sparse_retrieval_tokens is not None
                else tokens
            )
            projected = request.batch_size * (
                tokens * state.kv_bytes_per_token
                + window_tokens * state.attention_window_bytes_per_token
                + tokens * state.sparse_index_bytes_per_token
                + retrieval_tokens * state.sparse_retrieval_bytes_per_token
            ) + (request.batch_size - 1) * (
                state.recurrent_state_bytes
                + state.prefix_state_bytes
                + state.scratch_workspace_bytes
            )
            admission_request = replace(
                request,
                estimated_memory_bytes=request.estimated_memory_bytes + projected,
            )
        try:
            self.memory_admission.admit(
                admission_request,
                self.memory_telemetry.snapshot(),
                self.memory_budget_snapshot(),
                maximum_context_tokens=(
                    self.context_reevaluator.snapshot().effective_context_tokens
                    if self.context_reevaluator is not None
                    else None
                ),
            )
        except MemoryPressureAdmissionError as error:
            self.events.publish(
                "memory.admission",
                {"status": "rejected", "reason": str(error)},
            )
            raise
        reservation = self.scheduler.admit(admission_request)
        if self.context_reevaluator is not None and request.estimated_context_tokens > 0:
            if self.context_reevaluator.observe_workload(
                request.estimated_context_tokens
            ):
                self.events.publish(
                    "runtime.context_reevaluation",
                    self.context_reevaluator.snapshot().to_dict(),
                )
        with self._lock:
            tuning_id = (
                self._active_metal_tuning.tuning_id
                if self._active_metal_tuning is not None
                else None
            )
        return replace(reservation, kernel_tuning_id=tuning_id)

    def complete_schedule(
        self, reservation: Reservation
    ) -> tuple[PlanApplicationDecision | None, ElasticMemoryDecision | None]:
        self.scheduler.complete(reservation)
        return self.apply_pending_runtime_policy()

    def request_execution_plan(self, plan: AppleExecutionPlan) -> PlanApplicationDecision:
        decision = self.scheduler.request_execution_plan(plan)
        self._publish_plan_decision(decision)
        return decision

    def preview_execution_plan(
        self, chip: AppleChipProfile, *, requested_context_tokens: int | None = None
    ) -> AppleExecutionPlan:
        """Plan from current telemetry without changing active runtime policy."""
        with self._lock:
            if self._state_memory_spec is None:
                raise ValueError("execution planning requires a model state memory specification")
            hardware = self.profile.hardware
            if chip.soc != hardware.soc or chip.total_memory_bytes != hardware.memory.total_bytes:
                raise ValueError("chip profile does not match runtime hardware")
            telemetry = self.memory_telemetry.snapshot()
            memory = replace(
                hardware.memory,
                available_bytes=telemetry.unified_available_bytes,
                pressure=MemoryPressure(telemetry.pressure),
            )
            return AppleExecutionPlanner().plan(
                model=self._state_memory_spec,
                memory=memory,
                chip=chip,
                requested_context_tokens=requested_context_tokens,
                thermal_state=hardware.thermal_state,
                power_mode=hardware.power_mode,
                dry_run=True,
            )

    def execution_plan_preview(self) -> dict[str, object]:
        """Diagnostic response; never activates a plan or probes a backend."""
        with self._lock:
            if self._state_memory_spec is None:
                return {"available": False, "reason": "model_spec_unavailable", "plan": None}
            if self._execution_chip_profile is None:
                return {"available": False, "reason": "chip_profile_unavailable", "plan": None}
            try:
                plan = self.preview_execution_plan(
                    self._execution_chip_profile,
                    requested_context_tokens=self._configured_context_tokens,
                )
            except ValueError:
                return {"available": False, "reason": "planning_rejected", "plan": None}
            return {"available": True, "reason": None, "plan": plan.to_dict()}

    def apply_pending_runtime_policy(
        self,
    ) -> tuple[PlanApplicationDecision | None, ElasticMemoryDecision | None]:
        # Cache eviction/restoration precedes plan activation at the same safe point.
        # This prevents a new plan from admitting work while state resizing is active.
        def apply() -> tuple[PlanApplicationDecision | None, ElasticMemoryDecision | None]:
            with self._lock:
                dispatcher = self._pending_operator_dispatcher
                self._pending_operator_dispatcher = None
            if dispatcher is not None:
                self.scheduler.install_operator_dispatcher(dispatcher)
                self.events.publish("runtime.operator_dispatcher", {"status": "applied"})
            with self._lock:
                placement = self._pending_device_placement_plan
            if placement is not None:
                decision = self.scheduler.request_device_placement_plan(placement)
                with self._lock:
                    if self._pending_device_placement_plan is placement:
                        self._pending_device_placement_plan = None
                self.events.publish(
                    "runtime.device_placement",
                    {"status": decision.status, "plan_id": placement.plan_id},
                )
            with self._lock:
                tuning = self._pending_metal_tuning
                self._pending_metal_tuning = None
                if tuning is not None:
                    self._active_metal_tuning = tuning
            if tuning is not None:
                self.events.publish(
                    "runtime.metal_tuning",
                    {"status": "applied", "tuning_id": tuning.tuning_id},
                )
            elastic = (
                self.elastic_memory.apply_pending(safe_to_apply=True)
                if self.elastic_memory is not None
                else None
            )
            adaptive = (
                self.adaptive_state.apply_pending(safe_to_apply=True)
                if self.adaptive_state is not None
                else None
            )
            plan = self.scheduler.apply_pending_execution_plan()
            return plan, elastic, adaptive

        applied, result = self.scheduler.at_safe_point(apply)
        if applied:
            assert result is not None
            plan, elastic, adaptive = result
        else:
            elastic = (
                self.elastic_memory.apply_pending(safe_to_apply=False)
                if self.elastic_memory is not None
                else None
            )
            adaptive = (
                self.adaptive_state.apply_pending(safe_to_apply=False)
                if self.adaptive_state is not None
                else None
            )
            plan = self.scheduler.apply_pending_execution_plan()
        if elastic is not None:
            self._publish_elastic_decision(elastic)
        if adaptive is not None:
            self._publish_adaptive_state_decision(adaptive)
        if plan is not None:
            self._publish_plan_decision(plan)
        return plan, elastic

    def install_operator_dispatcher(self, dispatcher: OperatorDispatcher) -> bool:
        with self._lock:
            self._pending_operator_dispatcher = dispatcher

        def install() -> None:
            self.scheduler.install_operator_dispatcher(dispatcher)
            with self._lock:
                if self._pending_operator_dispatcher is dispatcher:
                    self._pending_operator_dispatcher = None

        applied, _ = self.scheduler.at_safe_point(install)
        self.events.publish(
            "runtime.operator_dispatcher",
            {"status": "applied" if applied else "deferred"},
        )
        return applied

    def install_device_placement_plan(self, plan: DevicePlacementPlan) -> bool:
        if not isinstance(plan, DevicePlacementPlan):
            raise ValueError("invalid device placement plan")
        with self._lock:
            self._pending_device_placement_plan = plan

        def install() -> None:
            self.scheduler.request_device_placement_plan(plan)
            with self._lock:
                if self._pending_device_placement_plan is plan:
                    self._pending_device_placement_plan = None

        applied, _ = self.scheduler.at_safe_point(install)
        self.events.publish(
            "runtime.device_placement",
            {"status": "applied" if applied else "deferred", "plan_id": plan.plan_id},
        )
        return applied

    def configure_device_placement_control(
        self, control: Callable[[str], bool]
    ) -> None:
        if not callable(control):
            raise ValueError("device placement control must be callable")
        with self._lock:
            self._device_placement_control = control

    def control_device_placement(
        self, action: str
    ) -> tuple[bool, dict[str, object]]:
        if action not in {"reload", "rollback"}:
            raise ValueError("unsupported device placement action")
        with self._lock:
            control = self._device_placement_control
        accepted = control(action) if control is not None else False
        messages = {
            "en": "Device placement update accepted."
            if accepted else "Device placement update is not available.",
            "ja": "デバイス配置の更新を受け付けました。"
            if accepted else "デバイス配置の更新は利用できません。",
            "zh-Hans": "已接受设备调度更新。"
            if accepted else "设备调度更新不可用。",
        }
        return accepted, {
            "action": action,
            "message_key": (
                "device_placement_update_accepted"
                if accepted else "device_placement_update_unavailable"
            ),
            "messages": messages,
            **self.scheduler.device_placement_snapshot(),
        }

    def install_metal_tuning(self, report: MetalTuningReport) -> bool:
        with self._lock:
            self._pending_metal_tuning = report

        def install() -> None:
            with self._lock:
                self._active_metal_tuning = report
                if self._pending_metal_tuning is report:
                    self._pending_metal_tuning = None

        applied, _ = self.scheduler.at_safe_point(install)
        self.events.publish(
            "runtime.metal_tuning",
            {"status": "applied" if applied else "deferred", "tuning_id": report.tuning_id},
        )
        return applied

    def start_native_v2_idle_tuning(
        self,
        tune: Callable[[], VLLMMetalV2TuningProfile],
        apply: Callable[[VLLMMetalV2TuningProfile], None],
    ) -> bool:
        """Start one native-v2 tuning job only under an exclusive idle lease."""
        return self.native_v2_tuning.start(tune, apply)

    def configure_native_v2_restore(self, restore: Callable[[str], bool]) -> None:
        with self._lock:
            self._native_v2_restore = restore

    def control_native_v2_tuning(
        self, action: str, *, profile_id: str | None = None
    ) -> tuple[bool, dict[str, object]]:
        if action == "enable":
            if self._native_v2_preference_path is not None:
                save_native_v2_preference(True, self._native_v2_preference_path)
            snapshot = self.native_v2_tuning.set_enabled(True)
            return True, snapshot.to_dict()
        if action == "disable":
            if self._native_v2_preference_path is not None:
                save_native_v2_preference(False, self._native_v2_preference_path)
            snapshot = self.native_v2_tuning.set_enabled(False)
            return True, snapshot.to_dict()
        if action == "retry":
            accepted = self.native_v2_tuning.retry()
            return accepted, self.native_v2_tuning.snapshot().to_dict()
        if action == "restore":
            with self._lock:
                restore = self._native_v2_restore
            if profile_id is None or restore is None:
                return False, self.native_v2_tuning.snapshot().to_dict()
            accepted = restore(profile_id)
            return accepted, self.native_v2_tuning.snapshot().to_dict()
        raise ValueError("unsupported native v2 tuning action")

    def configure_native_v2_preference(
        self,
        path: Path,
        *,
        override_enabled: bool | None = None,
    ) -> bool:
        self._native_v2_preference_path = path
        status = "default"
        if override_enabled is not None:
            enabled = override_enabled
            try:
                save_native_v2_preference(enabled, path)
                status = "overridden"
            except (OSError, ValueError):
                status = "persistence_failed"
        else:
            try:
                enabled = load_native_v2_preference(path)
                status = "restored"
            except FileNotFoundError:
                enabled = True
            except (OSError, ValueError):
                enabled = True
                status = "invalid"
        self.native_v2_tuning.set_enabled(enabled)
        self.events.publish(
            "runtime.native_v2_preference",
            {"status": status, "enabled": enabled},
        )
        return enabled

    def metal_tuning_snapshot(self) -> dict[str, object]:
        with self._lock:
            active = self._active_metal_tuning
            pending = self._pending_metal_tuning
            return {
                "active_tuning_id": active.tuning_id if active else None,
                "pending_tuning_id": pending.tuning_id if pending else None,
                "active_profile_id": active.profile_id if active else None,
                "winner_count": len(active.decisions) if active else 0,
            }

    def metal_thread_configuration(
        self, shape: PagedAttentionShape
    ) -> MetalThreadConfiguration | None:
        with self._lock:
            report = self._active_metal_tuning
            if report is None:
                return None
            for decision in report.decisions:
                if decision.shape == shape:
                    return decision.winner
        return None

    def inference_kernel_context(self, reservation: Reservation) -> InferenceKernelContext | None:
        """Return only the tuning snapshot captured when this request was admitted."""
        with self._lock:
            report = self._active_metal_tuning
            if report is None or reservation.kernel_tuning_id != report.tuning_id:
                return None
            return InferenceKernelContext(
                tuning_id=report.tuning_id,
                profile_id=report.profile_id,
                paged_attention=tuple(
                    PagedAttentionKernelSelection(decision.shape, decision.winner)
                    for decision in report.decisions
                ),
            )

    def chat_completions(self, request: dict[str, Any], reservation: Reservation) -> dict[str, Any]:
        return self.chat_completions_with_request_context(request, reservation, None)

    def chat_completions_with_request_context(
        self,
        request: dict[str, Any],
        reservation: Reservation,
        request_context: InferenceRequestContext | None,
    ) -> dict[str, Any]:
        managed_method = getattr(
            self.engine, "chat_completions_with_request_context", None
        )
        if callable(managed_method) and request_context is not None:
            return managed_method(
                request,
                self.inference_kernel_context(reservation),
                request_context,
            )
        context_method = getattr(self.engine, "chat_completions_with_context", None)
        if callable(context_method):
            return context_method(request, self.inference_kernel_context(reservation))
        return self.engine.chat_completions(request)

    def open_chat_stream(
        self, request: dict[str, Any], reservation: Reservation, *, cancelled=None
    ) -> AbstractContextManager[BinaryIO]:
        cancellable = getattr(self.engine, "open_cancellable_chat_stream", None)
        if cancelled is not None and callable(cancellable):
            return cancellable(request, self.inference_kernel_context(reservation), cancelled)
        context_method = getattr(self.engine, "open_chat_stream_with_context", None)
        if callable(context_method):
            return context_method(request, self.inference_kernel_context(reservation))
        return self.engine.open_chat_stream(request)

    def capture_semantic_state(
        self,
        session_fingerprint: str,
        prefix_fingerprint: str,
        token_position: int,
        kind: SemanticAnchorKind,
    ) -> SemanticAnchor | None:
        if self.semantic_state is None:
            return None
        return self.semantic_state.capture(
            session_fingerprint,
            prefix_fingerprint,
            token_position,
            kind,
        )

    def restore_semantic_state(
        self,
        session_fingerprint: str,
        boundaries: tuple[tuple[int, str], ...],
        *,
        consume: bool = False,
    ) -> SemanticRestoreResult:
        """Consume requires a restored working state independent of its saved handle."""
        if self.semantic_state is None:
            return SemanticRestoreResult(False)
        return self.semantic_state.restore_deepest(session_fingerprint, boundaries, consume=consume)

    def restore_semantic_state_from_tokens(
        self,
        session_fingerprint: str,
        token_ids: tuple[int, ...],
        positions: tuple[int, ...],
        *,
        consume: bool = False,
    ) -> SemanticRestoreResult:
        """Restore the deepest unchanged state for the backend's token sequence."""
        if self.semantic_state is None:
            return SemanticRestoreResult(False)
        return self.restore_semantic_state(
            session_fingerprint, semantic_prefix_boundaries(token_ids, positions), consume=consume
        )

    def resize_semantic_cache(self, capacity_entries: int, capacity_bytes: int) -> int:
        if self.semantic_state is None:
            return 0
        return self.semantic_state.resize(capacity_entries, capacity_bytes)

    def apply_memory_pressure(self, pressure: MemoryPressure) -> ElasticMemoryDecision | None:
        self.memory_telemetry.update_pressure(pressure)
        self.memory_admission.refresh(self.memory_telemetry.snapshot())
        self.scheduler.update_adaptive_inputs(pressure=pressure)
        if self.elastic_memory is None and self.adaptive_state is None:
            self.events.publish(
                "memory.pressure",
                {"pressure": pressure.value, "elastic_memory_enabled": False},
            )
            return None
        def apply():
            elastic = (
                self.elastic_memory.request(pressure, safe_to_apply=True)
                if self.elastic_memory is not None else None
            )
            adaptive = (
                self.adaptive_state.request(pressure, safe_to_apply=True)
                if self.adaptive_state is not None else None
            )
            return elastic, adaptive

        applied, result = self.scheduler.at_safe_point(apply)
        if applied:
            assert result is not None
            decision, adaptive = result
        else:
            decision = (
                self.elastic_memory.request(pressure, safe_to_apply=False)
                if self.elastic_memory is not None else None
            )
            adaptive = (
                self.adaptive_state.request(pressure, safe_to_apply=False)
                if self.adaptive_state is not None else None
            )
        if decision is not None:
            self._publish_elastic_decision(decision)
        if adaptive is not None:
            self._publish_adaptive_state_decision(adaptive)
        return decision

    def apply_pending_memory_pressure(self) -> ElasticMemoryDecision | None:
        if self.elastic_memory is None and self.adaptive_state is None:
            return None
        def apply():
            return (
                self.elastic_memory.apply_pending(safe_to_apply=True)
                if self.elastic_memory is not None else None,
                self.adaptive_state.apply_pending(safe_to_apply=True)
                if self.adaptive_state is not None else None,
            )

        applied, result = self.scheduler.at_safe_point(apply)
        if applied:
            assert result is not None
            decision, adaptive = result
        else:
            decision = (
                self.elastic_memory.apply_pending(safe_to_apply=False)
                if self.elastic_memory is not None else None
            )
            adaptive = (
                self.adaptive_state.apply_pending(safe_to_apply=False)
                if self.adaptive_state is not None else None
            )
        if decision is not None:
            self._publish_elastic_decision(decision)
        if adaptive is not None:
            self._publish_adaptive_state_decision(adaptive)
        return decision

    def _publish_adaptive_state_decision(
        self, decision: AdaptiveStateDecision
    ) -> None:
        self.events.publish(
            "memory.adaptive_state",
            {
                "pressure": decision.pressure.value,
                "status": decision.status,
                "source_bytes": decision.source_bytes,
                "target_bytes": decision.target_bytes,
                "reprecisioned": decision.reprecisioned,
                "evicted": decision.evicted,
            },
        )

    def _elastic_memory_snapshot(self) -> dict[str, int | bool | str | None]:
        snapshot = (
            self.elastic_memory.snapshot()
            if self.elastic_memory is not None else disabled_elastic_memory_snapshot()
        )
        if self.adaptive_state is not None:
            snapshot.update(self.adaptive_state.snapshot())
        else:
            snapshot.update({
                "adaptive_state_enabled": False,
                "adaptive_state_pending_pressure": None,
                "adaptive_state_applied": 0,
                "adaptive_state_rollbacks": 0,
                "adaptive_state_last_released_bytes": 0,
            })
        return snapshot

    def _publish_elastic_decision(self, decision: ElasticMemoryDecision) -> None:
        self.events.publish(
            "memory.elastic_budget",
            {
                "pressure": decision.pressure.value,
                "status": decision.status,
                "target_entries": decision.target_entries,
                "target_bytes": decision.target_bytes,
                "evicted_entries": decision.evicted_entries,
            },
        )

    def _publish_plan_decision(self, decision: PlanApplicationDecision) -> None:
        self.events.publish(
            "execution.plan",
            {
                "plan_id": decision.plan_id,
                "status": decision.status,
                "replaced_plan_id": decision.replaced_plan_id,
            },
        )
