from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from .architecture_registry import attach_backend_capabilities, inspect_architecture
from .artifact_admission import assess_artifact_admission_for_path
from .backend_fingerprint import fingerprint_backend
from .compat import assess_candidate_backend, inspect_backend, inspect_mlx_lm_backend
from .context import recommend_context
from .daemon import serve
from .daemon_lifecycle import daemon_status, install_daemon, start_daemon, stop_daemon
from .diffusers_generative_readiness import inspect_diffusers_generative_readiness
from .diffusers_video_readiness import inspect_diffusers_video_readiness
from .execution_preview_client import fetch_execution_preview
from .execution_profile import detect_apple_chip_profile, save_chip_profile
from .generative_artifact_inspection import (
    inspect_generative_artifact,
    qualification_components_from_inspection,
)
from .generative_evaluation import (
    GenerativeEvaluationProvenance,
    load_generative_evaluation_report,
)
from .generative_qualification import (
    GENERATIVE_CANDIDATES,
    GenerativeBaselineEvidence,
    build_generative_qualification_plan,
    list_generative_candidates,
    parse_generative_component,
    promote_generative_chained_frame_plan,
    promote_generative_chained_resolution_plan,
    promote_generative_chained_sample_count_plan,
    promote_generative_frame_plan,
    promote_generative_resolution_plan,
    promote_generative_sample_count_plan,
)
from .generative_qualification_runner import run_generative_qualification
from .hardware import detect_hardware
from .huggingface_metadata import HuggingFaceMetadataError, fetch_hugging_face_metadata
from .kernel_probe import build_environment_fingerprint
from .kernel_profile import build_model_kernel_shape_profile
from .kv_calibration import (
    default_calibration_report_path,
    discover_latest_kv_calibration,
    load_kv_calibration,
)
from .long_context import (
    LongContextEvaluationError,
    LongContextEvaluator,
    save_long_context_report,
)
from .long_context_backend import MLXLongContextAdapter, VLLMLongContextAdapter
from .metal_probe import NativeMetalProbeAdapter
from .metal_tuning import save_metal_tuning_report, tune_metal_shape_profile
from .mflux_generative_readiness import inspect_mflux_generative_readiness
from .mlx_gen_generative_readiness import (
    inspect_mlx_gen_generative_readiness,
    select_mlx_gen_qualification_candidate,
)
from .mlx_gen_video_memory import estimate_mlx_gen_video_resident_bytes
from .mlx_gen_video_readiness import inspect_mlx_gen_video_readiness
from .mlx_qwen4_readiness import inspect_mlx_qwen4_readiness
from .model import ModelInspectionError, inspect_model, inspect_model_metadata
from .model_integrity import (
    ModelIntegrityError,
    build_model_integrity_manifest,
    save_model_integrity_manifest,
    sign_model_integrity_manifest,
    verify_model_integrity,
    verify_signed_model_integrity,
)
from .model_recommendation import build_model_recommendation
from .numeric_artifact import (
    read_numeric_source_file,
    write_nvfp4_file_numeric_artifact,
    write_nvfp4_numeric_artifact,
)
from .numeric_formats import (
    NumericFormatDescriptor,
    TensorGeometry,
    convert_nvfp4_to_int8,
)
from .numeric_precision import NumericPrecisionPolicy, PrecisionExecutionContract
from .numeric_routing import (
    NumericFormat,
    NumericRouteStrategy,
    NumericTensorRole,
)
from .phase_probe import PhaseProbeConfig, PhaseProbeError, run_phase_probe
from .profile import build_profile, save_profile
from .qualification import (
    QualificationConfig,
    default_qualification_report_path,
    qualify_model,
    save_qualification_report,
)
from .qualification_bundle import (
    QualificationBundleError,
    build_qualification_bundle,
    save_qualification_bundle,
    sign_qualification_bundle,
    verify_qualification_bundle,
    verify_signed_qualification_bundle,
)
from .qualification_preflight import run_qualification_preflight
from .qwen4_adapter_contract import build_qwen4_adapter_contract
from .qwen4_adapter_loader import inspect_qwen4_adapter_headers
from .qwen4_cache_contract import run_qwen4_cache_fixture
from .qwen4_conversion_plan import build_qwen4_conversion_plan
from .qwen4_load_plan import build_qwen4_component_load_plan
from .qwen4_mlx_fixture import run_qwen4_mlx_fixture
from .qwen4_mlx_resident_backend import Qwen4MLXNumericResidentBackend
from .qwen4_runtime_client import Qwen4RuntimeClient
from .qwen4_runtime_worker import Qwen4RuntimeWorker
from .qwen4_shard_stager import stage_qwen4_shards, verify_qwen4_stage
from .qwen4_weight_map import inspect_qwen4_weight_map
from .qwen_image_21_conversion import (
    build_qwen_image_21_conversion_plan,
    build_qwen_image_21_streaming_conversion_plan,
)
from .qwen_image_21_conversion_subprocess import run_qwen_image_21_conversion_worker
from .qwen_image_21_memory import estimate_qwen_image_21_resident_bytes
from .qwen_image_21_residency import build_qwen_image_21_residency_plan
from .qwen_image_21_torchao_readiness import inspect_qwen_image_21_torchao_readiness
from .rag import MAX_INPUT_BYTES, answer_rag, prepare_rag
from .runtime_probe import discover_runtime_versions
from .shape_benchmark import (
    default_metal_shape_benchmark_path,
    run_metal_shape_benchmark,
    save_metal_shape_benchmark,
)
from .soak import _read_private_token
from .types import GIB, ModelMemorySpec
from .vision_smoke import run_vision_smoke
from .vllm_metal_integration import inspect_vllm_metal_integration
from .vllm_metal_v2_adapter import V2MeasurementAdapterError, VLLMMetalV2MeasurementAdapter
from .vllm_metal_v2_observation import load_v2_observations
from .vllm_metal_v2_tuning import (
    build_v2_hardware_fingerprint,
    restore_quarantined_v2_profile,
    save_v2_tuning_profile,
    tune_v2_model_profile,
    tune_v2_observed_shapes,
)


def _json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _candidate_versions(arguments: argparse.Namespace) -> tuple[str, str, str] | None:
    values = (
        arguments.candidate_vllm_version,
        arguments.candidate_vllm_metal_version,
        arguments.candidate_transformers_version,
    )
    if any(values) and not all(values):
        raise ValueError("all candidate stack versions must be provided together")
    return values if all(values) else None


def _numeric_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(item) for item in value.split(","))
        TensorGeometry(shape, 0)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "shape must be 1..8 comma-separated positive dimensions with at most 65536 elements"
        ) from error
    return shape


def _add_numeric_runtime_connection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--session-file", required=True, type=Path)
    parser.add_argument("--sequence", required=True, type=int)
    parser.add_argument("--timeout", type=float, default=10.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vllm-apple")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("hardware", help="detect Apple hardware and memory")
    memory_activity = commands.add_parser("memory-activity", help="sample OS pageout and swap rates")
    memory_activity.add_argument("--interval", type=float, default=1.0)
    preview = commands.add_parser("execution-plan-preview", help="read the local daemon's dry-run plan")
    preview.add_argument("--url", default="http://127.0.0.1:8000")
    preview.add_argument("--session-token-file", type=Path)
    preview.add_argument("--timeout", type=float, default=5.0)

    artifact_admission = commands.add_parser(
        "artifact-admission", help="check memory and disk fit before downloading a model"
    )
    artifact_admission.add_argument("--model", required=True)
    artifact_size = artifact_admission.add_mutually_exclusive_group(required=True)
    artifact_size.add_argument("--artifact-gib", type=float)
    artifact_size.add_argument("--artifact-bytes", type=int)
    resident_size = artifact_admission.add_mutually_exclusive_group(required=True)
    resident_size.add_argument("--resident-gib", type=float)
    resident_size.add_argument("--resident-bytes", type=int)
    artifact_admission.add_argument("--target", type=Path, default=Path("models"))
    artifact_admission.add_argument("--staging-factor", type=float, default=1.05)

    commands.add_parser(
        "generative-candidates",
        help="list bounded image and video qualification candidates",
    )
    generative_artifact = commands.add_parser(
        "inspect-generative-artifact",
        help="inspect a local image or video artifact without loading weights",
    )
    generative_artifact.add_argument("model", type=Path)
    generative = commands.add_parser(
        "generative-qualification-plan",
        help="build a bounded load-before-admission plan for an image or video model",
    )
    generative.add_argument("--candidate", choices=tuple(GENERATIVE_CANDIDATES), required=True)
    generative.add_argument("--artifact-bytes", type=int, required=True)
    generative.add_argument("--resident-bytes", type=int, required=True)
    generative.add_argument(
        "--quantization",
        choices=("none", "int8", "fp8", "int4", "other"),
        required=True,
    )
    generative.add_argument("--width", type=int)
    generative.add_argument("--height", type=int)
    generative.add_argument("--frames", type=int)
    generative.add_argument("--steps", type=int)
    generative.add_argument("--batch-size", type=int, default=1)
    generative.add_argument("--target", type=Path, default=Path("models"))
    generative.add_argument(
        "--component",
        action="append",
        type=parse_generative_component,
        required=True,
        help="component evidence as name:role:artifact_bytes:resident_bytes",
    )
    diffusers_readiness = commands.add_parser(
        "diffusers-generative-readiness",
        help="statically inspect Diffusers pipeline support without model or Metal allocation",
    )
    diffusers_readiness.add_argument("--python", type=Path, default=Path(sys.executable))
    diffusers_video_readiness = commands.add_parser(
        "diffusers-video-readiness",
        help="inspect a local quantized Wan T2V artifact without loading weights",
    )
    diffusers_video_readiness.add_argument("--python", type=Path, default=Path(sys.executable))
    diffusers_video_readiness.add_argument("--model", required=True, type=Path)
    diffusers_video_readiness.add_argument(
        "--candidate", choices=(
            "wan2.2-ti2v-5b", "wan2.2-a14b-quantized", "hunyuanvideo-1.5-8.3b"
        ),
        default="wan2.2-ti2v-5b",
    )
    diffusers_video_readiness.add_argument(
        "--mode", choices=("text-to-video", "image-to-video"), default="text-to-video"
    )
    diffusers_video_qualification = commands.add_parser(
        "diffusers-video-qualification",
        help="run repeated local Wan T2V qualification and save private evidence",
    )
    diffusers_video_qualification.add_argument("model", type=Path)
    diffusers_video_qualification.add_argument("--python", required=True, type=Path)
    video_resident = diffusers_video_qualification.add_mutually_exclusive_group(required=True)
    video_resident.add_argument("--resident-gib", type=float)
    video_resident.add_argument("--resident-bytes", type=int)
    diffusers_video_qualification.add_argument("--samples", type=int, default=2)
    diffusers_video_qualification.add_argument(
        "--candidate", choices=(
            "wan2.2-ti2v-5b", "wan2.2-a14b-quantized", "hunyuanvideo-1.5-8.3b"
        ),
        default="wan2.2-ti2v-5b",
    )
    diffusers_video_qualification.add_argument(
        "--mode", choices=("text-to-video", "image-to-video"), default="text-to-video"
    )
    diffusers_video_qualification.add_argument("--input-image", type=Path)
    diffusers_video_qualification.add_argument("--timeout", type=float, default=3600.0)
    diffusers_video_qualification.add_argument("--recovery-timeout", type=float, default=300.0)
    diffusers_video_qualification.add_argument("--recovery-poll", type=float, default=5.0)
    diffusers_video_qualification.add_argument("--workspace-root", type=Path, default=Path("."))
    diffusers_video_qualification.add_argument(
        "--private-root", type=Path, default=Path("qualification-private/diffusers-video")
    )
    diffusers_video_qualification.add_argument(
        "--report",
        type=Path,
        default=Path("qualification-results/diffusers-video.json"),
    )
    diffusers_image_qualification = commands.add_parser(
        "diffusers-image-qualification",
        help="run bounded local Qwen-Image-2.1 qualification and save private evidence",
    )
    diffusers_image_qualification.add_argument("model", type=Path)
    diffusers_image_qualification.add_argument("--python", required=True, type=Path)
    image_resident = diffusers_image_qualification.add_mutually_exclusive_group(required=True)
    image_resident.add_argument("--resident-gib", type=float)
    image_resident.add_argument("--resident-bytes", type=int)
    image_resident.add_argument(
        "--resident-auto",
        action="store_true",
        help="derive a sequential-phase estimate for Qwen-Image-2.1",
    )
    diffusers_image_qualification.add_argument("--width", type=int, default=512)
    diffusers_image_qualification.add_argument("--height", type=int, default=512)
    diffusers_image_qualification.add_argument("--steps", type=int, default=20)
    diffusers_image_qualification.add_argument("--samples", type=int, default=2)
    diffusers_image_qualification.add_argument(
        "--mode", choices=("text-to-image", "image-edit"), default="text-to-image"
    )
    diffusers_image_qualification.add_argument(
        "--input-image",
        type=Path,
        help="private PNG/JPEG source required by --mode image-edit",
    )
    diffusers_image_qualification.add_argument("--baseline-report", type=Path)
    diffusers_image_qualification.add_argument("--promotion-parent-report", type=Path)
    diffusers_image_qualification.add_argument(
        "--two-phase", action="store_true",
        help="run Qwen-Image text encoder and generation in sequential child processes",
    )
    diffusers_image_qualification.add_argument(
        "--disk-offload",
        action="store_true",
        help="use private per-sample disk backing for Qwen-Image-2.1 group offload",
    )
    diffusers_image_qualification.add_argument("--timeout", type=float, default=3600.0)
    diffusers_image_qualification.add_argument("--recovery-timeout", type=float, default=300.0)
    diffusers_image_qualification.add_argument("--recovery-poll", type=float, default=5.0)
    diffusers_image_qualification.add_argument("--workspace-root", type=Path, default=Path("."))
    diffusers_image_qualification.add_argument(
        "--private-root", type=Path, default=Path("qualification-private/diffusers-image")
    )
    diffusers_image_qualification.add_argument(
        "--report",
        type=Path,
        default=Path("qualification-results/diffusers-image.json"),
    )
    qwen_image_residency = commands.add_parser(
        "qwen-image-2.1-residency-plan",
        help="plan a bounded Qwen-Image-2.1 quantized residency target without loading weights",
    )
    qwen_image_residency.add_argument("model", type=Path)
    qwen_image_residency.add_argument("--target-bits", type=int, choices=(4, 8), default=8)
    qwen_image_torchao = commands.add_parser(
        "qwen-image-2.1-torchao-readiness",
        help="probe isolated TorchAO INT8 conversion and MPS runtime readiness",
    )
    qwen_image_torchao.add_argument("--python", required=True, type=Path)
    qwen_image_conversion = commands.add_parser(
        "qwen-image-2.1-conversion-plan",
        help="plan a bounded local TorchAO INT8 conversion without loading weights",
    )
    qwen_image_conversion.add_argument("model", type=Path)
    qwen_image_conversion.add_argument("output", type=Path)
    qwen_image_conversion.add_argument("--python", required=True, type=Path)
    qwen_image_streaming = commands.add_parser(
        "qwen-image-2.1-streaming-conversion-plan",
        help="plan component-streaming TorchAO INT8 conversion without loading weights",
    )
    qwen_image_streaming.add_argument("model", type=Path)
    qwen_image_streaming.add_argument("output", type=Path)
    qwen_image_streaming.add_argument("--python", required=True, type=Path)
    qwen_image_convert = commands.add_parser(
        "qwen-image-2.1-convert",
        help="admit and atomically convert Qwen-Image-2.1 to TorchAO INT8",
    )
    qwen_image_convert.add_argument("model", type=Path)
    qwen_image_convert.add_argument("output", type=Path)
    qwen_image_convert.add_argument("--python", required=True, type=Path)
    qwen_image_convert.add_argument("--timeout", type=float, default=7200.0)
    mlx_video_readiness = commands.add_parser(
        "mlx-gen-video-readiness",
        help="inspect MLX-Gen and a local quantized Wan artifact without loading weights",
    )
    mlx_video_readiness.add_argument("--python", required=True, type=Path)
    mlx_video_readiness.add_argument("--model", required=True, type=Path)
    mlx_video_qualification = commands.add_parser(
        "mlx-gen-video-qualification",
        help="run repeated local MLX-Gen Wan T2V qualification",
    )
    mlx_video_qualification.add_argument("model", type=Path)
    mlx_video_qualification.add_argument("--python", required=True, type=Path)
    mlx_video_resident = mlx_video_qualification.add_mutually_exclusive_group(required=True)
    mlx_video_resident.add_argument("--resident-gib", type=float)
    mlx_video_resident.add_argument("--resident-bytes", type=int)
    mlx_video_resident.add_argument(
        "--resident-auto",
        action="store_true",
        help="derive a conservative phase-aware estimate for MLX-Gen --low-ram",
    )
    mlx_video_qualification.add_argument("--samples", type=int, default=2)
    mlx_video_qualification.add_argument("--frames", type=int, default=33)
    mlx_video_qualification.add_argument("--baseline-report", type=Path)
    mlx_video_qualification.add_argument(
        "--promotion-parent-report",
        type=Path,
        help="stable initial-frame report that authorized the promoted baseline",
    )
    mlx_video_qualification.add_argument("--timeout", type=float, default=3600.0)
    mlx_video_qualification.add_argument("--recovery-timeout", type=float, default=300.0)
    mlx_video_qualification.add_argument("--recovery-poll", type=float, default=5.0)
    mlx_video_qualification.add_argument("--workspace-root", type=Path, default=Path("."))
    mlx_video_qualification.add_argument(
        "--private-root", type=Path, default=Path("qualification-private/mlx-gen-video")
    )
    mlx_video_qualification.add_argument(
        "--report",
        type=Path,
        default=Path("qualification-results/mlx-gen-video.json"),
    )
    mflux_readiness = commands.add_parser(
        "mflux-generative-readiness",
        help="statically inspect MFLUX image support without importing it or allocating Metal",
    )
    mflux_readiness.add_argument("--python", type=Path, default=Path(sys.executable))
    mflux_readiness.add_argument("--model", type=Path)
    mflux_qualification = commands.add_parser(
        "mflux-image-qualification",
        help="run bounded local MFLUX Qwen-Image qualification",
    )
    mflux_qualification.add_argument("model", type=Path)
    mflux_qualification.add_argument("--python", required=True, type=Path)
    mflux_resident = mflux_qualification.add_mutually_exclusive_group(required=True)
    mflux_resident.add_argument("--resident-gib", type=float)
    mflux_resident.add_argument("--resident-bytes", type=int)
    mflux_qualification.add_argument("--width", type=int, default=512)
    mflux_qualification.add_argument("--height", type=int, default=512)
    mflux_qualification.add_argument("--steps", type=int, default=20)
    mflux_qualification.add_argument("--samples", type=int, default=2)
    mflux_qualification.add_argument("--timeout", type=float, default=3600.0)
    mflux_qualification.add_argument("--recovery-timeout", type=float, default=300.0)
    mflux_qualification.add_argument("--recovery-poll", type=float, default=5.0)
    mflux_qualification.add_argument("--workspace-root", type=Path, default=Path("."))
    mflux_qualification.add_argument(
        "--private-root", type=Path, default=Path("qualification-private/mflux-image")
    )
    mflux_qualification.add_argument(
        "--report", type=Path, default=Path("qualification-results/mflux-image.json")
    )
    mlx_gen_readiness = commands.add_parser(
        "mlx-gen-generative-readiness",
        help="verify MLX-Gen and a local FLUX.2 Klein artifact without loading weights",
    )
    mlx_gen_readiness.add_argument("--python", type=Path, default=Path(sys.executable))
    mlx_gen_readiness.add_argument("--model", required=True, type=Path)
    mlx_gen_qualification = commands.add_parser(
        "mlx-gen-image-qualification",
        help="run repeated local MLX-Gen image qualification and save private evidence",
    )
    mlx_gen_qualification.add_argument("model", type=Path)
    mlx_gen_qualification.add_argument("--python", required=True, type=Path)
    resident = mlx_gen_qualification.add_mutually_exclusive_group(required=True)
    resident.add_argument("--resident-gib", type=float)
    resident.add_argument("--resident-bytes", type=int)
    mlx_gen_qualification.add_argument("--width", type=int, default=512)
    mlx_gen_qualification.add_argument("--height", type=int, default=512)
    mlx_gen_qualification.add_argument(
        "--steps", type=int, help="defaults to 9 for Z-Image Turbo and 20 for FLUX.2 Klein"
    )
    mlx_gen_qualification.add_argument("--samples", type=int, default=2)
    mlx_gen_qualification.add_argument(
        "--mlx-cache-limit-gb",
        type=float,
        help="select the separately hashed FLUX.2 low-cache profile; currently only 0.25",
    )
    mlx_gen_qualification.add_argument(
        "--blockwise-residency",
        action="store_true",
        help="select the separately hashed FLUX.2 transformer block materialization profile",
    )
    mlx_gen_qualification.add_argument(
        "--attention-query-chunk-size",
        type=int,
        help="select the separately hashed FLUX.2 fused-SDPA query chunk profile; only 512",
    )
    mlx_gen_qualification.add_argument(
        "--mlp-sequence-chunk-size",
        type=int,
        help="select the separately hashed compiled FLUX.2 QKV/MLP chunk profile; only 512",
    )
    mlx_gen_qualification.add_argument("--baseline-report", type=Path)
    mlx_gen_qualification.add_argument(
        "--promotion-parent-report",
        type=Path,
        help="initial parent/root report used to verify a promoted baseline chain",
    )
    mlx_gen_qualification.add_argument("--timeout", type=float, default=1800.0)
    mlx_gen_qualification.add_argument("--recovery-timeout", type=float, default=300.0)
    mlx_gen_qualification.add_argument("--recovery-poll", type=float, default=5.0)
    mlx_gen_qualification.add_argument("--workspace-root", type=Path, default=Path("."))
    mlx_gen_qualification.add_argument(
        "--private-root", type=Path, default=Path("qualification-private/mlx-gen-image")
    )
    mlx_gen_qualification.add_argument(
        "--report",
        type=Path,
        default=Path("qualification-results/mlx-gen-image.json"),
    )
    generative_verify = commands.add_parser(
        "generative-report-verify",
        help="strictly verify a generative report against this hardware, backend, and artifact",
    )
    generative_verify.add_argument("report", type=Path)
    generative_verify.add_argument("--model", required=True, type=Path)
    generative_verify.add_argument("--python", required=True, type=Path)

    doctor = commands.add_parser("doctor", help="inspect the vLLM-Metal environment")
    doctor.add_argument("--backend-executable")

    vision = commands.add_parser("vision-smoke", help="probe a running server with paired PNG images")
    vision.add_argument("--url", default="http://127.0.0.1:8000")
    vision.add_argument("--model", required=True)
    vision.add_argument("--output", type=Path)

    rag = commands.add_parser("rag", help="prepare or answer from externally retrieved text chunks")
    rag.add_argument("input", type=Path)
    rag.add_argument("--url", help="explicit loopback server URL; omit to prepare without HTTP")
    rag.add_argument("--model", default="default_model")
    rag.add_argument("--max-source-bytes", type=int, default=32768)
    rag.add_argument("--max-tokens", type=int, default=256)
    rag.add_argument("--context-tokens", type=int,
                     help="verify full chat token budget through the server /tokenize endpoint")
    rag.add_argument("--no-system-role", action="store_true",
                     help="combine instructions and data in one user turn for templates without system roles")

    architecture = commands.add_parser(
        "inspect-architecture", help="describe local architecture metadata without certifying execution"
    )
    architecture.add_argument("model", type=Path)
    architecture.add_argument("--backend", choices=("mlx_lm", "vllm_metal"))
    architecture.add_argument("--backend-executable", type=Path)

    inspect = commands.add_parser(
        "inspect-model", help="inspect local metadata and recommend a safe configuration"
    )
    inspect.add_argument("model")
    inspect.add_argument("--architecture-evidence", type=Path)
    inspect.add_argument("--backend-executable", type=Path)
    inspect.add_argument("--max-model-len", type=int)
    inspect.add_argument("--max-concurrent-requests", type=int, default=1)
    inspect.add_argument("--backend", choices=("vllm_metal", "mlx_lm"), default="vllm_metal")
    inspect.add_argument(
        "--feature", action="append", dest="features",
        help="declare a backend capability for planning; does not certify execution",
    )
    inspect.add_argument(
        "--mode", action="append", choices=("text", "vision", "mtp", "yarn"), dest="modes"
    )

    metadata = commands.add_parser(
        "fetch-model-metadata",
        help="fetch bounded config metadata without downloading model weights",
    )
    metadata.add_argument("model")
    metadata.add_argument("--revision", default="main")
    metadata.add_argument("--timeout", type=float, default=10.0)

    integrity_create = commands.add_parser(
        "model-integrity-create", help="create a streaming SHA-256 model manifest"
    )
    integrity_create.add_argument("model", type=Path)
    integrity_create.add_argument("--output", required=True, type=Path)
    integrity_verify = commands.add_parser(
        "model-integrity-verify", help="verify a model against a trusted manifest"
    )
    integrity_verify.add_argument("model", type=Path)
    integrity_verify.add_argument("--manifest", required=True, type=Path)
    integrity_verify.add_argument("--signature", type=Path)
    integrity_verify.add_argument("--trusted-ca", type=Path)
    integrity_verify.add_argument("--expected-signer-sha256")
    integrity_sign = commands.add_parser(
        "model-integrity-sign", help="create a detached CMS signature for a model manifest"
    )
    integrity_sign.add_argument("--manifest", required=True, type=Path)
    integrity_sign.add_argument("--certificate", required=True, type=Path)
    integrity_sign.add_argument("--private-key", required=True, type=Path)
    integrity_sign.add_argument("--output", required=True, type=Path)

    profile = commands.add_parser("profile", help="build a runtime profile")
    profile.add_argument("--save", action="store_true")
    profile.add_argument("--output")

    execution_profile = commands.add_parser(
        "execution-profile", help="detect execution backend capabilities"
    )
    execution_profile.add_argument("--backend-executable")
    execution_profile.add_argument("--save", action="store_true")
    execution_profile.add_argument("--output")

    kernel_shape = commands.add_parser(
        "kernel-shape-profile",
        help="derive bounded kernel shapes from local model metadata",
    )
    kernel_shape.add_argument("model")
    kernel_shape.add_argument("--contexts", default="128,1024,4096,16384")
    kernel_shape.add_argument("--block-tokens", type=int, default=16)

    metal_benchmark = commands.add_parser(
        "metal-shape-benchmark",
        help="measure model-backed Paged Attention shapes on the local Metal device",
    )
    metal_benchmark.add_argument("model")
    metal_benchmark.add_argument("--contexts", default="128,1024")
    metal_benchmark.add_argument("--block-tokens", type=int, default=16)
    metal_benchmark.add_argument("--samples", type=int, default=1)
    metal_benchmark.add_argument("--maximum-shapes", type=int, default=4)
    metal_benchmark.add_argument("--timeout", type=float, default=60)
    metal_benchmark.add_argument("--backend-version")
    benchmark_output = metal_benchmark.add_mutually_exclusive_group()
    benchmark_output.add_argument("--output", type=Path)
    benchmark_output.add_argument("--stdout", action="store_true")

    metal_tune = commands.add_parser(
        "metal-shape-tune",
        help="autotune model-backed Metal thread widths and persist the winners",
    )
    metal_tune.add_argument("model")
    metal_tune.add_argument("--contexts", default="128,1024")
    metal_tune.add_argument("--block-tokens", type=int, default=16)
    metal_tune.add_argument("--samples", type=int, default=3)
    metal_tune.add_argument("--maximum-shapes", type=int, default=4)
    metal_tune.add_argument("--timeout", type=float, default=60)
    metal_tune.add_argument("--backend-version")
    tuning_output = metal_tune.add_mutually_exclusive_group()
    tuning_output.add_argument("--output", type=Path)
    tuning_output.add_argument("--stdout", action="store_true")

    integration = commands.add_parser(
        "vllm-metal-integration-inspect",
        help="inspect a vLLM-Metal source tree for the thread tuning ABI",
    )
    integration.add_argument("source_root", type=Path)

    v2_tune = commands.add_parser(
        "vllm-metal-v2-tune",
        help="measure native-v2 kernel families and persist a device-bound profile",
    )
    v2_tune.add_argument("model")
    v2_tune.add_argument("--source-root", required=True, type=Path)
    v2_tune.add_argument("--helper", required=True, type=Path)
    v2_tune.add_argument("--contexts", default="1024,4096")
    v2_tune.add_argument("--block-tokens", type=int, default=16)
    v2_tune.add_argument("--prefill-query-tokens", type=int, default=128)
    v2_tune.add_argument("--samples", type=int, default=3)
    v2_tune.add_argument("--maximum-shapes", type=int, default=4)
    v2_tune.add_argument("--timeout", type=float, default=30)
    v2_tune.add_argument("--disable-nax", action="store_true")
    v2_tune.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    v2_tune.add_argument("--observed-shapes", type=Path)
    v2_output = v2_tune.add_mutually_exclusive_group()
    v2_output.add_argument("--output", type=Path)
    v2_output.add_argument("--stdout", action="store_true")

    v2_capability = commands.add_parser(
        "vllm-metal-v2-capability",
        help="probe the native-v2 measurement symbol without running a benchmark",
    )
    v2_capability.add_argument("--helper", required=True, type=Path)
    v2_capability.add_argument("--timeout", type=float, default=10)

    v2_restore = commands.add_parser(
        "vllm-metal-v2-restore",
        help="remeasure a quarantined native-v2 profile before restoring it",
    )
    v2_restore.add_argument("profile_id")
    v2_restore.add_argument("--source-root", required=True, type=Path)
    v2_restore.add_argument("--helper", required=True, type=Path)
    v2_restore.add_argument("--samples", type=int, default=3)
    v2_restore.add_argument("--timeout", type=float, default=30)
    v2_restore.add_argument("--disable-nax", action="store_true")
    v2_restore.add_argument("--profile-root", type=Path)

    phase_profile = commands.add_parser(
        "phase-profile", help="measure prefill and decode phases through a streaming backend"
    )
    phase_profile.add_argument("--url", default="http://127.0.0.1:8000")
    phase_profile.add_argument("--model", required=True)
    phase_profile.add_argument("--hardware-fingerprint")
    phase_profile.add_argument("--backend", default="vllm_metal")
    phase_profile.add_argument("--samples", type=int, default=3)
    phase_profile.add_argument("--max-tokens", type=int, default=32)
    phase_profile.add_argument("--timeout", type=float, default=300)
    phase_profile.add_argument("--session-token-file", type=Path)
    phase_profile.add_argument("--pid", type=int)
    phase_profile.add_argument("--allow-remote", action="store_true")

    long_context = commands.add_parser(
        "long-context-evaluate",
        help="run tokenizer-aligned retrieval stages against a streaming vLLM backend",
    )
    long_context.add_argument("--url", default="http://127.0.0.1:8001")
    long_context.add_argument("--model", required=True)
    long_context.add_argument("--stages", default="1024,4096,16384")
    long_context.add_argument("--memory-ceiling-gb", type=float, required=True)
    long_context.add_argument("--state-bytes-per-token", type=int, required=True)
    long_context.add_argument("--load-peak-rss-bytes", type=int, default=0)
    long_context.add_argument("--model-max-context", type=int)
    long_context.add_argument("--hardware-fingerprint")
    long_context.add_argument(
        "--backend", choices=("vllm_metal", "mlx_lm"), default="vllm_metal"
    )
    long_context.add_argument("--max-tokens", type=int, default=32)
    long_context.add_argument("--timeout", type=float, default=300)
    long_context.add_argument("--session-token-file", type=Path)
    long_context.add_argument("--pid", type=int)
    long_context.add_argument("--allow-remote", action="store_true")
    long_context_output = long_context.add_mutually_exclusive_group()
    long_context_output.add_argument("--output", type=Path)
    long_context_output.add_argument("--save", action="store_true")
    long_context.add_argument("--application-support", type=Path)

    qualify = commands.add_parser(
        "qualify-model", help="launch and stability-test a local model backend"
    )
    qualify.add_argument("model")
    qualify.add_argument("--backend-executable", required=True, type=Path)
    qualify.add_argument(
        "--backend-kind", choices=("vllm_metal", "mlx_lm"), default="vllm_metal"
    )
    qualify.add_argument("--backend-port", type=int, default=8001)
    qualify.add_argument("--max-model-len", type=int)
    qualify.add_argument("--startup-timeout", type=float, default=600)
    qualify.add_argument("--duration", type=float, default=1800)
    qualify.add_argument("--warmup", type=float, default=30)
    qualify.add_argument("--concurrency", type=int, default=4)
    qualify.add_argument("--request-timeout", type=float, default=300)
    qualify.add_argument("--max-rss-growth-mib", type=float, default=256)
    qualify.add_argument("--phase-samples", type=int, default=3)
    qualify.add_argument("--phase-output-tokens", type=int, default=32)
    qualify.add_argument("--skip-quality-smoke", action="store_true")
    qualify.add_argument(
        "--mode",
        action="append",
        choices=("text", "vision", "mtp", "yarn"),
        dest="qualification_modes",
    )
    qualify.add_argument("--bind-architecture-evidence", action="store_true")
    qualify.add_argument("--candidate-mlx-lm-version", help="exact MLX-LM version to qualify without promoting it")
    qualify.add_argument("--allow-short-run", action="store_true")
    qualify.add_argument("--allow-context-reduction", action="store_true")
    qualify.add_argument("--output", type=Path)
    qualify.add_argument("--candidate-vllm-version")
    qualify.add_argument("--candidate-vllm-metal-version")
    qualify.add_argument("--candidate-transformers-version")

    qualification_preflight = commands.add_parser(
        "qualification-preflight",
        help="verify an Apple Silicon runner and its selected vLLM-Metal platform",
    )
    qualification_preflight.add_argument("--backend-executable", required=True, type=Path)
    qualification_preflight.add_argument(
        "--backend-kind", choices=("vllm_metal", "mlx_lm"), default="vllm_metal"
    )
    qualification_preflight.add_argument("--candidate-vllm-version")
    qualification_preflight.add_argument("--candidate-vllm-metal-version")
    qualification_preflight.add_argument("--candidate-transformers-version")
    preflight_model = qualification_preflight.add_mutually_exclusive_group()
    preflight_model.add_argument("--model")
    preflight_model.add_argument(
        "--model-metadata",
        type=Path,
        help="inspect bounded local config metadata without requiring model weights",
    )
    qualification_preflight.add_argument("--max-model-len", type=int)
    qualification_preflight.add_argument(
        "--mode", action="append", choices=("text", "vision", "mtp", "yarn"), dest="preflight_modes"
    )
    mlx_qwen4_readiness = commands.add_parser(
        "mlx-qwen4-readiness",
        help="inspect reusable MLX Qwen4 components without importing MLX or allocating Metal",
    )
    mlx_qwen4_readiness.add_argument("--backend-executable", required=True, type=Path)
    qwen4_mlx_fixture = commands.add_parser(
        "qwen4-mlx-fixture",
        help="compare bounded MLX Qwen4 primitives with the dependency-free CPU reference",
    )
    qwen4_mlx_fixture.add_argument("--python-executable", required=True, type=Path)
    qwen4_weight_map = commands.add_parser(
        "qwen4-weight-map-inspect",
        help="validate a bounded Qwen4 safetensors index without loading weights",
    )
    qwen4_weight_map.add_argument("--model-metadata", required=True, type=Path)
    qwen4_weight_map.add_argument("--index", required=True, type=Path)
    qwen4_weight_map.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_weight_modes"
    )
    qwen4_cache_fixture = commands.add_parser(
        "qwen4-cache-fixture",
        help="verify Qwen4 prefill, segmented prefill, and decode cache boundaries without tensors",
    )
    qwen4_cache_fixture.add_argument("--model-metadata", required=True, type=Path)
    qwen4_conversion_plan = commands.add_parser(
        "qwen4-conversion-plan",
        help="build a one-shard-at-a-time Qwen4 MLX conversion plan without loading tensors",
    )
    qwen4_conversion_plan.add_argument("--model-metadata", required=True, type=Path)
    qwen4_conversion_plan.add_argument("--index", required=True, type=Path)
    qwen4_conversion_plan.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_plan_modes"
    )
    qwen4_shard_stage = commands.add_parser(
        "qwen4-shard-stage",
        help="atomically stage Qwen4 shards with bounded memory and digest-bound resume",
    )
    qwen4_shard_stage.add_argument("--source", required=True, type=Path)
    qwen4_shard_stage.add_argument("--output", required=True, type=Path)
    qwen4_shard_stage.add_argument("--maximum-output-bytes", required=True, type=int)
    qwen4_shard_stage.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_stage_modes"
    )
    qwen4_shard_stage.add_argument("--resume", action="store_true")
    qwen4_shard_stage.add_argument(
        "--execute", action="store_true", help="explicitly authorize copying the model artifact"
    )
    qwen4_stage_verify = commands.add_parser(
        "qwen4-stage-verify",
        help="verify every staged Qwen4 shard before adapter construction",
    )
    qwen4_stage_verify.add_argument("--stage", required=True, type=Path)
    qwen4_stage_verify.add_argument("--maximum-artifact-bytes", required=True, type=int)
    qwen4_stage_verify.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_verify_modes"
    )
    qwen4_adapter_contract = commands.add_parser(
        "qwen4-adapter-contract",
        help="build a component/shard execution contract from a verified Qwen4 stage",
    )
    qwen4_adapter_contract.add_argument("--stage", required=True, type=Path)
    qwen4_adapter_contract.add_argument("--maximum-artifact-bytes", required=True, type=int)
    qwen4_adapter_contract.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_adapter_modes"
    )
    qwen4_adapter_headers = commands.add_parser(
        "qwen4-adapter-headers",
        help="validate bounded safetensors headers against a verified Qwen4 adapter contract",
    )
    qwen4_adapter_headers.add_argument("--stage", required=True, type=Path)
    qwen4_adapter_headers.add_argument("--maximum-artifact-bytes", required=True, type=int)
    qwen4_adapter_headers.add_argument("--maximum-header-bytes", type=int)
    qwen4_adapter_headers.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_header_modes"
    )
    qwen4_load_plan = commands.add_parser(
        "qwen4-load-plan",
        help="calculate resident and on-demand Qwen4 component memory without allocating a backend",
    )
    qwen4_load_plan.add_argument("--stage", required=True, type=Path)
    qwen4_load_plan.add_argument("--maximum-artifact-bytes", required=True, type=int)
    qwen4_load_plan.add_argument("--target-dtype", choices=("BF16", "F16", "F32"), default="BF16")
    qwen4_load_plan.add_argument("--scratch-bytes-per-tensor", type=int, default=0)
    qwen4_load_plan.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="qwen4_load_modes"
    )
    numeric_create = commands.add_parser(
        "numeric-artifact-create",
        help="create a private, digest-bound NVFP4 compatibility artifact",
    )
    numeric_create.add_argument("--packed", required=True, type=Path)
    numeric_create.add_argument("--scales", required=True, type=Path)
    numeric_create.add_argument("--output", required=True, type=Path)
    numeric_create.add_argument("--shape", required=True, type=_numeric_shape)
    numeric_create.add_argument("--scale-axis", required=True, type=int)
    numeric_create.add_argument("--global-scale", type=float, default=1.0)
    numeric_create.add_argument(
        "--target-dtype", choices=("BF16", "F16", "F32"), default="F32"
    )
    numeric_create.add_argument("--absolute-tolerance", type=float, default=0.0)
    numeric_create.add_argument("--relative-tolerance", type=float, default=0.0)
    numeric_create.add_argument("--allow-underflow", action="store_true")
    numeric_create.add_argument(
        "--file-backed",
        action="store_true",
        help="write private packed/scales companions for incremental runtime loading",
    )

    numeric_diagnostic = commands.add_parser(
        "numeric-route-diagnostic",
        help="describe a numeric conversion route without exposing tensor data",
    )
    numeric_diagnostic.add_argument(
        "--source-format", choices=tuple(value.value for value in NumericFormat), required=True
    )
    numeric_diagnostic.add_argument(
        "--runtime-format", choices=tuple(value.value for value in NumericFormat), required=True
    )
    numeric_diagnostic.add_argument(
        "--compute-format", choices=tuple(value.value for value in NumericFormat), required=True
    )
    numeric_diagnostic.add_argument(
        "--tensor-role", choices=tuple(value.value for value in NumericTensorRole), required=True
    )
    numeric_diagnostic.add_argument(
        "--route", choices=tuple(value.value for value in NumericRouteStrategy), required=True
    )
    numeric_diagnostic.add_argument("--absolute-error-budget", type=float, required=True)
    numeric_diagnostic.add_argument("--rmse-budget", type=float, required=True)
    numeric_diagnostic.add_argument("--fallback-reason", default="none")
    numeric_diagnostic.add_argument(
        "--language", choices=("en", "ja", "zh-Hans"), default="en"
    )

    numeric_load = commands.add_parser(
        "numeric-runtime-load", help="consume one numeric artifact into the local MLX runtime"
    )
    _add_numeric_runtime_connection_arguments(numeric_load)
    numeric_load.add_argument("--artifact-name", required=True)
    numeric_load.add_argument("--artifact-digest", required=True)
    numeric_load.add_argument(
        "--target-dtype", choices=("BF16", "F16", "F32"), default="F32"
    )
    numeric_load.add_argument("--scratch-bytes", type=int, default=0)
    numeric_load.add_argument(
        "--tile-bytes",
        type=int,
        help="use bounded streaming with this maximum tile size instead of the direct bridge",
    )
    numeric_load.add_argument("--buffer-count", type=int, choices=(1, 2), default=2)

    numeric_unload = commands.add_parser(
        "numeric-runtime-unload", help="release a resident numeric tensor handle"
    )
    _add_numeric_runtime_connection_arguments(numeric_unload)
    numeric_unload.add_argument("--handle", required=True)

    numeric_cancel = commands.add_parser(
        "numeric-runtime-cancel", help="cancel one active numeric streaming request"
    )
    _add_numeric_runtime_connection_arguments(numeric_cancel)
    numeric_cancel.add_argument("--target-request-id", required=True)

    numeric_status = commands.add_parser(
        "numeric-runtime-status", help="read local numeric runtime residency status"
    )
    _add_numeric_runtime_connection_arguments(numeric_status)
    numeric_shutdown = commands.add_parser(
        "numeric-runtime-shutdown", help="request an orderly local numeric runtime shutdown"
    )
    _add_numeric_runtime_connection_arguments(numeric_shutdown)

    numeric_worker = commands.add_parser(
        "numeric-runtime-worker", help="serve private one-shot artifacts through an MLX resident store"
    )
    numeric_worker.add_argument("--stage", required=True, type=Path)
    numeric_worker.add_argument("--socket", required=True, type=Path)
    numeric_worker.add_argument("--session-file", required=True, type=Path)
    numeric_worker.add_argument("--artifact-root", required=True, type=Path)
    numeric_worker.add_argument("--maximum-artifact-bytes", required=True, type=int)
    numeric_worker.add_argument("--memory-capacity-bytes", required=True, type=int)
    numeric_worker.add_argument(
        "--mode", action="append", choices=("text", "mtp", "vision"), dest="numeric_modes"
    )
    qualification_bundle = commands.add_parser(
        "qualification-bundle", help="build a bounded, tamper-evident promotion bundle"
    )
    qualification_bundle.add_argument("--reports", required=True, type=Path)
    qualification_bundle.add_argument("--output", required=True, type=Path)
    qualification_bundle_verify = commands.add_parser(
        "qualification-bundle-verify", help="verify a promotion bundle and its source evidence"
    )
    qualification_bundle_verify.add_argument("--reports", required=True, type=Path)
    qualification_bundle_verify.add_argument("--bundle", required=True, type=Path)
    qualification_bundle_verify.add_argument("--signature", type=Path)
    qualification_bundle_verify.add_argument("--trusted-ca", type=Path)
    qualification_bundle_verify.add_argument("--expected-signer-sha256")
    qualification_bundle_sign = commands.add_parser(
        "qualification-bundle-sign", help="sign a promotion bundle with detached CMS"
    )
    qualification_bundle_sign.add_argument("--reports", required=True, type=Path)
    qualification_bundle_sign.add_argument("--bundle", required=True, type=Path)
    qualification_bundle_sign.add_argument("--certificate", required=True, type=Path)
    qualification_bundle_sign.add_argument("--private-key", required=True, type=Path)
    qualification_bundle_sign.add_argument("--output", required=True, type=Path)

    context = commands.add_parser("context", help="calculate safe context tiers")
    context.add_argument("--model-id", default="unknown")
    context.add_argument("--model-memory-gb", type=float, required=True)
    context.add_argument("--kv-bytes-per-token", type=int, required=True)
    context.add_argument("--workspace-gb", type=float, default=0.0)
    context.add_argument("--model-max-context", type=int)
    context_calibration = context.add_mutually_exclusive_group()
    context_calibration.add_argument("--long-context-report", type=Path)
    context_calibration.add_argument("--auto-calibration", action="store_true")
    context.add_argument("--calibration-margin", type=float, default=0.25)
    context.add_argument("--calibration-hardware-fingerprint")
    context.add_argument(
        "--calibration-backend", choices=("vllm_metal", "mlx_lm"), default="mlx_lm"
    )
    context.add_argument("--application-support", type=Path)

    server = commands.add_parser("serve", help="run the local control daemon")
    server.add_argument("model", nargs="?", help="model ID or local model path")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--allow-remote", action="store_true")
    server.add_argument("--tls-cert", type=Path)
    server.add_argument("--tls-key", type=Path)
    server.add_argument("--tls-client-ca", type=Path)
    server.add_argument("--tls-client-policy", type=Path)
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--max-concurrent-requests", type=int, default=32)
    server.add_argument("--backend-executable")
    server.add_argument("--backend-kind", choices=("vllm_metal", "mlx_lm"), default="vllm_metal")
    server.add_argument("--backend-port", type=int, default=8001)
    server.add_argument("--backend-startup-timeout", type=float, default=600.0)
    server.add_argument("--max-model-len", type=int)
    server.add_argument("--architecture-evidence", type=Path)
    server.add_argument("--model-integrity-manifest", type=Path)
    server.add_argument("--skip-backend-check", action="store_true")
    server.add_argument("--socket-path")
    server.add_argument("--session-token")
    server.add_argument("--session-token-file")
    server.add_argument("--shutdown-grace-period", type=float, default=30.0)
    server.add_argument("--skip-runtime-probes", action="store_true")
    server_tuning = server.add_mutually_exclusive_group()
    server_tuning.add_argument("--metal-tuning-report", type=Path)
    server_tuning.add_argument("--disable-metal-tuning", action="store_true")
    server.add_argument("--disable-kv-calibration", action="store_true")
    server.add_argument("--kv-calibration-root", type=Path)
    server.add_argument("--vllm-metal-source-root", type=Path)
    server.add_argument("--vllm-metal-v2-helper", type=Path)
    server.add_argument("--disable-native-v2-idle-tuning", action="store_true")
    server.add_argument("--native-v2-preference-path", type=Path)
    server.add_argument("--scheduling-preference-path", type=Path)
    server.add_argument("--optimizer-model-root", type=Path, action="append", default=[])
    server.add_argument("--optimizer-output-root", type=Path, action="append", default=[])
    daemon_install = commands.add_parser(
        "daemon-install", help="install an owner-only per-user launchd service definition")
    daemon_install.add_argument("model", nargs="?")
    daemon_install.add_argument("--label", default="io.vllm-apple.daemon")
    daemon_install.add_argument("--plist", type=Path)
    daemon_install.add_argument("--serve-argument", action="append", default=[])
    daemon_install.add_argument("--force", action="store_true")
    for action in ("start", "stop", "status"):
        lifecycle = commands.add_parser(
            f"daemon-{action}", help=f"{action} the per-user vLLM-Apple launchd service")
        lifecycle.add_argument("--label", default="io.vllm-apple.daemon")
        lifecycle.add_argument("--plist", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command in {
        "daemon-install", "daemon-start", "daemon-stop", "daemon-status"
    }:
        try:
            if arguments.command == "daemon-install":
                result = install_daemon(
                    arguments.model, label=arguments.label, plist_path=arguments.plist,
                    serve_arguments=arguments.serve_argument, force=arguments.force)
            elif arguments.command == "daemon-start":
                result = start_daemon(label=arguments.label, plist_path=arguments.plist)
            elif arguments.command == "daemon-stop":
                result = stop_daemon(label=arguments.label, plist_path=arguments.plist)
            else:
                result = daemon_status(label=arguments.label, plist_path=arguments.plist)
        except (OSError, RuntimeError, ValueError) as error:
            _json({"passed": False, "error_code": "daemon_lifecycle_failed", "detail": str(error)})
            return 2
        _json({"passed": True, **asdict(result)})
        return 0 if arguments.command != "daemon-status" or result.running else 1
    if arguments.command == "execution-plan-preview":
        try:
            token = _read_private_token(arguments.session_token_file) if arguments.session_token_file else None
            result = fetch_execution_preview(arguments.url, session_token=token, timeout=arguments.timeout)
        except (OSError, ValueError, http.client.HTTPException):
            _json({"error_code": "execution_preview_failed"})
            return 2
        _json(result)
        return 0 if result["available"] else 1
    if arguments.command == "memory-activity":
        from .memory_activity import measure_memory_activity
        if not math.isfinite(arguments.interval) or not 0.1 <= arguments.interval <= 5:
            print("vllm-apple: memory activity interval must be between 0.1 and 5 seconds", file=sys.stderr)
            return 2
        result = measure_memory_activity(arguments.interval)
        _json(result)
        return 0 if result["available"] else 1
    if arguments.command == "hardware":
        _json(detect_hardware().to_dict())
        return 0
    if arguments.command == "generative-candidates":
        _json({"schema_version": 1, "candidates": [item.to_dict() for item in list_generative_candidates()]})
        return 0
    if arguments.command == "inspect-generative-artifact":
        try:
            report = inspect_generative_artifact(arguments.model)
        except (OSError, ValueError) as error:
            _json(
                {
                    "inspectable": False,
                    "error_code": "generative_artifact_inspection_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["inspectable"] else 1
    if arguments.command == "generative-qualification-plan":
        try:
            plan = build_generative_qualification_plan(
                candidate_id=arguments.candidate,
                artifact_bytes=arguments.artifact_bytes,
                estimated_resident_bytes=arguments.resident_bytes,
                hardware=detect_hardware(),
                target=arguments.target,
                quantization=arguments.quantization,
                components=tuple(arguments.component),
                width=arguments.width,
                height=arguments.height,
                frames=arguments.frames,
                steps=arguments.steps,
                batch_size=arguments.batch_size,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "eligible": False,
                    "error_code": "generative_qualification_plan_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(plan.to_dict())
        return 0 if plan.eligible else 1
    if arguments.command == "diffusers-generative-readiness":
        try:
            report = inspect_diffusers_generative_readiness(arguments.python)
        except (OSError, ValueError) as error:
            _json(
                {
                    "ready": False,
                    "error_code": "diffusers_generative_readiness_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["ready"] else 1
    if arguments.command == "qwen-image-2.1-residency-plan":
        try:
            artifact = inspect_generative_artifact(arguments.model)
            report = build_qwen_image_21_residency_plan(
                artifact,
                detect_hardware(),
                target_bits=arguments.target_bits,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "eligible_for_generation": False,
                    "error_code": "qwen_image_21_residency_plan_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0
    if arguments.command == "qwen-image-2.1-torchao-readiness":
        try:
            report = inspect_qwen_image_21_torchao_readiness(arguments.python)
        except (OSError, ValueError) as error:
            _json(
                {
                    "conversion_ready": False,
                    "mps_runtime_ready": False,
                    "error_code": "qwen_image_21_torchao_readiness_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["conversion_ready"] else 1
    if arguments.command == "qwen-image-2.1-conversion-plan":
        try:
            artifact = inspect_generative_artifact(arguments.model)
            readiness = inspect_qwen_image_21_torchao_readiness(arguments.python)
            report = build_qwen_image_21_conversion_plan(
                artifact,
                detect_hardware(),
                source=arguments.model,
                output=arguments.output,
                conversion_ready=readiness["conversion_ready"],
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "eligible": False,
                    "error_code": "qwen_image_21_conversion_plan_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["eligible"] else 1
    if arguments.command == "qwen-image-2.1-streaming-conversion-plan":
        try:
            artifact = inspect_generative_artifact(arguments.model)
            readiness = inspect_qwen_image_21_torchao_readiness(arguments.python)
            report = build_qwen_image_21_streaming_conversion_plan(
                artifact,
                detect_hardware(),
                source=arguments.model,
                output=arguments.output,
                conversion_ready=readiness["conversion_ready"],
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "eligible": False,
                    "error_code": "qwen_image_21_streaming_conversion_plan_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["eligible"] else 1
    if arguments.command == "qwen-image-2.1-convert":
        try:
            artifact = inspect_generative_artifact(arguments.model)
            readiness = inspect_qwen_image_21_torchao_readiness(arguments.python)
            plan = build_qwen_image_21_streaming_conversion_plan(
                artifact,
                detect_hardware(),
                source=arguments.model,
                output=arguments.output,
                conversion_ready=readiness["conversion_ready"],
            )
            if not plan["eligible"]:
                _json({"passed": False, "started": False, "plan": plan})
                return 1
            report = run_qwen_image_21_conversion_worker(
                arguments.python,
                arguments.model,
                arguments.output,
                timeout_seconds=arguments.timeout,
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json(
                {
                    "passed": False,
                    "error_code": "qwen_image_21_conversion_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json({"passed": True, "started": True, "plan": plan, "conversion": report})
        return 0
    if arguments.command == "diffusers-video-readiness":
        try:
            report = inspect_diffusers_video_readiness(
                arguments.python, model=arguments.model,
                candidate_id=arguments.candidate, mode=arguments.mode,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "ready": False,
                    "error_code": "diffusers_video_readiness_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["ready"] else 1
    if arguments.command == "mlx-gen-video-readiness":
        try:
            report = inspect_mlx_gen_video_readiness(
                arguments.python, model=arguments.model
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "ready": False,
                    "error_code": "mlx_gen_video_readiness_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["ready"] else 1
    if arguments.command == "mlx-gen-video-qualification":
        try:
            readiness = inspect_mlx_gen_video_readiness(
                arguments.python, model=arguments.model
            )
            if not readiness["ready"]:
                raise ValueError("MLX-Gen Wan backend or artifact did not pass readiness")
            artifact = readiness["artifact"]
            if arguments.resident_auto:
                resident_bytes = estimate_mlx_gen_video_resident_bytes(
                    artifact, width=640, height=384, frames=arguments.frames
                )
            elif arguments.resident_bytes is not None:
                resident_bytes = arguments.resident_bytes
            else:
                if not math.isfinite(arguments.resident_gib) or arguments.resident_gib <= 0:
                    raise ValueError("resident GiB must be finite and positive")
                resident_bytes = int(arguments.resident_gib * GIB)
            hardware = detect_hardware()
            plan = build_generative_qualification_plan(
                candidate_id="wan2.2-ti2v-5b",
                artifact_bytes=artifact["artifact_bytes"],
                estimated_resident_bytes=resident_bytes,
                hardware=hardware,
                target=arguments.model.parent,
                quantization="int8",
                components=qualification_components_from_inspection(
                    artifact, resident_bytes
                ),
                frames=arguments.frames,
                batch_size=1,
            )
            integrity = build_model_integrity_manifest(arguments.model)
            provenance = GenerativeEvaluationProvenance(
                hardware.platform,
                hardware.architecture,
                hardware.soc,
                hardware.gpu_core_count,
                hardware.memory.total_bytes,
                "mlx-gen",
                readiness["mlx_gen_version"],
                artifact["artifact_format"],
                artifact["artifact_bytes"],
                "int8",
                artifact.get("license"),
                artifact.get("base_model"),
                integrity["root_sha256"],
            )
            if not plan.initial_profile:
                if arguments.baseline_report is None:
                    raise ValueError("promoted video profile requires --baseline-report")
                baseline = load_generative_evaluation_report(
                    arguments.baseline_report, expected_provenance=provenance
                )
                if not baseline.passed:
                    raise ValueError("video promotion baseline did not pass")
                shapes = {
                    (sample.output_width, sample.output_height, sample.output_frames)
                    for sample in baseline.samples
                }
                if len(shapes) != 1:
                    raise ValueError("video promotion baseline shapes are inconsistent")
                width, height, frames = shapes.pop()
                baseline_evidence = GenerativeBaselineEvidence(
                    baseline.candidate_id,
                    baseline.plan_sha256,
                    baseline.sample_count,
                    width,
                    height,
                    frames,
                    tuple(sample.memory_pressure for sample in baseline.samples),
                )
                if frames == plan.frames:
                    if arguments.promotion_parent_report is None:
                        raise ValueError(
                            "same-frame stability promotion requires "
                            "--promotion-parent-report"
                        )
                    parent = load_generative_evaluation_report(
                        arguments.promotion_parent_report,
                        expected_provenance=provenance,
                    )
                    if not parent.passed:
                        raise ValueError("video promotion parent did not pass")
                    parent_shapes = {
                        (sample.output_width, sample.output_height, sample.output_frames)
                        for sample in parent.samples
                    }
                    if len(parent_shapes) != 1:
                        raise ValueError("video promotion parent shapes are inconsistent")
                    parent_width, parent_height, parent_frames = parent_shapes.pop()
                    promote_generative_frame_plan(
                        plan,
                        baseline_candidate_id=parent.candidate_id,
                        baseline_plan_sha256=parent.plan_sha256,
                        baseline_sample_count=parent.sample_count,
                        baseline_width=parent_width,
                        baseline_height=parent_height,
                        baseline_frames=parent_frames,
                        baseline_memory_pressures=tuple(
                            sample.memory_pressure for sample in parent.samples
                        ),
                    )
                    plan = promote_generative_sample_count_plan(
                        plan,
                        baseline_candidate_id=baseline_evidence.candidate_id,
                        baseline_plan_sha256=baseline_evidence.plan_sha256,
                        baseline_sample_count=baseline_evidence.sample_count,
                        baseline_width=baseline_evidence.width,
                        baseline_height=baseline_evidence.height,
                        baseline_frames=baseline_evidence.frames,
                        baseline_memory_pressures=baseline_evidence.memory_pressures,
                        target_sample_count=arguments.samples,
                    )
                else:
                    if frames == plan.candidate.initial_frames:
                        plan = promote_generative_frame_plan(
                            plan,
                            baseline_candidate_id=baseline_evidence.candidate_id,
                            baseline_plan_sha256=baseline_evidence.plan_sha256,
                            baseline_sample_count=baseline_evidence.sample_count,
                            baseline_width=baseline_evidence.width,
                            baseline_height=baseline_evidence.height,
                            baseline_frames=baseline_evidence.frames,
                            baseline_memory_pressures=baseline_evidence.memory_pressures,
                        )
                    else:
                        if arguments.promotion_parent_report is None:
                            raise ValueError(
                                "chained frame promotion requires --promotion-parent-report"
                            )
                        parent = load_generative_evaluation_report(
                            arguments.promotion_parent_report,
                            expected_provenance=provenance,
                        )
                        if not parent.passed:
                            raise ValueError("video promotion parent did not pass")
                        parent_shapes = {
                            (sample.output_width, sample.output_height, sample.output_frames)
                            for sample in parent.samples
                        }
                        if len(parent_shapes) != 1:
                            raise ValueError("video promotion parent shapes are inconsistent")
                        parent_width, parent_height, parent_frames = parent_shapes.pop()
                        parent_evidence = GenerativeBaselineEvidence(
                            parent.candidate_id, parent.plan_sha256, parent.sample_count,
                            parent_width, parent_height, parent_frames,
                            tuple(sample.memory_pressure for sample in parent.samples),
                        )
                        plan = promote_generative_chained_frame_plan(
                            plan,
                            stability_baseline=baseline_evidence,
                            initial_baseline=parent_evidence,
                        )
            if not plan.eligible:
                admission = plan.artifact_admission
                raise ValueError(
                    "load-before-admission rejected: "
                    f"estimated_resident_bytes={admission.estimated_resident_bytes}, "
                    f"memory_hard_ceiling_bytes={admission.memory_hard_ceiling_bytes}, "
                    f"fits_disk={admission.fits_disk}, fits_memory={admission.fits_memory}"
                )
            report = run_generative_qualification(
                plan,
                workspace_root=arguments.workspace_root,
                model_root=arguments.model,
                private_root=arguments.private_root,
                report_path=arguments.report,
                prompt=(
                    "A small friendly robot walking through a clean workshop, "
                    "steady camera, soft natural light"
                ),
                sample_count=arguments.samples,
                worker_command=(
                    str(arguments.python.expanduser().absolute()),
                    "-m",
                    "vllm_apple.mlx_gen_video_generation_worker",
                ),
                provenance=provenance,
                mode="text-to-video",
                timeout_seconds=arguments.timeout,
                recovery_timeout_seconds=arguments.recovery_timeout,
                recovery_poll_seconds=arguments.recovery_poll,
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json(
                {
                    "passed": False,
                    "error_code": "mlx_gen_video_qualification_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report.to_dict())
        return 0 if report.passed else 1
    if arguments.command == "diffusers-image-qualification":
        try:
            readiness = inspect_diffusers_generative_readiness(arguments.python)
            candidate_readiness = readiness.get("candidates", {}).get("qwen-image-2.1", {})
            if not candidate_readiness.get("ready"):
                raise ValueError("Qwen-Image-2.1 Diffusers pipeline did not pass readiness")
            artifact = inspect_generative_artifact(arguments.model)
            if artifact.get("artifact_format") != "diffusers":
                raise ValueError("Qwen-Image-2.1 artifact must use Diffusers format")
            if artifact.get("pipeline_class") != "QwenImage21Pipeline":
                raise ValueError("artifact pipeline must be QwenImage21Pipeline")
            if not artifact.get("inspectable"):
                raise ValueError("Qwen-Image-2.1 artifact did not pass load-free inspection")
            if (
                arguments.disk_offload
                and artifact.get("quantization", {}).get("method") == "torchao"
            ):
                raise ValueError(
                    "TorchAO quantized tensors do not support Diffusers disk offload"
                )
            if arguments.two_phase and (arguments.mode != "text-to-image" or arguments.disk_offload):
                raise ValueError("two-phase requires text-to-image without disk offload")
            if arguments.resident_bytes is not None:
                resident_bytes = arguments.resident_bytes
            elif arguments.resident_gib is not None:
                if not math.isfinite(arguments.resident_gib) or arguments.resident_gib <= 0:
                    raise ValueError("resident GiB must be finite and positive")
                resident_bytes = int(arguments.resident_gib * GIB)
            else:
                resident_bytes = estimate_qwen_image_21_resident_bytes(
                    artifact,
                    width=arguments.width,
                    height=arguments.height,
                    component_staged=True,
                    image_edit=arguments.mode == "image-edit",
                )
            bits = artifact.get("quantization", {}).get("bits")
            quantization = f"int{bits}" if bits in {4, 8} else "none"
            hardware = detect_hardware()
            plan = build_generative_qualification_plan(
                candidate_id="qwen-image-2.1",
                artifact_bytes=artifact["artifact_bytes"],
                estimated_resident_bytes=resident_bytes,
                hardware=hardware,
                target=arguments.model.parent,
                quantization=quantization,
                components=qualification_components_from_inspection(
                    artifact, resident_bytes
                ),
                width=arguments.width,
                height=arguments.height,
                steps=arguments.steps,
                batch_size=1,
            )
            integrity = build_model_integrity_manifest(arguments.model)
            provenance = GenerativeEvaluationProvenance(
                hardware.platform,
                hardware.architecture,
                hardware.soc,
                hardware.gpu_core_count,
                hardware.memory.total_bytes,
                "diffusers",
                readiness["diffusers_version"],
                artifact["artifact_format"],
                artifact["artifact_bytes"],
                quantization,
                artifact.get("license"),
                artifact.get("base_model"),
                integrity["root_sha256"],
            )
            if arguments.baseline_report is not None:
                baseline = load_generative_evaluation_report(
                    arguments.baseline_report,
                    expected_provenance=provenance,
                )
                if not baseline.passed:
                    raise ValueError("generative image baseline did not pass")
                shapes = {
                    (sample.output_width, sample.output_height, sample.output_frames)
                    for sample in baseline.samples
                }
                if len(shapes) != 1:
                    raise ValueError("generative image baseline shapes are inconsistent")
                baseline_width, baseline_height, baseline_frames = shapes.pop()
                promotion_arguments = {
                    "baseline_candidate_id": baseline.candidate_id,
                    "baseline_plan_sha256": baseline.plan_sha256,
                    "baseline_sample_count": baseline.sample_count,
                    "baseline_width": baseline_width,
                    "baseline_height": baseline_height,
                    "baseline_frames": baseline_frames,
                    "baseline_memory_pressures": tuple(
                        sample.memory_pressure for sample in baseline.samples
                    ),
                }
                same_shape = (baseline_width, baseline_height, baseline_frames) == (
                    plan.width, plan.height, plan.frames
                )
                if arguments.promotion_parent_report is not None:
                    parent = load_generative_evaluation_report(
                        arguments.promotion_parent_report,
                        expected_provenance=provenance,
                    )
                    if not parent.passed:
                        raise ValueError("generative promotion parent did not pass")
                    parent_shapes = {
                        (sample.output_width, sample.output_height, sample.output_frames)
                        for sample in parent.samples
                    }
                    if len(parent_shapes) != 1:
                        raise ValueError("generative promotion parent shapes are inconsistent")
                    parent_width, parent_height, parent_frames = parent_shapes.pop()
                    parent_evidence = GenerativeBaselineEvidence(
                        parent.candidate_id, parent.plan_sha256, parent.sample_count,
                        parent_width, parent_height, parent_frames,
                        tuple(sample.memory_pressure for sample in parent.samples),
                    )
                    baseline_evidence = GenerativeBaselineEvidence(
                        baseline.candidate_id, baseline.plan_sha256, baseline.sample_count,
                        baseline_width, baseline_height, baseline_frames,
                        tuple(sample.memory_pressure for sample in baseline.samples),
                    )
                    if same_shape:
                        plan = promote_generative_chained_sample_count_plan(
                            plan, stability_baseline=baseline_evidence,
                            initial_baseline=parent_evidence,
                            target_sample_count=arguments.samples,
                        )
                    else:
                        plan = promote_generative_chained_resolution_plan(
                            plan, stability_baseline=baseline_evidence,
                            initial_baseline=parent_evidence,
                        )
                elif same_shape:
                    raise ValueError(
                        "same-shape stability promotion requires --promotion-parent-report"
                    )
                else:
                    plan = promote_generative_resolution_plan(plan, **promotion_arguments)
            elif arguments.promotion_parent_report is not None:
                raise ValueError("--promotion-parent-report requires --baseline-report")
            if not plan.eligible:
                admission = plan.artifact_admission
                raise ValueError(
                    "load-before-admission rejected: "
                    f"estimated_resident_bytes={admission.estimated_resident_bytes}, "
                    f"memory_hard_ceiling_bytes={admission.memory_hard_ceiling_bytes}, "
                    f"fits_disk={admission.fits_disk}, fits_memory={admission.fits_memory}, "
                    f"issues={','.join(plan.issues)}"
                )
            report = run_generative_qualification(
                plan,
                workspace_root=arguments.workspace_root,
                model_root=arguments.model,
                private_root=arguments.private_root,
                report_path=arguments.report,
                prompt=(
                    "A small friendly robot in a clean workshop, soft natural light, "
                    "high detail"
                ),
                sample_count=arguments.samples,
                worker_command=(
                    str(arguments.python.expanduser().absolute()),
                    "-m",
                    "vllm_apple.diffusers_generation_worker",
                ),
                provenance=provenance,
                mode=arguments.mode,
                input_image_path=arguments.input_image,
                timeout_seconds=arguments.timeout,
                recovery_timeout_seconds=arguments.recovery_timeout,
                recovery_poll_seconds=arguments.recovery_poll,
                disk_offload=arguments.disk_offload,
                phase_encoder_command=(
                    str(arguments.python.expanduser().absolute()), "-m",
                    "vllm_apple.qwen_image_21_phase_handoff",
                ) if arguments.two_phase else None,
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json(
                {
                    "passed": False,
                    "error_code": "diffusers_image_qualification_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report.to_dict())
        return 0 if report.passed else 1
    if arguments.command == "diffusers-video-qualification":
        try:
            readiness = inspect_diffusers_video_readiness(
                arguments.python, model=arguments.model,
                candidate_id=arguments.candidate, mode=arguments.mode,
            )
            if not readiness["ready"]:
                raise ValueError("Diffusers video backend or artifact did not pass readiness")
            if arguments.resident_bytes is not None:
                resident_bytes = arguments.resident_bytes
            else:
                if not math.isfinite(arguments.resident_gib) or arguments.resident_gib <= 0:
                    raise ValueError("resident GiB must be finite and positive")
                resident_bytes = int(arguments.resident_gib * GIB)
            artifact = readiness["artifact"]
            bits = artifact.get("quantization", {}).get("bits")
            quantization = f"int{bits}" if bits in {4, 8} else "none"
            hardware = detect_hardware()
            plan = build_generative_qualification_plan(
                candidate_id=readiness["candidate_id"],
                artifact_bytes=artifact["artifact_bytes"],
                estimated_resident_bytes=resident_bytes,
                hardware=hardware,
                target=arguments.model.parent,
                quantization=quantization,
                components=qualification_components_from_inspection(
                    artifact, resident_bytes
                ),
                batch_size=1,
            )
            if not plan.eligible:
                admission = plan.artifact_admission
                raise ValueError(
                    "load-before-admission rejected: "
                    f"estimated_resident_bytes={admission.estimated_resident_bytes}, "
                    f"memory_hard_ceiling_bytes={admission.memory_hard_ceiling_bytes}, "
                    f"fits_disk={admission.fits_disk}, fits_memory={admission.fits_memory}"
                )
            integrity = build_model_integrity_manifest(arguments.model)
            provenance = GenerativeEvaluationProvenance(
                hardware.platform,
                hardware.architecture,
                hardware.soc,
                hardware.gpu_core_count,
                hardware.memory.total_bytes,
                "diffusers",
                readiness["diffusers_version"],
                artifact["artifact_format"],
                artifact["artifact_bytes"],
                quantization,
                artifact.get("license"),
                artifact.get("base_model"),
                integrity["root_sha256"],
            )
            report = run_generative_qualification(
                plan,
                workspace_root=arguments.workspace_root,
                model_root=arguments.model,
                private_root=arguments.private_root,
                report_path=arguments.report,
                prompt=(
                    "A small friendly robot walking through a clean workshop, "
                    "steady camera, soft natural light"
                ),
                sample_count=arguments.samples,
                worker_command=(
                    str(arguments.python.expanduser().absolute()),
                    "-m",
                    "vllm_apple.diffusers_video_generation_worker",
                ),
                provenance=provenance,
                mode=arguments.mode,
                input_image_path=arguments.input_image,
                timeout_seconds=arguments.timeout,
                recovery_timeout_seconds=arguments.recovery_timeout,
                recovery_poll_seconds=arguments.recovery_poll,
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json(
                {
                    "passed": False,
                    "error_code": "diffusers_video_qualification_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report.to_dict())
        return 0 if report.passed else 1
    if arguments.command == "mflux-generative-readiness":
        try:
            report = inspect_mflux_generative_readiness(
                arguments.python,
                model=arguments.model,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "ready": False,
                    "error_code": "mflux_generative_readiness_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["ready"] else 1
    if arguments.command == "mflux-image-qualification":
        try:
            readiness = inspect_mflux_generative_readiness(
                arguments.python, model=arguments.model
            )
            candidate = readiness.get("candidates", {}).get("qwen-image-2512", {})
            if not candidate.get("ready"):
                raise ValueError("MFLUX Qwen-Image backend or artifact did not pass readiness")
            artifact = readiness["artifact"]
            bits = artifact.get("quantization", {}).get("bits")
            if bits != 4:
                raise ValueError("MFLUX Qwen-Image qualification requires a 4-bit artifact")
            if arguments.resident_bytes is not None:
                resident_bytes = arguments.resident_bytes
            else:
                if not math.isfinite(arguments.resident_gib) or arguments.resident_gib <= 0:
                    raise ValueError("resident GiB must be finite and positive")
                resident_bytes = int(arguments.resident_gib * GIB)
            hardware = detect_hardware()
            plan = build_generative_qualification_plan(
                candidate_id="qwen-image-2512",
                artifact_bytes=artifact["artifact_bytes"],
                estimated_resident_bytes=resident_bytes,
                hardware=hardware,
                target=arguments.model.parent,
                quantization="int4",
                components=qualification_components_from_inspection(
                    artifact, resident_bytes
                ),
                width=arguments.width,
                height=arguments.height,
                steps=arguments.steps,
                batch_size=1,
            )
            if not plan.eligible:
                admission = plan.artifact_admission
                raise ValueError(
                    "load-before-admission rejected: "
                    f"estimated_resident_bytes={admission.estimated_resident_bytes}, "
                    f"memory_hard_ceiling_bytes={admission.memory_hard_ceiling_bytes}, "
                    f"fits_disk={admission.fits_disk}, fits_memory={admission.fits_memory}"
                )
            integrity = build_model_integrity_manifest(arguments.model)
            provenance = GenerativeEvaluationProvenance(
                hardware.platform, hardware.architecture, hardware.soc,
                hardware.gpu_core_count, hardware.memory.total_bytes,
                "mflux", readiness["mflux_version"], artifact["artifact_format"],
                artifact["artifact_bytes"], "int4", artifact.get("license"),
                artifact.get("base_model"), integrity["root_sha256"],
            )
            report = run_generative_qualification(
                plan,
                workspace_root=arguments.workspace_root,
                model_root=arguments.model,
                private_root=arguments.private_root,
                report_path=arguments.report,
                prompt=(
                    "A small friendly robot examining a glowing Apple Silicon chip, "
                    "clean studio illustration"
                ),
                sample_count=arguments.samples,
                worker_command=(
                    str(arguments.python.expanduser().absolute()), "-m",
                    "vllm_apple.mflux_generation_worker",
                ),
                provenance=provenance,
                mode="text-to-image",
                timeout_seconds=arguments.timeout,
                recovery_timeout_seconds=arguments.recovery_timeout,
                recovery_poll_seconds=arguments.recovery_poll,
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json({
                "passed": False,
                "error_code": "mflux_image_qualification_failed",
                "detail": str(error),
            })
            return 2
        _json(report.to_dict())
        return 0 if report.passed else 1
    if arguments.command == "mlx-gen-generative-readiness":
        try:
            report = inspect_mlx_gen_generative_readiness(
                arguments.python,
                model=arguments.model,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "ready": False,
                    "error_code": "mlx_gen_generative_readiness_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report)
        return 0 if report["ready"] else 1
    if arguments.command == "mlx-gen-image-qualification":
        try:
            artifact = inspect_generative_artifact(arguments.model)
            readiness = inspect_mlx_gen_generative_readiness(
                arguments.python,
                model=arguments.model,
            )
            if not readiness["ready"]:
                raise ValueError("MLX-Gen backend or artifact did not pass readiness")
            candidate_id = readiness["candidate_id"]
            candidate_id = select_mlx_gen_qualification_candidate(
                candidate_id,
                arguments.mlx_cache_limit_gb,
                blockwise_residency=arguments.blockwise_residency,
                attention_query_chunk_size=arguments.attention_query_chunk_size,
                mlp_sequence_chunk_size=arguments.mlp_sequence_chunk_size,
            )
            if candidate_id not in {
                "flux2-klein-9b-base",
                "flux2-klein-9b-base-low-cache",
                "flux2-klein-9b-base-blockwise",
                "flux2-klein-9b-base-attention-chunked",
                "flux2-klein-9b-base-mlp-chunked",
                "z-image-turbo-mlx-4bit",
            }:
                raise ValueError("formal MLX-Gen qualification does not support this candidate")
            if arguments.resident_bytes is not None:
                resident_bytes = arguments.resident_bytes
            else:
                if not math.isfinite(arguments.resident_gib) or arguments.resident_gib <= 0:
                    raise ValueError("resident GiB must be finite and positive")
                resident_bytes = int(arguments.resident_gib * GIB)
            hardware = detect_hardware()
            quantization_bits = artifact.get("quantization", {}).get("bits")
            quantization = f"int{quantization_bits}"
            steps = arguments.steps
            if steps is None:
                steps = 9 if candidate_id == "z-image-turbo-mlx-4bit" else 20
            if candidate_id == "z-image-turbo-mlx-4bit" and steps < 2:
                raise ValueError("MLX-Gen Z-Image Turbo requires at least two inference steps")
            plan = build_generative_qualification_plan(
                candidate_id=candidate_id,
                artifact_bytes=artifact["artifact_bytes"],
                estimated_resident_bytes=resident_bytes,
                hardware=hardware,
                target=arguments.model.parent,
                quantization=quantization,
                components=qualification_components_from_inspection(artifact, resident_bytes),
                width=arguments.width,
                height=arguments.height,
                steps=steps,
                batch_size=1,
            )
            provenance = GenerativeEvaluationProvenance(
                hardware.platform,
                hardware.architecture,
                hardware.soc,
                hardware.gpu_core_count,
                hardware.memory.total_bytes,
                "mlx-gen",
                readiness["mlx_gen_version"],
                artifact["artifact_format"],
                artifact["artifact_bytes"],
                quantization,
                artifact.get("license"),
                artifact.get("base_model"),
            )
            if not plan.initial_profile:
                if arguments.baseline_report is None:
                    raise ValueError("promoted profile requires --baseline-report")
                baseline = load_generative_evaluation_report(
                    arguments.baseline_report,
                    expected_provenance=provenance,
                )
                if not baseline.passed:
                    raise ValueError("generative baseline did not pass")
                baseline_shapes = {
                    (sample.output_width, sample.output_height, sample.output_frames)
                    for sample in baseline.samples
                }
                if len(baseline_shapes) != 1:
                    raise ValueError("generative baseline output shapes are inconsistent")
                baseline_width, baseline_height, baseline_frames = baseline_shapes.pop()
                baseline_evidence = GenerativeBaselineEvidence(
                    baseline.candidate_id,
                    baseline.plan_sha256,
                    baseline.sample_count,
                    baseline_width,
                    baseline_height,
                    baseline_frames,
                    tuple(sample.memory_pressure for sample in baseline.samples),
                )
                if (baseline_width, baseline_height, baseline_frames) == (
                    plan.width,
                    plan.height,
                    plan.frames,
                ):
                    if arguments.promotion_parent_report is None:
                        raise ValueError(
                            "same-shape stability promotion requires --promotion-parent-report"
                        )
                    parent = load_generative_evaluation_report(
                        arguments.promotion_parent_report,
                        expected_provenance=provenance,
                    )
                    if not parent.passed:
                        raise ValueError("generative promotion parent did not pass")
                    parent_shapes = {
                        (sample.output_width, sample.output_height, sample.output_frames)
                        for sample in parent.samples
                    }
                    if len(parent_shapes) != 1:
                        raise ValueError("generative promotion parent shapes are inconsistent")
                    parent_width, parent_height, parent_frames = parent_shapes.pop()
                    parent_evidence = GenerativeBaselineEvidence(
                        parent.candidate_id,
                        parent.plan_sha256,
                        parent.sample_count,
                        parent_width,
                        parent_height,
                        parent_frames,
                        tuple(sample.memory_pressure for sample in parent.samples),
                    )
                    promote_generative_resolution_plan(
                        plan,
                        baseline_candidate_id=parent_evidence.candidate_id,
                        baseline_plan_sha256=parent_evidence.plan_sha256,
                        baseline_sample_count=parent_evidence.sample_count,
                        baseline_width=parent_evidence.width,
                        baseline_height=parent_evidence.height,
                        baseline_frames=parent_evidence.frames,
                        baseline_memory_pressures=parent_evidence.memory_pressures,
                    )
                    plan = promote_generative_sample_count_plan(
                        plan,
                        baseline_candidate_id=baseline_evidence.candidate_id,
                        baseline_plan_sha256=baseline_evidence.plan_sha256,
                        baseline_sample_count=baseline_evidence.sample_count,
                        baseline_width=baseline_evidence.width,
                        baseline_height=baseline_evidence.height,
                        baseline_frames=baseline_evidence.frames,
                        baseline_memory_pressures=baseline_evidence.memory_pressures,
                        target_sample_count=arguments.samples,
                    )
                elif (baseline_width, baseline_height, baseline_frames) != (
                    plan.candidate.initial_width,
                    plan.candidate.initial_height,
                    plan.candidate.initial_frames,
                ):
                    if arguments.promotion_parent_report is None:
                        raise ValueError(
                            "second resolution promotion requires --promotion-parent-report"
                        )
                    initial_root = load_generative_evaluation_report(
                        arguments.promotion_parent_report,
                        expected_provenance=provenance,
                    )
                    if not initial_root.passed:
                        raise ValueError("generative promotion chain contains a failed report")

                    def evidence_for(report):
                        shapes = {
                            (sample.output_width, sample.output_height, sample.output_frames)
                            for sample in report.samples
                        }
                        if len(shapes) != 1:
                            raise ValueError("generative promotion chain shapes are inconsistent")
                        width, height, frames = shapes.pop()
                        return GenerativeBaselineEvidence(
                            report.candidate_id,
                            report.plan_sha256,
                            report.sample_count,
                            width,
                            height,
                            frames,
                            tuple(sample.memory_pressure for sample in report.samples),
                        )

                    plan = promote_generative_chained_resolution_plan(
                        plan,
                        stability_baseline=baseline_evidence,
                        initial_baseline=evidence_for(initial_root),
                    )
                else:
                    plan = promote_generative_resolution_plan(
                        plan,
                        baseline_candidate_id=baseline_evidence.candidate_id,
                        baseline_plan_sha256=baseline_evidence.plan_sha256,
                        baseline_sample_count=baseline_evidence.sample_count,
                        baseline_width=baseline_evidence.width,
                        baseline_height=baseline_evidence.height,
                        baseline_frames=baseline_evidence.frames,
                        baseline_memory_pressures=baseline_evidence.memory_pressures,
                    )
            if not plan.eligible:
                admission = plan.artifact_admission
                raise ValueError(
                    "load-before-admission rejected: "
                    f"estimated_resident_bytes={admission.estimated_resident_bytes}, "
                    f"memory_hard_ceiling_bytes={admission.memory_hard_ceiling_bytes}, "
                    f"fits_disk={admission.fits_disk}, fits_memory={admission.fits_memory}"
                )
            backend_python = str(arguments.python.expanduser().absolute())
            report = run_generative_qualification(
                plan,
                workspace_root=arguments.workspace_root,
                model_root=arguments.model,
                private_root=arguments.private_root,
                report_path=arguments.report,
                prompt=(
                    "A small friendly robot examining a glowing Apple Silicon chip on a clean "
                    "wooden desk, playful cinematic illustration"
                ),
                sample_count=arguments.samples,
                worker_command=(
                    backend_python,
                    "-m",
                    "vllm_apple.mlx_gen_generation_worker",
                ),
                provenance=provenance,
                timeout_seconds=arguments.timeout,
                recovery_timeout_seconds=arguments.recovery_timeout,
                recovery_poll_seconds=arguments.recovery_poll,
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json(
                {
                    "passed": False,
                    "error_code": "mlx_gen_image_qualification_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(report.to_dict())
        return 0 if report.passed else 1
    if arguments.command == "generative-report-verify":
        try:
            artifact = inspect_generative_artifact(arguments.model)
            readiness = inspect_mlx_gen_generative_readiness(
                arguments.python,
                model=arguments.model,
            )
            if not readiness["ready"]:
                raise ValueError("MLX-Gen backend or artifact did not pass readiness")
            hardware = detect_hardware()
            bits = artifact.get("quantization", {}).get("bits")
            provenance = GenerativeEvaluationProvenance(
                hardware.platform,
                hardware.architecture,
                hardware.soc,
                hardware.gpu_core_count,
                hardware.memory.total_bytes,
                "mlx-gen",
                readiness["mlx_gen_version"],
                artifact["artifact_format"],
                artifact["artifact_bytes"],
                f"int{bits}",
                artifact.get("license"),
                artifact.get("base_model"),
            )
            report = load_generative_evaluation_report(
                arguments.report,
                expected_provenance=provenance,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "verified": False,
                    "error_code": "generative_report_verification_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(
            {
                "verified": True,
                "passed": report.passed,
                "candidate_id": report.candidate_id,
                "plan_sha256": report.plan_sha256,
                "sample_count": report.sample_count,
            }
        )
        return 0 if report.passed else 1
    if arguments.command == "artifact-admission":
        try:
            gib_values = tuple(
                value
                for value in (arguments.artifact_gib, arguments.resident_gib)
                if value is not None
            )
            if any(not math.isfinite(value) or value <= 0 or value > 16_384 for value in gib_values):
                raise ValueError("artifact and resident sizes must be between 0 and 16384 GiB")
            byte_values = tuple(
                value
                for value in (arguments.artifact_bytes, arguments.resident_bytes)
                if value is not None
            )
            if any(value <= 0 or value > 16_384 * GIB for value in byte_values):
                raise ValueError("artifact and resident byte sizes are outside the supported range")
            artifact_bytes = arguments.artifact_bytes
            if artifact_bytes is None:
                artifact_bytes = math.ceil(arguments.artifact_gib * GIB)
            resident_bytes = arguments.resident_bytes
            if resident_bytes is None:
                resident_bytes = math.ceil(arguments.resident_gib * GIB)
            admission = assess_artifact_admission_for_path(
                model=arguments.model,
                artifact_bytes=artifact_bytes,
                estimated_resident_bytes=resident_bytes,
                hardware=detect_hardware(),
                target=arguments.target,
                staging_factor=arguments.staging_factor,
            )
        except (OSError, ValueError) as error:
            _json(
                {
                    "eligible": False,
                    "error_code": "artifact_admission_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(admission.to_dict())
        return 0 if admission.eligible else 1
    if arguments.command == "doctor":
        report = inspect_backend(arguments.backend_executable)
        _json(report.to_dict())
        return 0 if report.compatible else 1
    if arguments.command == "vision-smoke":
        try:
            result = run_vision_smoke(PhaseProbeConfig(
                base_url=arguments.url, model=arguments.model,
                hardware_fingerprint="vision-smoke", samples=1,
            ))
            if arguments.output is not None:
                save_qualification_report(result, arguments.output)
        except (ValueError, OSError, RuntimeError) as error:
            result = {"passed": False, "qualification": False,
                      "model": arguments.model, "error_code": "vision_smoke_failed",
                      "cause_code": getattr(error, "code", "probe_failed"), "detail": str(error)}
            if arguments.output is not None:
                try:
                    save_qualification_report(result, arguments.output)
                except OSError:
                    result["report_saved"] = False
            _json(result)
            return 2
        _json(result)
        return 0 if result["passed"] else 1
    if arguments.command == "rag":
        try:
            with arguments.input.open("rb") as source:
                raw = source.read(MAX_INPUT_BYTES + 1)
            if len(raw) > MAX_INPUT_BYTES:
                raise ValueError("RAG input exceeds 1 MiB")
            payload = json.loads(raw)
            options = dict(model=arguments.model, max_source_bytes=arguments.max_source_bytes,
                           max_tokens=arguments.max_tokens, system_role=not arguments.no_system_role)
            if arguments.context_tokens is not None:
                if not arguments.url:
                    raise ValueError("--context-tokens requires --url for backend tokenization")
                options["context_tokens"] = arguments.context_tokens
            result = (answer_rag(payload, base_url=arguments.url, **options) if arguments.url
                      else prepare_rag(payload, **options))
        except (OSError, ValueError, http.client.HTTPException) as error:
            _json({"error_code": "rag_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0 if not arguments.url or result["status"] in {"references_valid", "abstained"} else 1
    if arguments.command == "inspect-architecture":
        try:
            if (arguments.backend is None) != (arguments.backend_executable is None):
                raise ValueError("backend name and executable must be provided together")
            report = inspect_architecture(arguments.model)
            if arguments.backend is not None:
                build = fingerprint_backend(arguments.backend_executable)
                if arguments.backend == "mlx_lm":
                    compatibility = inspect_mlx_lm_backend(arguments.backend_executable)
                    versions = {"mlx_lm": compatibility.mlx_lm_version}
                else:
                    compatibility = inspect_backend(arguments.backend_executable)
                    versions = {
                        "vllm": compatibility.vllm_version,
                        "vllm_metal": compatibility.vllm_metal_version,
                        "transformers": compatibility.transformers_version,
                    }
                attach_backend_capabilities(
                    report, name=arguments.backend, build_sha256=build,
                    versions=versions,
                    declared_features=compatibility.architecture_features,
                    probe_compatible=compatibility.compatible,
                    issues=compatibility.issues,
                )
        except (OSError, ModelInspectionError, ValueError) as error:
            _json({"error_code": "architecture_inspection_failed", "detail": str(error)})
            return 2
        _json(report)
        return 0 if report["structure_status"] == "described" else 1
    if arguments.command == "inspect-model":
        try:
            features = frozenset(arguments.features or ())
            if len(features) > 64 or any(not value or len(value) > 128 for value in features):
                raise ValueError("model feature declarations are invalid")
            report = build_model_recommendation(
                inspect_model(arguments.model),
                detect_hardware(),
                backend=arguments.backend,
                available_features=features,
                requested_modes=frozenset(arguments.modes or ("text",)),
                architecture_evidence=arguments.architecture_evidence,
                backend_executable=arguments.backend_executable,
                context_tokens=arguments.max_model_len,
                concurrency=arguments.max_concurrent_requests,
            )
        except (OSError, RuntimeError, ValueError) as error:
            _json({"runnable": False, "error_code": "model_inspection_failed", "detail": str(error)})
            return 2
        _json(report.to_dict())
        return 0 if report.runnable else 1
    if arguments.command == "fetch-model-metadata":
        try:
            metadata = fetch_hugging_face_metadata(
                arguments.model,
                revision=arguments.revision,
                timeout_seconds=arguments.timeout,
            )
        except (HuggingFaceMetadataError, ValueError) as error:
            _json(
                {
                    "fetched": False,
                    "error_code": "model_metadata_fetch_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(metadata.to_dict())
        return 0
    if arguments.command == "model-integrity-create":
        try:
            model_root = arguments.model.expanduser().resolve(strict=True)
            output = arguments.output.expanduser().resolve(strict=False)
            if output.is_relative_to(model_root):
                raise ModelIntegrityError("manifest must be stored outside the model tree")
            manifest = build_model_integrity_manifest(model_root)
            save_model_integrity_manifest(manifest, output)
        except (OSError, ModelIntegrityError) as error:
            _json({"passed": False, "error_code": "model_integrity_failed", "detail": str(error)})
            return 2
        _json({"passed": True, "root_sha256": manifest["root_sha256"]})
        return 0
    if arguments.command == "model-integrity-verify":
        try:
            signed_inputs = (
                arguments.signature,
                arguments.trusted_ca,
                arguments.expected_signer_sha256,
            )
            if any(value is not None for value in signed_inputs):
                if not all(value is not None for value in signed_inputs):
                    raise ModelIntegrityError("signed verification inputs must be provided together")
                manifest = verify_signed_model_integrity(
                    arguments.model,
                    arguments.manifest,
                    arguments.signature,
                    arguments.trusted_ca,
                    arguments.expected_signer_sha256,
                )
            else:
                manifest = verify_model_integrity(arguments.model, arguments.manifest)
        except (OSError, ModelIntegrityError) as error:
            _json({"passed": False, "error_code": "model_integrity_failed", "detail": str(error)})
            return 1
        _json({"passed": True, "root_sha256": manifest["root_sha256"]})
        return 0
    if arguments.command == "model-integrity-sign":
        try:
            output = sign_model_integrity_manifest(
                arguments.manifest,
                arguments.certificate,
                arguments.private_key,
                arguments.output,
            )
        except (OSError, ModelIntegrityError) as error:
            _json({"passed": False, "error_code": "model_integrity_signing_failed", "detail": str(error)})
            return 2
        _json({"passed": True, "signature": str(output)})
        return 0
    if arguments.command == "profile":
        profile = build_profile()
        if arguments.save:
            path = save_profile(profile, Path(arguments.output) if arguments.output else None)
            print(path)
        else:
            _json(profile.to_dict())
        return 0
    if arguments.command == "context":
        if arguments.model_memory_gb < 0 or arguments.workspace_gb < 0:
            raise SystemExit("memory values cannot be negative")
        hardware = detect_hardware()
        spec = ModelMemorySpec(
            model_id=arguments.model_id,
            weights_bytes=int(arguments.model_memory_gb * GIB),
            kv_bytes_per_token=arguments.kv_bytes_per_token,
            workspace_bytes=int(arguments.workspace_gb * GIB),
            model_max_context=arguments.model_max_context,
        )
        calibration = None
        if arguments.long_context_report is not None or arguments.auto_calibration:
            expected_hardware = (
                arguments.calibration_hardware_fingerprint
                or detect_apple_chip_profile().hardware_fingerprint
            )
            if arguments.auto_calibration:
                calibration, _ = discover_latest_kv_calibration(
                    expected_model_id=arguments.model_id,
                    expected_hardware_fingerprint=expected_hardware,
                    expected_backend=arguments.calibration_backend,
                    application_support=arguments.application_support,
                    safety_margin_ratio=arguments.calibration_margin,
                )
            else:
                calibration = load_kv_calibration(
                    arguments.long_context_report,
                    expected_model_id=arguments.model_id,
                    expected_hardware_fingerprint=expected_hardware,
                    expected_backend=arguments.calibration_backend,
                    safety_margin_ratio=arguments.calibration_margin,
                )
            spec = calibration.apply(spec)
        result = recommend_context(hardware.memory, spec).to_dict()
        if calibration is not None:
            result["kv_calibration"] = calibration.to_dict()
        _json(result)
        return 0
    if arguments.command == "execution-profile":
        profile = detect_apple_chip_profile(backend_executable=arguments.backend_executable)
        if arguments.save:
            path = save_chip_profile(profile, Path(arguments.output) if arguments.output else None)
            print(path)
        else:
            _json(profile.to_dict())
        return 0
    if arguments.command == "kernel-shape-profile":
        try:
            contexts = tuple(int(value) for value in arguments.contexts.split(","))
        except ValueError as error:
            raise SystemExit("contexts must be comma-separated integers") from error
        profile = build_model_kernel_shape_profile(
            inspect_model(arguments.model),
            context_tiers=contexts,
            block_tokens=arguments.block_tokens,
        )
        _json(profile.to_dict())
        return 0
    if arguments.command == "metal-shape-benchmark":
        try:
            contexts = tuple(int(value) for value in arguments.contexts.split(","))
        except ValueError as error:
            raise SystemExit("contexts must be comma-separated integers") from error
        chip = detect_apple_chip_profile()
        versions = discover_runtime_versions(arguments.backend_version)
        environment_fingerprint = build_environment_fingerprint(
            platform=chip.platform,
            os_version=chip.os_version,
            toolchain_version=versions.toolchain_version,
            mlx_version=versions.mlx_version,
            backend_version=versions.backend_version,
        )
        profile = build_model_kernel_shape_profile(
            inspect_model(arguments.model),
            context_tiers=contexts,
            block_tokens=arguments.block_tokens,
        )
        benchmark = run_metal_shape_benchmark(
            profile,
            NativeMetalProbeAdapter(timeout_seconds=arguments.timeout),
            hardware_fingerprint=chip.hardware_fingerprint,
            environment_fingerprint=environment_fingerprint,
            samples=arguments.samples,
            maximum_shapes=arguments.maximum_shapes,
        )
        if arguments.stdout:
            _json(benchmark.to_dict())
        else:
            destination = arguments.output or default_metal_shape_benchmark_path(benchmark)
            print(save_metal_shape_benchmark(benchmark, destination))
        return 0 if all(result.passed for result in benchmark.results) else 1
    if arguments.command == "metal-shape-tune":
        try:
            contexts = tuple(int(value) for value in arguments.contexts.split(","))
        except ValueError as error:
            raise SystemExit("contexts must be comma-separated integers") from error
        chip = detect_apple_chip_profile()
        versions = discover_runtime_versions(arguments.backend_version)
        environment_fingerprint = build_environment_fingerprint(
            platform=chip.platform,
            os_version=chip.os_version,
            toolchain_version=versions.toolchain_version,
            mlx_version=versions.mlx_version,
            backend_version=versions.backend_version,
        )
        profile = build_model_kernel_shape_profile(
            inspect_model(arguments.model),
            context_tiers=contexts,
            block_tokens=arguments.block_tokens,
        )
        report = tune_metal_shape_profile(
            profile,
            NativeMetalProbeAdapter(timeout_seconds=arguments.timeout),
            hardware_fingerprint=chip.hardware_fingerprint,
            environment_fingerprint=environment_fingerprint,
            samples=arguments.samples,
            maximum_shapes=arguments.maximum_shapes,
        )
        if arguments.stdout:
            _json(report.to_dict())
        else:
            print(save_metal_tuning_report(report, arguments.output))
        return 0
    if arguments.command == "vllm-metal-integration-inspect":
        try:
            inspection = inspect_vllm_metal_integration(arguments.source_root)
        except (OSError, ValueError) as error:
            _json({"compatible": False, "error": str(error)})
            return 2
        _json(inspection.to_dict())
        return 0 if inspection.compatible else 1
    if arguments.command == "vllm-metal-v2-tune":
        try:
            contexts = tuple(int(value) for value in arguments.contexts.split(","))
            chip = detect_apple_chip_profile()
            if chip.gpu_core_count is None:
                raise ValueError("GPU core count is unavailable")
            inspection = inspect_vllm_metal_integration(arguments.source_root)
            if not inspection.native_v2_detected:
                raise ValueError("vLLM-Metal native v2 topology was not detected")
            hardware_fingerprint = build_v2_hardware_fingerprint(detect_hardware())
            adapter = VLLMMetalV2MeasurementAdapter(
                arguments.helper,
                timeout_seconds=arguments.timeout,
            )
            capability = adapter.capability()
            if not capability["compatible"]:
                raise ValueError(f"native v2 capability unavailable: {capability['issue']}")
            if arguments.observed_shapes is not None:
                observed = load_v2_observations(
                    arguments.observed_shapes,
                    hardware_fingerprint=hardware_fingerprint,
                    source_fingerprint=inspection.source_fingerprint,
                )
                profile = tune_v2_observed_shapes(
                    observed,
                    adapter.measure,
                    hardware_fingerprint=hardware_fingerprint,
                    source_fingerprint=inspection.source_fingerprint,
                    samples=arguments.samples,
                    maximum_shapes=arguments.maximum_shapes,
                    nax_available=not arguments.disable_nax,
                )
            else:
                model_profile = build_model_kernel_shape_profile(
                    inspect_model(arguments.model),
                    context_tiers=contexts,
                    block_tokens=arguments.block_tokens,
                )
                profile = tune_v2_model_profile(
                    model_profile,
                    adapter.measure,
                    hardware_fingerprint=hardware_fingerprint,
                    source_fingerprint=inspection.source_fingerprint,
                    gpu_cores=chip.gpu_core_count,
                    samples=arguments.samples,
                    maximum_shapes=arguments.maximum_shapes,
                    prefill_query_tokens=arguments.prefill_query_tokens,
                    nax_available=not arguments.disable_nax,
                    floating_dtype=arguments.dtype,
                )
        except (OSError, ValueError, V2MeasurementAdapterError) as error:
            _json({"passed": False, "error": str(error)})
            return 2
        if arguments.stdout:
            _json(profile.to_dict())
        else:
            print(save_v2_tuning_profile(profile, arguments.output))
        return 0
    if arguments.command == "vllm-metal-v2-capability":
        try:
            capability = VLLMMetalV2MeasurementAdapter(
                arguments.helper,
                timeout_seconds=arguments.timeout,
            ).capability()
        except (ValueError, V2MeasurementAdapterError) as error:
            _json({"compatible": False, "error": str(error)})
            return 2
        _json(capability)
        return 0 if capability["compatible"] else 1
    if arguments.command == "vllm-metal-v2-restore":
        try:
            inspection = inspect_vllm_metal_integration(arguments.source_root)
            if not inspection.native_v2_detected:
                raise ValueError("vLLM-Metal native v2 topology was not detected")
            adapter = VLLMMetalV2MeasurementAdapter(
                arguments.helper,
                timeout_seconds=arguments.timeout,
            )
            capability = adapter.capability()
            if not capability["compatible"]:
                raise ValueError(f"native v2 capability unavailable: {capability['issue']}")
            profile, path = restore_quarantined_v2_profile(
                arguments.profile_id,
                adapter.measure,
                hardware_fingerprint=build_v2_hardware_fingerprint(detect_hardware()),
                source_fingerprint=inspection.source_fingerprint,
                samples=arguments.samples,
                nax_available=not arguments.disable_nax,
                root=arguments.profile_root,
            )
        except (OSError, ValueError, V2MeasurementAdapterError) as error:
            _json({"passed": False, "error": str(error)})
            return 2
        _json(
            {
                "passed": True,
                "profile_id": profile.profile_id,
                "restored_from_profile_id": arguments.profile_id,
                "path": str(path),
            }
        )
        return 0
    if arguments.command == "phase-profile":
        try:
            chip = detect_apple_chip_profile()
            token = (
                _read_private_token(arguments.session_token_file)
                if arguments.session_token_file
                else None
            )
            result = run_phase_probe(
                PhaseProbeConfig(
                    base_url=arguments.url,
                    model=arguments.model,
                    hardware_fingerprint=arguments.hardware_fingerprint
                    or chip.hardware_fingerprint,
                    backend=arguments.backend,
                    samples=arguments.samples,
                    maximum_output_tokens=arguments.max_tokens,
                    timeout_seconds=arguments.timeout,
                    session_token=token,
                    target_pid=arguments.pid,
                    allow_remote=arguments.allow_remote,
                )
            )
        except (OSError, ValueError, PhaseProbeError) as error:
            code = error.code if isinstance(error, PhaseProbeError) else "invalid_configuration"
            _json({"passed": False, "error_code": code, "detail": str(error)})
            return 2
        _json(result)
        return 0
    if arguments.command == "long-context-evaluate":
        try:
            if arguments.memory_ceiling_gb <= 0:
                raise ValueError("memory ceiling must be positive")
            stages = tuple(int(value.strip()) for value in arguments.stages.split(","))
            chip = detect_apple_chip_profile()
            token = (
                _read_private_token(arguments.session_token_file)
                if arguments.session_token_file
                else None
            )
            probe = PhaseProbeConfig(
                base_url=arguments.url,
                model=arguments.model,
                hardware_fingerprint=arguments.hardware_fingerprint or chip.hardware_fingerprint,
                backend=arguments.backend,
                samples=1,
                maximum_output_tokens=arguments.max_tokens,
                timeout_seconds=arguments.timeout,
                session_token=token,
                target_pid=arguments.pid,
                allow_remote=arguments.allow_remote,
            )
            evaluator = LongContextEvaluator(
                model_id=arguments.model,
                hardware_fingerprint=probe.hardware_fingerprint,
                memory_ceiling_bytes=int(arguments.memory_ceiling_gb * GIB),
                backend=arguments.backend,
            )
            adapter_type = (
                MLXLongContextAdapter
                if arguments.backend == "mlx_lm"
                else VLLMLongContextAdapter
            )
            model_max_context = arguments.model_max_context
            if model_max_context is None:
                try:
                    model_max_context = inspect_model(
                        arguments.model
                    ).memory_spec.model_max_context
                except ModelInspectionError:
                    pass
            adapter = adapter_type(
                probe,
                state_bytes_per_token=arguments.state_bytes_per_token,
                load_peak_rss_bytes=arguments.load_peak_rss_bytes,
                model_max_context=model_max_context,
            )
            result = evaluator.evaluate(stages, adapter.measure)
            output = arguments.output
            if arguments.save:
                output = default_calibration_report_path(
                    arguments.model,
                    probe.hardware_fingerprint,
                    arguments.backend,
                    result["evaluation_id"],
                    application_support=arguments.application_support,
                )
            if output is not None:
                save_long_context_report(result, output)
        except (OSError, ValueError, LongContextEvaluationError) as error:
            code = (
                error.code
                if isinstance(error, LongContextEvaluationError)
                else "invalid_configuration"
            )
            _json({"passed": False, "error_code": code, "detail": str(error)})
            return 2
        _json(result)
        return 0 if result["passed"] else 1
    if arguments.command == "qualify-model":
        try:
            if arguments.max_rss_growth_mib < 0:
                raise ValueError("RSS growth limit cannot be negative")
            candidate_versions = _candidate_versions(arguments)
            if candidate_versions is not None and arguments.backend_kind != "vllm_metal":
                raise ValueError("candidate stack qualification requires vllm_metal")
            if arguments.candidate_mlx_lm_version is not None and arguments.backend_kind != "mlx_lm":
                raise ValueError("candidate MLX-LM qualification requires mlx_lm")
            vllm_version = None
            backend_versions: dict[str, str | None] | None = None
            architecture_features: tuple[str, ...] = ()
            if arguments.backend_kind == "vllm_metal":
                compatibility = inspect_backend(str(arguments.backend_executable))
                candidate_issues = (
                    assess_candidate_backend(
                        compatibility,
                        expected_vllm=candidate_versions[0],
                        expected_vllm_metal=candidate_versions[1],
                        expected_transformers=candidate_versions[2],
                    )
                    if candidate_versions is not None
                    else compatibility.issues
                )
                if candidate_issues:
                    raise ValueError("incompatible backend: " + ", ".join(candidate_issues))
                vllm_version = compatibility.vllm_version
                backend_versions = {
                    "vllm": compatibility.vllm_version,
                    "vllm_metal": compatibility.vllm_metal_version,
                    "transformers": compatibility.transformers_version,
                }
                architecture_features = compatibility.architecture_features
            else:
                mlx_compatibility = inspect_mlx_lm_backend(arguments.backend_executable)
                mlx_issues = mlx_compatibility.issues
                if arguments.candidate_mlx_lm_version is not None:
                    if mlx_compatibility.mlx_lm_version != arguments.candidate_mlx_lm_version:
                        raise ValueError("candidate MLX-LM version does not match installed backend")
                    mlx_issues = tuple(issue for issue in mlx_issues
                                       if issue != "mlx_lm_version_outside_verified_matrix")
                if mlx_issues:
                    raise ValueError(
                        "incompatible backend: " + ", ".join(mlx_issues)
                    )
                architecture_features = mlx_compatibility.architecture_features
                backend_versions = {"mlx_lm": mlx_compatibility.mlx_lm_version}
            result = qualify_model(
                QualificationConfig(
                    model=arguments.model,
                    executable=arguments.backend_executable,
                    port=arguments.backend_port,
                    max_model_len=arguments.max_model_len,
                    startup_timeout_seconds=arguments.startup_timeout,
                    duration_seconds=arguments.duration,
                    warmup_seconds=arguments.warmup,
                    concurrency=arguments.concurrency,
                    request_timeout_seconds=arguments.request_timeout,
                    max_rss_growth_bytes=int(arguments.max_rss_growth_mib * 1024 * 1024),
                    require_30_minute_window=not arguments.allow_short_run,
                    vllm_version=vllm_version,
                    allow_context_reduction=arguments.allow_context_reduction,
                    backend_kind=arguments.backend_kind,
                    architecture_features=architecture_features,
                    phase_samples=arguments.phase_samples,
                    phase_output_tokens=arguments.phase_output_tokens,
                    quality_smoke=not arguments.skip_quality_smoke,
                    requested_modes=tuple(arguments.qualification_modes or ("text",)),
                    backend_versions=backend_versions,
                    bind_architecture_evidence=arguments.bind_architecture_evidence,
                )
            )
            save_qualification_report(
                result,
                arguments.output or default_qualification_report_path(arguments.model),
            )
        except (OSError, ValueError, RuntimeError) as error:
            _json({"passed": False, "error_code": "qualification_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0 if result["passed"] else 1
    if arguments.command == "qualification-preflight":
        try:
            candidate_versions = _candidate_versions(arguments)
        except ValueError as error:
            _json({"eligible": False, "error_code": "invalid_candidate_stack", "detail": str(error)})
            return 2
        result = run_qualification_preflight(
            arguments.backend_executable,
            backend_kind=arguments.backend_kind,
            candidate_versions=candidate_versions,
            model=arguments.model,
            model_metadata=arguments.model_metadata,
            max_model_len=arguments.max_model_len,
            requested_modes=tuple(arguments.preflight_modes or ("text",)),
        )
        _json(result.to_dict())
        return 0 if result.eligible else 1
    if arguments.command == "mlx-qwen4-readiness":
        try:
            result = inspect_mlx_qwen4_readiness(arguments.backend_executable)
        except ValueError as error:
            _json({"ready": False, "error_code": "mlx_qwen4_readiness_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0 if result["ready"] else 1
    if arguments.command == "qwen4-mlx-fixture":
        try:
            result = run_qwen4_mlx_fixture(arguments.python_executable)
        except ValueError as error:
            _json({"passed": False, "error_code": "qwen4_mlx_fixture_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0 if result["passed"] else 1
    if arguments.command == "qwen4-weight-map-inspect":
        try:
            result = inspect_qwen4_weight_map(
                arguments.model_metadata,
                arguments.index,
                requested_modes=tuple(arguments.qwen4_weight_modes or ("text",)),
            )
        except (ModelInspectionError, ValueError) as error:
            _json({"compatible": False, "error_code": "qwen4_weight_map_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0 if result["compatible"] else 1
    if arguments.command == "qwen4-cache-fixture":
        try:
            config, _ = inspect_model_metadata(arguments.model_metadata)
            result = run_qwen4_cache_fixture(config)
        except (ModelInspectionError, ValueError) as error:
            _json({"passed": False, "error_code": "qwen4_cache_fixture_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0 if result["passed"] else 1
    if arguments.command == "qwen4-conversion-plan":
        try:
            result = build_qwen4_conversion_plan(
                arguments.model_metadata,
                arguments.index,
                requested_modes=tuple(arguments.qwen4_plan_modes or ("text",)),
            )
        except (ModelInspectionError, ValueError) as error:
            _json({"passed": False, "error_code": "qwen4_conversion_plan_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0
    if arguments.command == "qwen4-shard-stage":
        if not arguments.execute:
            _json(
                {
                    "completed": False,
                    "error_code": "explicit_execution_required",
                    "detail": "Pass --execute after reviewing the source, output, and byte ceiling.",
                }
            )
            return 2
        try:
            result = stage_qwen4_shards(
                arguments.source,
                arguments.output,
                maximum_output_bytes=arguments.maximum_output_bytes,
                requested_modes=tuple(arguments.qwen4_stage_modes or ("text",)),
                resume=arguments.resume,
            )
        except (OSError, ModelInspectionError, ValueError) as error:
            _json({"completed": False, "error_code": "qwen4_shard_stage_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0
    if arguments.command == "qwen4-stage-verify":
        try:
            result = verify_qwen4_stage(
                arguments.stage,
                requested_modes=tuple(arguments.qwen4_verify_modes or ("text",)),
                maximum_artifact_bytes=arguments.maximum_artifact_bytes,
            )
        except (OSError, ModelInspectionError, ValueError) as error:
            _json({"verified": False, "error_code": "qwen4_stage_verify_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0
    if arguments.command == "qwen4-adapter-contract":
        try:
            result = build_qwen4_adapter_contract(
                arguments.stage,
                requested_modes=tuple(arguments.qwen4_adapter_modes or ("text",)),
                maximum_artifact_bytes=arguments.maximum_artifact_bytes,
            )
        except (OSError, ModelInspectionError, ValueError) as error:
            _json(
                {"passed": False, "error_code": "qwen4_adapter_contract_failed", "detail": str(error)}
            )
            return 2
        _json(result)
        return 0
    if arguments.command == "qwen4-adapter-headers":
        keyword_arguments = {}
        if arguments.maximum_header_bytes is not None:
            keyword_arguments["maximum_header_bytes"] = arguments.maximum_header_bytes
        try:
            result = inspect_qwen4_adapter_headers(
                arguments.stage,
                requested_modes=tuple(arguments.qwen4_header_modes or ("text",)),
                maximum_artifact_bytes=arguments.maximum_artifact_bytes,
                **keyword_arguments,
            )
        except (OSError, ModelInspectionError, ValueError) as error:
            _json({"passed": False, "error_code": "qwen4_adapter_headers_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0
    if arguments.command == "qwen4-load-plan":
        try:
            result = build_qwen4_component_load_plan(
                arguments.stage,
                requested_modes=tuple(arguments.qwen4_load_modes or ("text",)),
                maximum_artifact_bytes=arguments.maximum_artifact_bytes,
                target_dtype=arguments.target_dtype,
                scratch_bytes_per_tensor=arguments.scratch_bytes_per_tensor,
            )
        except (OSError, ModelInspectionError, ValueError) as error:
            _json({"passed": False, "error_code": "qwen4_load_plan_failed", "detail": str(error)})
            return 2
        _json(result)
        return 0
    if arguments.command == "numeric-route-diagnostic":
        if (not math.isfinite(arguments.absolute_error_budget)
                or not math.isfinite(arguments.rmse_budget)
                or arguments.absolute_error_budget < 0
                or arguments.rmse_budget < 0
                or not 1 <= len(arguments.fallback_reason) <= 128
                or any(ord(character) < 0x20 for character in arguments.fallback_reason)):
            _json({
                "valid": False,
                "error_code": "invalid_numeric_route_diagnostic",
                "language": arguments.language,
            })
            return 2
        messages = {
            "en": "Numeric conversion route is ready for inspection.",
            "ja": "数値変換ルートを確認できます。",
            "zh-Hans": "数值转换路径已可供检查。",
        }
        _json({
            "schema_version": 1,
            "valid": True,
            "source_format": arguments.source_format,
            "runtime_format": arguments.runtime_format,
            "compute_format": arguments.compute_format,
            "tensor_role": arguments.tensor_role,
            "route": arguments.route,
            "error_budget": {
                "maximum_absolute_error": arguments.absolute_error_budget,
                "maximum_rmse": arguments.rmse_budget,
            },
            "fallback_reason": (
                None if arguments.fallback_reason == "none"
                else arguments.fallback_reason
            ),
            "message_key": "numeric_route_ready_for_inspection",
            "message": messages[arguments.language],
            "language": arguments.language,
        })
        return 0
    if arguments.command == "numeric-artifact-create":
        try:
            geometry = TensorGeometry(arguments.shape, arguments.scale_axis)
            descriptor = NumericFormatDescriptor("nvfp4_e2m1", geometry.elements)
            policy = NumericPrecisionPolicy(
                arguments.absolute_tolerance,
                arguments.relative_tolerance,
                arguments.allow_underflow,
            )
            packed = read_numeric_source_file(arguments.packed)
            scales = read_numeric_source_file(arguments.scales)
            tensor = convert_nvfp4_to_int8(
                descriptor, packed, scales, arguments.global_scale, geometry=geometry
            )
            contract = PrecisionExecutionContract(
                tensor.target_digest, arguments.target_dtype, policy
            )
            if arguments.file_backed:
                artifact_name, artifact_digest = write_nvfp4_file_numeric_artifact(
                    arguments.output,
                    descriptor,
                    packed,
                    scales,
                    arguments.global_scale,
                    geometry=geometry,
                    target_dtype=arguments.target_dtype,
                    precision_policy=policy,
                )
            else:
                loaded = write_nvfp4_numeric_artifact(
                    arguments.output,
                    descriptor,
                    packed,
                    scales,
                    arguments.global_scale,
                    geometry=geometry,
                    target_dtype=arguments.target_dtype,
                    precision_policy=policy,
                )
                artifact_name = loaded.artifact_name
                artifact_digest = loaded.artifact_digest
        except (OSError, ValueError) as error:
            _json(
                {
                    "created": False,
                    "error_code": "numeric_artifact_creation_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(
            {
                "created": True,
                "artifact_name": artifact_name,
                "artifact_digest": artifact_digest,
                "source_digest": tensor.source_digest,
                "target_digest": tensor.target_digest,
                "contract_id": contract.contract_id,
                "policy_id": contract.policy.policy_id,
                "target_dtype": contract.target_dtype,
                "stores_tensor_values": not arguments.file_backed,
            }
        )
        return 0
    if arguments.command in {
        "numeric-runtime-load",
        "numeric-runtime-unload",
        "numeric-runtime-cancel",
        "numeric-runtime-status",
        "numeric-runtime-shutdown",
    }:
        try:
            client = Qwen4RuntimeClient(
                arguments.socket,
                arguments.session_file,
                timeout_seconds=arguments.timeout,
            )
            if arguments.command == "numeric-runtime-load":
                load_arguments = {
                    "sequence": arguments.sequence,
                    "artifact_name": arguments.artifact_name,
                    "artifact_digest": arguments.artifact_digest,
                    "target_dtype": arguments.target_dtype,
                    "scratch_bytes": arguments.scratch_bytes,
                }
                if arguments.tile_bytes is None:
                    result = client.load_numeric(**load_arguments)
                else:
                    result = client.load_numeric_streaming(
                        **load_arguments,
                        tile_bytes=arguments.tile_bytes,
                        buffer_count=arguments.buffer_count,
                    )
            elif arguments.command == "numeric-runtime-unload":
                result = client.unload(sequence=arguments.sequence, handle=arguments.handle)
            elif arguments.command == "numeric-runtime-cancel":
                result = client.cancel(
                    sequence=arguments.sequence,
                    target_request_id=arguments.target_request_id,
                )
            elif arguments.command == "numeric-runtime-status":
                result = client.status(sequence=arguments.sequence)
            else:
                result = client.shutdown(sequence=arguments.sequence)
        except (OSError, ValueError) as error:
            _json(
                {
                    "passed": False,
                    "error_code": "numeric_runtime_request_failed",
                    "detail": str(error),
                }
            )
            return 2
        _json(result)
        return 0 if result["passed"] else 1
    if arguments.command == "numeric-runtime-worker":
        worker = None
        try:
            worker = Qwen4RuntimeWorker(
                stage_root=arguments.stage,
                socket_path=arguments.socket,
                session_file=arguments.session_file,
                maximum_artifact_bytes=arguments.maximum_artifact_bytes,
                memory_capacity_bytes=arguments.memory_capacity_bytes,
                backend=Qwen4MLXNumericResidentBackend(),
                requested_modes=tuple(arguments.numeric_modes or ("text",)),
                numeric_artifact_root=arguments.artifact_root,
            )
            worker.start()
            _json(
                {
                    "ready": True,
                    "socket": str(arguments.socket.expanduser().absolute()),
                    "session_file": str(arguments.session_file.expanduser().absolute()),
                    "artifact_root": str(arguments.artifact_root.expanduser().absolute()),
                }
            )
            sys.stdout.flush()
            worker.serve_until_shutdown()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            _json(
                {
                    "ready": False,
                    "error_code": "numeric_runtime_worker_failed",
                    "detail": str(error),
                }
            )
            return 2
        finally:
            if worker is not None:
                worker.close()
        return 0
    if arguments.command == "qualification-bundle":
        try:
            bundle = build_qualification_bundle(arguments.reports)
            output = save_qualification_bundle(bundle, arguments.output)
        except (OSError, ValueError, QualificationBundleError) as error:
            _json({"passed": False, "error_code": "qualification_bundle_failed", "detail": str(error)})
            return 2
        _json({"passed": True, "bundle_id": bundle["bundle_id"], "output": str(output)})
        return 0
    if arguments.command == "qualification-bundle-verify":
        try:
            signed = (
                arguments.signature,
                arguments.trusted_ca,
                arguments.expected_signer_sha256,
            )
            if any(value is not None for value in signed) and not all(
                value is not None for value in signed
            ):
                raise QualificationBundleError(
                    "signed qualification bundle inputs must be provided together"
                )
            bundle = (
                verify_signed_qualification_bundle(
                    arguments.reports,
                    arguments.bundle,
                    arguments.signature,
                    arguments.trusted_ca,
                    arguments.expected_signer_sha256,
                )
                if all(value is not None for value in signed)
                else verify_qualification_bundle(arguments.reports, arguments.bundle)
            )
        except (OSError, ValueError, QualificationBundleError) as error:
            _json({"passed": False, "error_code": "qualification_bundle_failed", "detail": str(error)})
            return 1
        _json({"passed": True, "bundle_id": bundle["bundle_id"]})
        return 0
    if arguments.command == "qualification-bundle-sign":
        try:
            output = sign_qualification_bundle(
                arguments.reports,
                arguments.bundle,
                arguments.certificate,
                arguments.private_key,
                arguments.output,
            )
        except (OSError, ValueError, QualificationBundleError) as error:
            _json({"passed": False, "error_code": "qualification_bundle_signing_failed", "detail": str(error)})
            return 2
        _json({"passed": True, "signature": str(output)})
        return 0
    if arguments.command == "serve":
        try:
            serve(
                host=arguments.host,
                allow_remote=arguments.allow_remote,
                tls_cert=arguments.tls_cert,
                tls_key=arguments.tls_key,
                tls_client_ca=arguments.tls_client_ca,
                tls_client_policy=arguments.tls_client_policy,
                port=arguments.port,
                max_concurrent_requests=arguments.max_concurrent_requests,
                model=arguments.model,
                backend_executable=arguments.backend_executable,
                backend_kind=arguments.backend_kind,
                backend_port=arguments.backend_port,
                backend_startup_timeout=arguments.backend_startup_timeout,
                max_model_len=arguments.max_model_len,
                architecture_evidence=arguments.architecture_evidence,
                model_integrity_manifest=arguments.model_integrity_manifest,
                require_compatible_backend=not arguments.skip_backend_check,
                socket_path=arguments.socket_path,
                session_token=arguments.session_token,
                session_token_file=arguments.session_token_file,
                shutdown_grace_period=arguments.shutdown_grace_period,
                enable_runtime_probes=not arguments.skip_runtime_probes,
                enable_metal_tuning=not arguments.disable_metal_tuning,
                metal_tuning_report=arguments.metal_tuning_report,
                enable_kv_calibration=not arguments.disable_kv_calibration,
                kv_calibration_root=arguments.kv_calibration_root,
                enable_native_v2_idle_tuning=not arguments.disable_native_v2_idle_tuning,
                vllm_metal_source_root=arguments.vllm_metal_source_root,
                vllm_metal_v2_helper=arguments.vllm_metal_v2_helper,
                native_v2_preference_path=arguments.native_v2_preference_path,
                scheduling_preference_path=arguments.scheduling_preference_path,
                optimizer_model_roots=tuple(arguments.optimizer_model_root),
                optimizer_output_roots=tuple(arguments.optimizer_output_root),
            )
        except (RuntimeError, ValueError) as error:
            print(f"vllm-apple: {error}", file=sys.stderr)
            return 2
        return 0
    return 2
