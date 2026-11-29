#!/usr/bin/env python3
"""Zero-shot Visual Intention Grounding baseline evaluation.

The pipeline is deliberately split into three stages:

1. ``prepare`` builds a GT-independent Strategy-E frame manifest and a
   query-only inference file.  Ground truth is written to a separate file.
2. ``infer`` reads only the query-only file and the frame manifest.
3. ``evaluate`` joins cached predictions with ground truth after inference.

This separation is a guard against accidental GT injection.  The script does
not fine-tune a model and never places GT object names, categories, boxes,
tracks, or frame hints in a model prompt.

The implementation follows the IntentVideo CVAT schema:

* queries are top-level ``tags`` whose label is Query;
* query_id/query_text are CVAT attributes and ``tag.frame`` is the query frame;
* Ready/Actionable/Infeasible are CVAT track/shape labels;
* query_id/object_id and fine-grained metadata are CVAT attributes;
* a valid GT box has ``outside == false`` and four rectangle coordinates;
* occluded boxes remain valid because they still carry an annotated bbox;
* top-level standalone shapes are grouped into a synthetic logical track.

The local baseline loads the checkpoint supplied with ``--model-path``.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


LOGGER = logging.getLogger("zero_shot_vig")
CSV_ENCODING = "utf-8"
CATEGORIES = ("Ready", "Actionable", "Infeasible")
CATEGORY_KEYS = {category: category.lower() for category in CATEGORIES}
KEY_TO_CATEGORY = {value: key for key, value in CATEGORY_KEYS.items()}
STRATEGY_E_SEGMENTS = ((0.0, 0.30), (0.30, 0.60), (0.60, 1.0))
STRATEGY_E_FPS = (2.2, 1.6, 1.2)
DEFAULT_FRAME_CAP = 32
DEFAULT_FPS = 6.0
DEFAULT_SAMPLING_STRATEGY = "prefix-uniform"
DEFAULT_LOOKBACK_SECONDS = 135.0
OFFICIAL_VALIDATION_RELATIVE_PATH = Path("splits/val_queries.csv")
OFFICIAL_VALIDATION_NUM_TASKS = 208
OFFICIAL_VALIDATION_NUM_QUERIES = 918
IOU_THRESHOLDS = (0.3, 0.5, 0.7)
DISPLAY_BBOX_DECIMALS = 2
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
PROTOCOL_VERSION = "zero-shot-vig-v5-uniform-prefix-test208-promptv3.1"
PARSER_SCHEMA_VERSION = "slot-parser-v2"
RETRYABLE_HTTP_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


SYSTEM_PROMPT = 'You assist the camera wearer using time-ordered egocentric frames. "I/my" refers to the wearer.\n\nIdentify observed objects whose type and function could fulfill the intention, ignoring current condition or availability only when selecting candidates. Do not confuse contextual objects with intended targets.\n\nClassify each candidate at query time:\nREADY: directly usable without preparation; ordinary pickup, movement or operation still counts if already suitable.\nACTIONABLE: unsuitable now, but a few practical preparations can enable the intended use with reasonable effort, time, complexity and resources.\nINFEASIBLE: a candidate that cannot satisfy the intention now or after reasonable preparation, including irreversible changes or hard occupation.\n\nFollow each physical object\'s latest continuous category episode. Exclude earlier episodes even with the same label. Viewpoint, movement or occlusion alone does not change category unless suitability or availability changes.\n\nChoose any supplied frame within that latest episode at or before query time, not necessarily its first or last. Prefer clear, complete views with little blur or occlusion.\n\nReturn exactly one JSON object and no additional text.\nIts three mandatory keys are "ready", "actionable", and "infeasible".\nDecide each value separately: null or one prediction object.\n\nAlways include "ready", "actionable", and "infeasible" exactly once. A null value is an explicit decision that no candidate qualifies for that category; never omit a key. If a category is non-null, its value must be an object containing exactly "frame_id" and "bbox" in this form:\n{"frame_id": "Fxxx", "bbox": [x_min, y_min, x_max, y_max]}\n\nCopy "frame_id" exactly from one of the supplied frame ID strings, preserving the uppercase F and zero padding, for example "F003". "Fxxx" only illustrates the required format; replace it with an actual supplied frame ID. Never output a numeric frame index. One physical object cannot appear in multiple categories.\n\nGive a tight visible-object bbox as four numbers [x_min,y_min,x_max,y_max], normalized to [0,1000] from top-left to bottom-right; x_min<x_max, y_min<y_max.\n\nPreserve the original intention.'


USER_PROMPT_TEMPLATE = 'Query time: {query_timestamp:.6f} seconds.\nUser intention: {query_text}\n'


SEPARATE_SYSTEM_PROMPT_TEMPLATE = 'You assist the camera wearer using time-ordered egocentric frames. "I/my" refers to the wearer.\n\nIdentify observed objects whose type and function could fulfill the intention, ignoring current condition or availability only when selecting candidates. Do not confuse contextual objects with intended targets.\n\nClassify each candidate at query time:\nREADY: directly usable without preparation; ordinary pickup, movement or operation still counts if already suitable.\nACTIONABLE: unsuitable now, but a few practical preparations can enable the intended use with reasonable effort, time, complexity and resources.\nINFEASIBLE: a candidate that cannot satisfy the intention now or after reasonable preparation, including irreversible changes or hard occupation.\n\nFollow each physical object\'s latest continuous category episode. Exclude earlier episodes even with the same label. Viewpoint, movement or occlusion alone does not change category unless suitability or availability changes.\n\nChoose any supplied frame within that latest episode at or before query time, not necessarily its first or last. Prefer clear, complete views with little blur or occlusion.\n\nReturn only the requested category: {target_category}. Select at most one object whose latest episode belongs to it.\n\nReturn exactly one JSON object and no additional text, in exactly one of these forms:\n{"prediction": null}\n{"prediction": {"frame_id": "Fxxx", "bbox": [x_min, y_min, x_max, y_max]}}\n\nAlways include "prediction" exactly once. A null value is an explicit decision that no candidate qualifies for the requested category; never omit the key. A non-null "prediction" must contain exactly "frame_id" and "bbox".\n\nCopy "frame_id" exactly from one of the supplied frame ID strings, preserving the uppercase F and zero padding, for example "F003". "Fxxx" only illustrates the required format; replace it with an actual supplied frame ID. Never output a numeric frame index.\n\nGive a tight visible-object bbox as four numbers [x_min,y_min,x_max,y_max], normalized to [0,1000] from top-left to bottom-right; x_min<x_max, y_min<y_max.\n\nPreserve the original intention.'


SEPARATE_USER_PROMPT_TEMPLATE = 'Query time: {query_timestamp:.6f} seconds.\nUser intention: {query_text}\n'


@dataclass(frozen=True)
class VideoMeta:
    task_id: int
    task_name: str
    video_id: str
    video_path_from_annotation: str
    actual_video_path: str
    fps: float
    fps_source: str
    total_frames: int
    duration_seconds: float
    start_frame: int
    stop_frame: int
    width: int | None
    height: int | None


@dataclass(frozen=True)
class QueryRecord:
    task_id: int
    task_name: str
    video_id: str
    query_id: str
    query_text: str
    query_frame: int
    query_timestamp: float
    query_relative_position: float


@dataclass(frozen=True)
class GTBox:
    task_id: int
    query_id: str
    category: str
    gt_object_id: str
    track_id: str
    object_name: str
    frame_idx: int
    bbox: tuple[float, float, float, float]
    occluded: bool
    source_type: str
    attributes: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot Visual Intention Grounding baseline pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "infer", "evaluate", "compare", "all"),
        default="all",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Benchmark root containing annotations/, labels.json, data_meta/, and analysis metadata.",
    )
    parser.add_argument("--video-root", type=Path, help="Root of the indexed video paths; defaults to --data-root.")
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--split", choices=("train", "val", "test"),
                             help="IntentVideo task split from tasks.json and queries.csv (default: val).")
    split_group.add_argument(
        "--split-file",
        type=Path,
        help=(
            "Explicit legacy task/query split filter. DATA_ROOT/splits/val_queries.csv is also supported."
        ),
    )
    split_group.add_argument(
        "--allow-all",
        action="store_true",
        help="Development only: explicitly allow all discovered queries instead of a split.",
    )
    parser.add_argument("--limit-queries", type=int, help="Deterministic development-only limit after sorting.")
    parser.add_argument("--context-mode", choices=("prefix", "full"), default="prefix")
    parser.add_argument(
        "--sampling-strategy",
        choices=("prefix-uniform", "strategy-e"),
        default=DEFAULT_SAMPLING_STRATEGY,
        help="GT-independent temporal sampling protocol.",
    )
    parser.add_argument(
        "--lookback-seconds",
        type=float,
        default=DEFAULT_LOOKBACK_SECONDS,
        help="History window ending at the query frame for prefix-uniform sampling.",
    )
    parser.add_argument("--frame-cap", type=int, default=DEFAULT_FRAME_CAP)
    parser.add_argument("--default-fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--output-dir", type=Path, default=Path("zero_shot_eval"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    parser.add_argument("--exclude-occluded", action="store_true")
    parser.add_argument(
        "--sampling-reference",
        type=Path,
        help="Optional prior query_sampling_analysis.csv used to verify exact Strategy-E frame IDs.",
    )
    parser.add_argument("--skip-sampling-reference-check", action="store_true")

    parser.add_argument(
        "--adapter",
        choices=("local-qwen3-vl", "local-internvl", "greatrouter", "openai-compatible"),
        default="local-qwen3-vl",
    )
    parser.add_argument(
        "--prediction-mode",
        "--inference-mode",
        dest="prediction_mode",
        choices=("joint", "separate"),
        default="joint",
        help="joint: one call returns three categories; separate: three category-conditioned calls per query.",
    )
    parser.add_argument("--model-name", default="Qwen3-VL-8B-Instruct")
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Path to the local baseline checkpoint, required for local inference.",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--thinking-mode", choices=("auto", "on", "off"), default="auto")
    parser.add_argument(
        "--image-min-pixels",
        type=int,
        default=0,
        help="Optional Qwen processor per-image minimum pixel area; 0 keeps the checkpoint default.",
    )
    parser.add_argument(
        "--image-max-pixels",
        type=int,
        default=0,
        help="Optional Qwen processor per-image maximum pixel area; 0 keeps the checkpoint default.",
    )
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--generation-seed", type=int, default=0)
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=0,
        help="Force the Qwen </think> token after this many generated tokens; 0 disables the cap.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--attn-implementation", help="For example flash_attention_2 or sdpa.")

    parser.add_argument("--api-base-url", help="OpenAI-compatible base URL or full /chat/completions URL.")
    parser.add_argument("--api-model", help="Remote model identifier for the OpenAI-compatible endpoint.")
    parser.add_argument("--api-key", help="API key. Prefer --api-key-env so it is not exposed in shell history.")
    parser.add_argument("--api-key-env", default="GREATROUTER_API_KEY")
    parser.add_argument("--api-timeout", type=float, default=300.0)
    parser.add_argument("--api-max-retries", type=int, default=5)
    parser.add_argument("--api-retry-base-seconds", type=float, default=2.0)
    parser.add_argument("--api-retry-max-seconds", type=float, default=60.0)
    parser.add_argument("--api-extra-json", default="{}", help="Extra top-level request fields as JSON.")

    parser.add_argument("--prediction-file", type=Path, help="Override prediction JSONL for evaluate.")
    parser.add_argument(
        "--allow-incomplete-predictions",
        action="store_true",
        help="Development only: score missing prediction records as invalid instead of failing evaluation.",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    args = parser.parse_args()

    if args.frame_cap <= 0 or args.default_fps <= 0 or args.lookback_seconds <= 0:
        parser.error("--frame-cap, --default-fps, and --lookback-seconds must be positive")
    if args.limit_queries is not None and args.limit_queries <= 0:
        parser.error("--limit-queries must be positive")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative")
    if args.thinking_token_budget < 0:
        parser.error("--thinking-token-budget cannot be negative")
    if args.image_min_pixels < 0 or args.image_max_pixels < 0:
        parser.error("--image-min-pixels and --image-max-pixels cannot be negative")
    if args.image_min_pixels and args.image_max_pixels and args.image_min_pixels > args.image_max_pixels:
        parser.error("--image-min-pixels cannot exceed --image-max-pixels")
    if args.thinking_token_budget >= args.max_new_tokens and args.thinking_token_budget > 0:
        parser.error("--thinking-token-budget must be smaller than --max-new-tokens")
    if args.api_max_retries < 0:
        parser.error("--api-max-retries cannot be negative")
    if args.api_retry_base_seconds < 0 or args.api_retry_max_seconds < 0:
        parser.error("API retry delays cannot be negative")
    args.video_root = args.video_root or args.data_root
    args.official_validation_default = not args.allow_all and args.split_file is None and args.split is None
    if args.official_validation_default:
        legacy = args.data_root / OFFICIAL_VALIDATION_RELATIVE_PATH
        if legacy.is_file():
            args.split_file = legacy
        else:
            args.split = "val"
    if args.split:
        args.split_file = args.data_root / "tasks.json"
    if args.adapter.startswith("local-") and args.stage in {"infer", "all"} and not args.model_path:
        parser.error("--model-path is required for local inference")
    if args.adapter in {"greatrouter", "openai-compatible"} and args.stage in {"infer", "all"}:
        if args.adapter == "greatrouter" and not args.api_base_url:
            args.api_base_url = "https://endpoint.greatrouter.com"
        if not args.api_base_url or not args.api_model:
            parser.error("--api-base-url and --api-model are required for API inference (--api-base-url defaults for greatrouter)")
        try:
            extra = json.loads(args.api_extra_json)
        except json.JSONDecodeError as exc:
            parser.error(f"--api-extra-json is invalid JSON: {exc}")
        if not isinstance(extra, dict):
            parser.error("--api-extra-json must decode to an object")
    return args


def configure_logging(output_dir: Path, level: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "zero_shot_evaluation.log", encoding="utf-8"),
        ],
        force=True,
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(value)
    return records


def read_prediction_jsonl(path: Path, repair_truncated_last: bool = False) -> list[dict[str, Any]]:
    """Read prediction JSONL and optionally repair only a malformed final non-empty line."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    nonempty_indices = [index for index, line in enumerate(lines) if line.strip()]
    last_nonempty = nonempty_indices[-1] if nonempty_indices else -1
    records: list[dict[str, Any]] = []
    truncated = False
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            if repair_truncated_last and index == last_nonempty:
                truncated = True
                LOGGER.warning("Ignoring truncated final prediction record at %s:%d", path, index + 1)
                break
            raise ValueError(f"Invalid prediction JSONL at {path}:{index + 1}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected prediction JSON object at {path}:{index + 1}")
        records.append(value)
    if truncated:
        backup = path.with_name(f"{path.name}.truncated.{time.time_ns()}.bak")
        shutil.copy2(path, backup)
        write_jsonl(path, records)
        LOGGER.warning("Repaired prediction JSONL after saving the original to %s", backup)
    return records


def json_results(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    raise ValueError("Expected a JSON list or an object containing a 'results' list")


def canonical_id(value: Any) -> str:
    text = str(value if value is not None else "").strip()
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", text):
        try:
            return str(int(float(text)))
        except ValueError:
            pass
    return text


def normalized_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold()).strip("_")


def safe_filename(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return result or "model"


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def active_prompt_sha256(prediction_mode: str) -> str:
    if prediction_mode == "joint":
        prompt_source = SYSTEM_PROMPT + "\n" + USER_PROMPT_TEMPLATE
    elif prediction_mode == "separate":
        prompt_source = SEPARATE_SYSTEM_PROMPT_TEMPLATE + "\n" + SEPARATE_USER_PROMPT_TEMPLATE
    else:
        raise ValueError(f"Unsupported prediction mode: {prediction_mode}")
    return hashlib.sha256(prompt_source.encode("utf-8")).hexdigest()


def sampling_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    payload = {
        "task_id": int(manifest["task_id"]),
        "query_id": canonical_id(manifest["query_id"]),
        "context_mode": str(manifest.get("context_mode", "")),
        "frame_cap": int(manifest.get("frame_cap", 0)),
        "sampling": manifest.get("sampling", {}),
        "frames": [
            {
                "sample_id": str(frame["sample_id"]),
                "original_frame_idx": int(frame["original_frame_idx"]),
                "timestamp": float(frame["timestamp"]),
                "width": int(frame["width"]),
                "height": int(frame["height"]),
            }
            for frame in manifest.get("frames", [])
        ],
    }
    return canonical_json_sha256(payload)


def inference_signature(
    args: argparse.Namespace,
    query: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> str:
    """Bind resume/evaluation records to the exact prompt and inference inputs."""
    model_path = str(args.model_path.resolve()) if args.model_path else None
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "parser_schema_version": PARSER_SCHEMA_VERSION,
        "prediction_mode": args.prediction_mode,
        "prompt_sha256": active_prompt_sha256(args.prediction_mode),
        "sampling_manifest_sha256": sampling_manifest_sha256(manifest),
        "query": {
            "task_id": int(query["task_id"]),
            "query_id": canonical_id(query["query_id"]),
            "query_timestamp": float(query["query_timestamp"]),
            "query_text": str(query["query_text"]),
        },
        "inference": {
            "adapter": args.adapter,
            "model_name": args.model_name,
            "model_path": model_path if args.adapter.startswith("local-") else None,
            "api_base_url": args.api_base_url if not args.adapter.startswith("local-") else None,
            "api_model": args.api_model if not args.adapter.startswith("local-") else None,
            "api_extra": json.loads(args.api_extra_json),
            "max_new_tokens": args.max_new_tokens,
            "thinking_mode": args.thinking_mode,
            "do_sample": bool(args.do_sample),
            "temperature": args.temperature if args.do_sample else None,
            "top_p": args.top_p if args.do_sample else None,
            "top_k": args.top_k if args.do_sample else None,
            "generation_seed": args.generation_seed if args.do_sample else None,
            "thinking_token_budget": args.thinking_token_budget or None,
            "image_min_pixels": args.image_min_pixels or None,
            "image_max_pixels": args.image_max_pixels or None,
            "dtype": args.dtype if args.adapter.startswith("local-") else None,
            "attn_implementation": args.attn_implementation,
            "trust_remote_code": bool(args.trust_remote_code),
        },
    }
    return canonical_json_sha256(payload)


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def format_bbox_for_display(values: Sequence[float] | None) -> str:
    """Format only for human-readable output; never feed this into metrics."""
    if values is None:
        return ""
    return "[" + ",".join(
        f"{float(value):.{DISPLAY_BBOX_DECIMALS}f}" for value in values
    ) + "]"


def first_int(*values: Any) -> int | None:
    for value in values:
        try:
            number = int(float(value))
        except (TypeError, ValueError):
            continue
        if number >= 0:
            return number
    return None


def first_positive_int(*values: Any) -> int | None:
    for value in values:
        number = first_int(value)
        if number is not None and number > 0:
            return number
    return None


def category_from_label(name: str) -> str | None:
    normalized = normalized_name(name)
    if "actionable" in normalized:
        return "Actionable"
    if "infeasible" in normalized:
        return "Infeasible"
    if "ready" in normalized:
        return "Ready"
    return None


def task_id_from_path(path: Path) -> int | None:
    match = re.fullmatch(r"task_(\d+)\.json", path.name)
    return int(match.group(1)) if match else None


def discover_schema_paths(data_root: Path) -> dict[str, Any]:
    root = data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data root not found: {root}")
    annotation_dirs = []
    for candidate in [root / "annotations", *root.glob("*/annotations")]:
        if candidate.is_dir() and any(candidate.glob("task_*.json")):
            annotation_dirs.append(candidate)
    if not annotation_dirs:
        raise FileNotFoundError(f"No annotations/task_<id>.json found under {root}")
    annotation_dir = max(annotation_dirs, key=lambda path: len(list(path.glob("task_*.json"))))

    def first_existing(names: Sequence[str]) -> Path | None:
        return next((root / name for name in names if (root / name).is_file()), None)

    labels_path = first_existing(("labels.json", "project_labels.json"))
    if labels_path is None:
        raise FileNotFoundError(f"labels.json not found under {root}")
    data_meta_dir = root / "data_meta"
    if not data_meta_dir.is_dir():
        data_meta_dir = next((item for item in root.glob("*/data_meta") if item.is_dir()), None)
    length_candidates = sorted(root.rglob("video_length_per_video.csv"))
    inventory_candidates = sorted(root.rglob("present_valid_videos.csv"))
    return {
        "data_root": root,
        "annotation_dir": annotation_dir,
        "labels_path": labels_path,
        "tasks_path": first_existing(("tasks.json", "task_metadata.json")),
        "data_meta_dir": data_meta_dir,
        "video_length_csv": length_candidates[0] if length_candidates else None,
        "video_inventory_csv": inventory_candidates[0] if inventory_candidates else None,
    }


def build_label_schema(labels_path: Path) -> dict[str, Any]:
    labels = json_results(load_json(labels_path))
    labels_by_id = {int(item["id"]): str(item.get("name", "")) for item in labels}
    spec_names: dict[int, str] = {}
    for label in labels:
        for spec in label.get("attributes") or []:
            spec_names[int(spec["id"])] = str(spec.get("name", f"spec_{spec['id']}"))
    query_label_ids = {
        label_id for label_id, name in labels_by_id.items() if normalized_name(name) in {"query", "queries"}
    }
    categories = {
        label_id: category
        for label_id, name in labels_by_id.items()
        if (category := category_from_label(name)) is not None
    }
    if not query_label_ids:
        raise ValueError("Could not detect the Query label in labels.json")
    missing = set(CATEGORIES) - set(categories.values())
    if missing:
        raise ValueError(f"Missing category labels in labels.json: {sorted(missing)}")
    return {
        "labels_by_id": labels_by_id,
        "spec_names": spec_names,
        "query_label_ids": query_label_ids,
        "category_by_label_id": categories,
    }


def attributes_to_dict(attributes: Sequence[Mapping[str, Any]], spec_names: Mapping[int, str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for attribute in attributes or []:
        try:
            spec_id = int(attribute.get("spec_id", -1))
        except (TypeError, ValueError):
            continue
        name = normalized_name(spec_names.get(spec_id, f"spec_{spec_id}"))
        result[name] = str(attribute.get("value", "")).strip()
    return result


def pick_attr(attrs: Mapping[str, str], candidates: Sequence[str]) -> str:
    for candidate in candidates:
        value = attrs.get(normalized_name(candidate), "").strip()
        if value:
            return value
    return ""


def load_optional_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def rows_by_task_id(rows: Sequence[Mapping[str, str]]) -> dict[int, Mapping[str, str]]:
    output: dict[int, Mapping[str, str]] = {}
    for row in rows:
        raw = row.get("task_id", row.get("id", ""))
        match = re.search(r"\d+", str(raw))
        if match:
            output.setdefault(int(match.group()), row)
    return output


def parse_fps_from_text(text: str) -> float | None:
    match = re.search(r"(?:^|[_-])(\d+(?:\.\d+)?)\s*fps(?:[_-]|\.|$)", text, re.I)
    return float(match.group(1)) if match and float(match.group(1)) > 0 else None


def index_videos(video_root: Path) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    by_name: dict[str, list[Path]] = defaultdict(list)
    by_stem: dict[str, list[Path]] = defaultdict(list)
    if not video_root.is_dir():
        return by_name, by_stem
    for path in sorted(video_root.rglob("*")):
        if path.is_file() and path.suffix.casefold() in VIDEO_EXTENSIONS:
            by_name[path.name.casefold()].append(path.resolve())
            by_stem[path.stem.casefold()].append(path.resolve())
    return by_name, by_stem


def resolve_video_path(
    declared_actual: str,
    annotation_name: str,
    video_root: Path,
    by_name: Mapping[str, list[Path]],
    by_stem: Mapping[str, list[Path]],
) -> str:
    for raw in (declared_actual, annotation_name):
        if not raw:
            continue
        path = Path(raw).expanduser()
        under_root = video_root / raw
        if under_root.is_file():
            return str(under_root.resolve())
        if path.is_file():
            return str(path.resolve())
        named = by_name.get(path.name.casefold(), [])
        if len(named) == 1:
            return str(named[0])
        stemmed = by_stem.get(path.stem.casefold(), [])
        if len(stemmed) == 1:
            return str(stemmed[0])
    return ""


def build_video_metadata(
    task_ids: Sequence[int],
    paths: Mapping[str, Any],
    tasks_by_id: Mapping[int, Mapping[str, Any]],
    video_root: Path,
    default_fps: float,
    skipped: list[dict[str, Any]],
) -> dict[int, VideoMeta]:
    length_rows = rows_by_task_id(load_optional_csv(paths.get("video_length_csv")))
    inventory_rows = rows_by_task_id(load_optional_csv(paths.get("video_inventory_csv")))
    by_name, by_stem = index_videos(video_root)
    result: dict[int, VideoMeta] = {}
    data_meta_dir: Path | None = paths.get("data_meta_dir")

    for task_id in task_ids:
        task = tasks_by_id.get(task_id, {})
        if task.get("data_meta_path"):
            meta_path = paths["data_root"] / task["data_meta_path"]
        else:
            meta_path = data_meta_dir / f"task_{task_id}.json" if data_meta_dir else None
        try:
            meta = load_json(meta_path) if meta_path and meta_path.is_file() else {}
        except Exception as exc:  # continue after recording malformed metadata
            skipped.append(skip_record("metadata", task_id, "", "bad_data_meta_json", str(exc)))
            meta = {}
        frames = meta.get("frames") or []
        first_frame = frames[0] if frames else {}
        length_row = length_rows.get(task_id, {})
        inventory_row = inventory_rows.get(task_id, {})
        task_name = str(task.get("name", ""))
        annotation_video = str(
            first_frame.get("name")
            or length_row.get("video_path_from_cvat_meta")
            or task.get("video_path")
            or task_name
            or ""
        )
        declared_actual = str(task.get("video_path") or length_row.get("actual_video_path") or inventory_row.get("remote_path") or "")
        actual_path = resolve_video_path(
            declared_actual, annotation_video, video_root, by_name, by_stem
        )

        fps = finite_float(task.get("fps"))
        fps_source = "tasks.json:fps"
        if fps is None or fps <= 0:
            fps = finite_float(length_row.get("assumed_fps"))
            fps_source = "video_length_per_video.csv:assumed_fps"
        if fps is None or fps <= 0:
            fps = finite_float(length_row.get("fps"))
            fps_source = "video_length_per_video.csv:fps"
        if fps is None or fps <= 0:
            fps = parse_fps_from_text(annotation_video) or parse_fps_from_text(task_name) or default_fps
            fps_source = "filename" if parse_fps_from_text(annotation_video) or parse_fps_from_text(task_name) else "--default-fps"

        total_frames = first_positive_int(
            meta.get("size"),
            task.get("size"),
            task.get("frames"),
            length_row.get("frame_count"),
            inventory_row.get("expected_frames"),
            inventory_row.get("reported_frames"),
        )
        start_frame = first_int(meta.get("start_frame"), 0) or 0
        if not total_frames and meta.get("stop_frame") is not None:
            total_frames = int(meta["stop_frame"]) - start_frame + 1
        if not total_frames or total_frames <= 0:
            skipped.append(skip_record("metadata", task_id, "", "missing_total_frames", annotation_video))
            continue
        stop_frame = first_int(meta.get("stop_frame"))
        if stop_frame is None:
            stop_frame = start_frame + total_frames - 1
        width = first_positive_int(first_frame.get("width"), task.get("width"), inventory_row.get("width"))
        height = first_positive_int(first_frame.get("height"), task.get("height"), inventory_row.get("height"))
        if not actual_path:
            skipped.append(
                skip_record("metadata", task_id, "", "video_path_not_resolved", annotation_video)
            )
        result[task_id] = VideoMeta(
            task_id=task_id,
            task_name=task_name,
            video_id=Path(annotation_video).stem or f"task_{task_id}",
            video_path_from_annotation=annotation_video,
            actual_video_path=actual_path,
            fps=float(fps),
            fps_source=fps_source,
            total_frames=total_frames,
            duration_seconds=total_frames / float(fps),
            start_frame=start_frame,
            stop_frame=stop_frame,
            width=width,
            height=height,
        )
    return result


def skip_record(stage: str, task_id: Any, query_id: Any, reason: str, detail: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "task_id": task_id,
        "query_id": query_id,
        "reason": reason,
        "detail": detail,
    }


def valid_box_from_shape(shape: Mapping[str, Any], exclude_occluded: bool) -> tuple[float, float, float, float] | None:
    if bool(shape.get("outside", False)):
        return None
    if exclude_occluded and bool(shape.get("occluded", False)):
        return None
    points = shape.get("points")
    if not isinstance(points, list) or len(points) < 4:
        return None
    values = [finite_float(value) for value in points[:4]]
    if any(value is None for value in values):
        return None
    x1, y1, x2, y2 = (float(value) for value in values)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def parse_annotations(
    annotation_paths: Sequence[Path],
    label_schema: Mapping[str, Any],
    videos: Mapping[int, VideoMeta],
    exclude_occluded: bool,
    skipped: list[dict[str, Any]],
) -> tuple[list[QueryRecord], list[GTBox], dict[str, Any]]:
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda values, **_: values  # type: ignore[assignment]

    query_label_ids = label_schema["query_label_ids"]
    category_by_label_id = label_schema["category_by_label_id"]
    spec_names = label_schema["spec_names"]
    queries: list[QueryRecord] = []
    boxes: list[GTBox] = []
    audit_counts: Counter[str] = Counter()
    root_keys: set[str] = set()
    shape_keys: set[str] = set()
    attr_names: set[str] = set()

    for annotation_path in tqdm(annotation_paths, desc="Parsing annotations", unit="task"):
        task_id = task_id_from_path(annotation_path)
        if task_id is None or task_id not in videos:
            skipped.append(skip_record("annotation", task_id or "", "", "missing_task_metadata", str(annotation_path)))
            continue
        video = videos[task_id]
        try:
            annotation = load_json(annotation_path)
        except Exception as exc:
            skipped.append(skip_record("annotation", task_id, "", "bad_annotation_json", str(exc)))
            continue
        root_keys.update(annotation.keys())

        task_queries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tag in annotation.get("tags") or []:
            try:
                label_id = int(tag.get("label_id", -1))
            except (TypeError, ValueError):
                continue
            if label_id not in query_label_ids:
                continue
            attrs = attributes_to_dict(tag.get("attributes") or [], spec_names)
            attr_names.update(attrs)
            query_id = canonical_id(pick_attr(attrs, ("query_id", "queryid", "qid")))
            query_text = pick_attr(attrs, ("query_text", "query", "text"))
            if not query_id:
                skipped.append(skip_record("query_parse", task_id, "", "missing_query_id", f"tag={tag.get('id')}"))
                continue
            try:
                frame = int(tag["frame"])
            except (KeyError, TypeError, ValueError):
                skipped.append(skip_record("query_parse", task_id, query_id, "invalid_query_frame", f"tag={tag.get('id')}"))
                continue
            task_queries[query_id].append({"frame": frame, "query_text": query_text})

        valid_query_ids: set[str] = set()
        for query_id, candidates in sorted(task_queries.items()):
            unique_frames = sorted({int(item["frame"]) for item in candidates})
            if len(unique_frames) != 1:
                skipped.append(skip_record("query_parse", task_id, query_id, "conflicting_query_frames", json.dumps(unique_frames)))
                continue
            frame = unique_frames[0]
            if frame < video.start_frame or frame > video.stop_frame:
                skipped.append(skip_record("query_parse", task_id, query_id, "query_frame_out_of_bounds", str(frame)))
                continue
            query_texts = list(dict.fromkeys(item["query_text"] for item in candidates if item["query_text"]))
            if not query_texts:
                skipped.append(skip_record("query_parse", task_id, query_id, "missing_query_text", ""))
                continue
            relative_frame = frame - video.start_frame
            queries.append(
                QueryRecord(
                    task_id=task_id,
                    task_name=video.task_name,
                    video_id=video.video_id,
                    query_id=query_id,
                    query_text=" || ".join(query_texts),
                    query_frame=frame,
                    query_timestamp=relative_frame / video.fps,
                    query_relative_position=relative_frame / max(video.total_frames - 1, 1),
                )
            )
            valid_query_ids.add(query_id)

        def emit_group(
            category: str,
            raw_track_id: str,
            group_key: tuple[str, str, str],
            shapes: Sequence[tuple[Mapping[str, Any], Mapping[str, str]]],
            source_type: str,
        ) -> None:
            query_id, object_id, object_name = group_key
            if query_id not in valid_query_ids:
                skipped.append(skip_record("gt_parse", task_id, query_id, "gt_references_missing_query", raw_track_id))
                return
            emitted = 0
            rejection_counts: Counter[str] = Counter()
            for shape, attrs in shapes:
                bbox = valid_box_from_shape(shape, exclude_occluded)
                if bbox is None:
                    if bool(shape.get("outside", False)):
                        rejection_counts["outside_true"] += 1
                    elif exclude_occluded and bool(shape.get("occluded", False)):
                        rejection_counts["occluded_excluded"] += 1
                    else:
                        rejection_counts["invalid_bbox"] += 1
                    continue
                try:
                    frame_idx = int(shape["frame"])
                except (KeyError, TypeError, ValueError):
                    rejection_counts["invalid_frame"] += 1
                    continue
                boxes.append(
                    GTBox(
                        task_id=task_id,
                        query_id=query_id,
                        category=category,
                        gt_object_id=object_id,
                        track_id=raw_track_id,
                        object_name=object_name,
                        frame_idx=frame_idx,
                        bbox=bbox,
                        occluded=bool(shape.get("occluded", False)),
                        source_type=source_type,
                        attributes=dict(attrs),
                    )
                )
                emitted += 1
            if emitted == 0:
                detail = {
                    "category": category,
                    "track_id": raw_track_id,
                    "gt_object_id": object_id,
                    "object_name": object_name,
                    "source_type": source_type,
                    "num_shapes": len(shapes),
                    "rejections": dict(sorted(rejection_counts.items())),
                }
                skipped.append(
                    skip_record(
                        "gt_parse",
                        task_id,
                        query_id,
                        "gt_track_has_no_valid_bbox",
                        json.dumps(detail, ensure_ascii=False, sort_keys=True),
                    )
                )

        for track in annotation.get("tracks") or []:
            try:
                label_id = int(track.get("label_id", -1))
            except (TypeError, ValueError):
                continue
            category = category_by_label_id.get(label_id)
            if category is None:
                continue
            raw_track_id = canonical_id(track.get("id")) or "unknown"
            track_attrs = attributes_to_dict(track.get("attributes") or [], spec_names)
            attr_names.update(track_attrs)
            groups: dict[tuple[str, str, str], list[tuple[Mapping[str, Any], Mapping[str, str]]]] = defaultdict(list)
            for shape in track.get("shapes") or []:
                shape_keys.update(shape.keys())
                audit_counts["track_shapes"] += 1
                shape_attrs = attributes_to_dict(shape.get("attributes") or [], spec_names)
                attrs = {**track_attrs, **shape_attrs}
                attr_names.update(attrs)
                query_id = canonical_id(pick_attr(attrs, ("query_id", "queryid", "qid")))
                object_id = canonical_id(pick_attr(attrs, ("object_id", "objectid", "gt_object_id")))
                object_name = pick_attr(attrs, ("object_name", "object", "noun", "name"))
                if not query_id or not object_id:
                    skipped.append(skip_record("gt_parse", task_id, query_id, "track_shape_missing_identity", raw_track_id))
                    continue
                groups[(query_id, object_id, object_name)].append((shape, attrs))
            for group_number, (group_key, shapes) in enumerate(sorted(groups.items()), start=1):
                track_id = raw_track_id if len(groups) == 1 else f"{raw_track_id}:identity_{group_number}"
                emit_group(category, track_id, group_key, shapes, "cvat_track")

        standalone: dict[tuple[str, str, str, str], list[tuple[Mapping[str, Any], Mapping[str, str]]]] = defaultdict(list)
        for shape in annotation.get("shapes") or []:
            shape_keys.update(shape.keys())
            audit_counts["standalone_shapes"] += 1
            try:
                label_id = int(shape.get("label_id", -1))
            except (TypeError, ValueError):
                continue
            category = category_by_label_id.get(label_id)
            if category is None:
                continue
            attrs = attributes_to_dict(shape.get("attributes") or [], spec_names)
            attr_names.update(attrs)
            query_id = canonical_id(pick_attr(attrs, ("query_id", "queryid", "qid")))
            object_id = canonical_id(pick_attr(attrs, ("object_id", "objectid", "gt_object_id")))
            object_name = pick_attr(attrs, ("object_name", "object", "noun", "name"))
            if not query_id or not object_id:
                skipped.append(skip_record("gt_parse", task_id, query_id, "standalone_shape_missing_identity", str(shape.get("id", ""))))
                continue
            standalone[(category, query_id, object_id, object_name)].append((shape, attrs))
        for (category, query_id, object_id, object_name), shapes in sorted(standalone.items()):
            track_id = f"standalone:{normalized_name(category)}:q{query_id}:o{object_id}"
            emit_group(category, track_id, (query_id, object_id, object_name), shapes, "standalone_shape_group")
            audit_counts["standalone_shape_groups"] += 1

        audit_counts["annotation_files"] += 1
        audit_counts["query_tags"] += sum(len(items) for items in task_queries.values())

    audit = {
        "annotation_root_keys": sorted(root_keys),
        "shape_keys": sorted(shape_keys),
        "attribute_names_seen": sorted(attr_names),
        "outside_field_present": "outside" in shape_keys,
        "occluded_field_present": "occluded" in shape_keys,
        "visibility_field_present": "visibility" in shape_keys,
        "counts": dict(sorted(audit_counts.items())),
    }
    return queries, boxes, audit


def load_split(path: Path | None) -> set[tuple[int, str | None]] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    suffix = path.suffix.casefold()
    raw_rows: list[Any]
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    elif suffix == ".jsonl":
        raw_rows = read_jsonl(path)
    elif suffix == ".json":
        payload = load_json(path)
        raw_rows = payload if isinstance(payload, list) else payload.get("results", payload.get("items", []))
    else:
        raw_rows = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    selected: set[tuple[int, str | None]] = set()
    for row in raw_rows:
        if isinstance(row, str):
            parts = [part.strip() for part in re.split(r"[,\t ]+", row, maxsplit=1)]
            task_raw, query_raw = parts[0], parts[1] if len(parts) > 1 else ""
        elif isinstance(row, Mapping):
            task_raw = next((row[key] for key in ("task_id", "task", "id") if key in row), "")
            query_raw = next((row[key] for key in ("query_id", "query", "qid") if key in row), "")
        else:
            continue
        match = re.search(r"\d+", str(task_raw))
        if not match:
            raise ValueError(f"Split row has no task ID: {row!r}")
        query_id = canonical_id(query_raw) or None
        selected.add((int(match.group()), query_id))
    if not selected:
        raise ValueError(f"Split file contains no usable rows: {path}")
    return selected


def load_runtime_split(args: argparse.Namespace) -> set[tuple[int, str | None]] | None:
    split = getattr(args, "split", None)
    if not split:
        return load_split(args.split_file)
    task_splits = {}
    for row in json_results(load_json(args.split_file)):
        tid = int(row["task_id"])
        value = str(row["split"]).strip().lower()
        if tid in task_splits or value not in {"train", "val", "test"}:
            raise ValueError(f"Duplicate task or unknown indexed split for task {tid}")
        task_splits[tid] = value
    selected = set()
    with (args.data_root / "queries.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            tid = int(row["task_id"])
            if row["split"].strip().lower() != task_splits.get(tid):
                raise ValueError(f"Query and task split indexes disagree for task {tid}")
            if task_splits[tid] == split:
                key = (tid, canonical_id(row["query_id"]))
                if not key[1] or key in selected:
                    raise ValueError(f"Missing or duplicate query ID in indexed split {split}: {key}")
                selected.add(key)
    expected_tasks = {tid for tid, value in task_splits.items() if value == split}
    if not selected or {tid for tid, _ in selected} != expected_tasks:
        raise ValueError(f"Missing indexed queries for split {split}")
    return selected


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def official_validation_path(args: argparse.Namespace) -> Path:
    return (args.data_root / OFFICIAL_VALIDATION_RELATIVE_PATH).resolve()


def split_role(args: argparse.Namespace) -> str:
    if args.allow_all:
        return "all_development_only"
    if getattr(args, "split", None):
        return "official_validation" if args.split == "val" else f"indexed_{args.split}"
    if args.split_file is not None and args.split_file.resolve() == official_validation_path(args):
        return "official_validation"
    return "explicit_custom_split"


def query_key_set_sha256(keys: Iterable[tuple[int, str]]) -> str:
    return canonical_json_sha256(
        [[task_id, query_id] for task_id, query_id in sorted(set(keys))]
    )


def validate_runtime_split_contract(
    args: argparse.Namespace,
    actual_keys: Iterable[tuple[int, str]],
    stage: str,
) -> dict[str, Any]:
    """Bind prepare/infer/evaluate to the requested split, independently of GT."""
    actual = {(int(task_id), canonical_id(query_id)) for task_id, query_id in actual_keys}
    if not actual:
        raise ValueError(f"{stage}: prepared query set is empty")
    selected = load_runtime_split(args)
    role = split_role(args)
    if selected is None:
        if not args.allow_all:
            raise AssertionError("A missing split is only legal with --allow-all")
        LOGGER.warning(
            "%s uses --allow-all (%d tasks / %d queries); this is not the official benchmark run",
            stage,
            len({task_id for task_id, _ in actual}),
            len(actual),
        )
    else:
        outside = sorted(
            key for key in actual if key not in selected and (key[0], None) not in selected
        )
        if outside:
            preview = ", ".join(f"task={task_id},query={query_id}" for task_id, query_id in outside[:20])
            raise ValueError(
                f"{stage}: {len(outside)} prepared queries fall outside --split-file: {preview}"
            )
        has_task_wildcards = any(query_id is None for _, query_id in selected)
        if not has_task_wildcards:
            expected = {
                (task_id, canonical_id(query_id))
                for task_id, query_id in selected
                if query_id is not None
            }
            if args.limit_queries is None and actual != expected:
                missing = sorted(expected - actual)
                extra = sorted(actual - expected)
                raise ValueError(
                    f"{stage}: prepared query set does not exactly match --split-file "
                    f"(missing={len(missing)}, extra={len(extra)})"
                )
            if args.limit_queries is not None and not actual.issubset(expected):
                raise ValueError(f"{stage}: --limit-queries result is not a subset of --split-file")
        if role == "official_validation":
            official_exact = {
                (task_id, canonical_id(query_id))
                for task_id, query_id in selected
                if query_id is not None
            }
            official_tasks = {task_id for task_id, _ in official_exact}
            if any(query_id is None for _, query_id in selected):
                raise ValueError("Official Validation split must contain exact task/query rows, not task wildcards")
            if (
                len(official_tasks) != OFFICIAL_VALIDATION_NUM_TASKS
                or len(official_exact) != OFFICIAL_VALIDATION_NUM_QUERIES
            ):
                raise ValueError(
                    "Official Validation split cardinality changed: "
                    f"expected {OFFICIAL_VALIDATION_NUM_TASKS} tasks/{OFFICIAL_VALIDATION_NUM_QUERIES} queries, "
                    f"found {len(official_tasks)} tasks/{len(official_exact)} queries"
                )
            if args.limit_queries is None and (
                len({task_id for task_id, _ in actual}) != OFFICIAL_VALIDATION_NUM_TASKS
                or len(actual) != OFFICIAL_VALIDATION_NUM_QUERIES
            ):
                raise ValueError(
                    f"{stage}: official run must contain exactly "
                    f"{OFFICIAL_VALIDATION_NUM_TASKS} tasks/{OFFICIAL_VALIDATION_NUM_QUERIES} queries"
                )
    return {
        "role": role,
        "split_file": str(args.split_file.resolve()) if args.split_file else None,
        "split_file_sha256": file_sha256(args.split_file) if args.split_file else None,
        **({"queries_index_sha256": file_sha256(args.data_root / "queries.csv")}
           if getattr(args, "split", None) else {}),
        "num_tasks": len({task_id for task_id, _ in actual}),
        "num_queries": len(actual),
        "query_key_set_sha256": query_key_set_sha256(actual),
        "limit_queries": args.limit_queries,
        "official_run": (
            role == "official_validation"
            and args.limit_queries is None
            and args.context_mode == "prefix"
            and args.sampling_strategy == DEFAULT_SAMPLING_STRATEGY
            and math.isclose(args.lookback_seconds, DEFAULT_LOOKBACK_SECONDS)
            and args.frame_cap == DEFAULT_FRAME_CAP
        ),
    }


def in_split(query: QueryRecord, selected: set[tuple[int, str | None]] | None) -> bool:
    return selected is None or (query.task_id, None) in selected or (query.task_id, query.query_id) in selected


def validate_split_selection(
    selected: set[tuple[int, str | None]] | None,
    queries: Sequence[QueryRecord],
) -> None:
    if selected is None:
        return
    discovered = {(query.task_id, query.query_id) for query in queries}
    tasks = {task_id for task_id, _ in discovered}
    unmatched = [
        (task_id, query_id)
        for task_id, query_id in sorted(selected, key=lambda item: (item[0], item[1] or ""))
        if (task_id not in tasks if query_id is None else (task_id, query_id) not in discovered)
    ]
    if unmatched:
        preview = ", ".join(
            f"task={task_id},query={query_id if query_id is not None else '*'}"
            for task_id, query_id in unmatched[:20]
        )
        raise ValueError(
            f"Split contains {len(unmatched)} task/query entries absent from parsed annotations: {preview}"
        )


def largest_remainder_budgets(weights: Sequence[float], total_budget: int) -> list[int]:
    if total_budget <= 0 or sum(weights) <= 0:
        return [0] * len(weights)
    quotas = [total_budget * weight / sum(weights) for weight in weights]
    budgets = [math.floor(quota) for quota in quotas]
    remaining = total_budget - sum(budgets)
    order = sorted(range(len(weights)), key=lambda index: (-(quotas[index] - budgets[index]), index))
    for index in order[:remaining]:
        budgets[index] += 1
    return budgets


def visible_intervals(duration: float, context_end: float) -> tuple[list[tuple[float, float] | None], list[float]]:
    intervals: list[tuple[float, float] | None] = []
    durations: list[float] = []
    for left_ratio, right_ratio in STRATEGY_E_SEGMENTS:
        left = left_ratio * duration
        right = right_ratio * duration
        visible_right = min(right, context_end)
        if visible_right + 1e-12 < left:
            intervals.append(None)
            durations.append(0.0)
        else:
            intervals.append((left, max(left, visible_right)))
            durations.append(max(0.0, visible_right - left))
    return intervals, durations


def direct_fps_timestamps(interval: tuple[float, float], fps: float) -> list[float]:
    left, right = interval
    if right < left - 1e-12:
        return []
    if math.isclose(left, right, abs_tol=1e-12):
        return [left]
    count = int(math.floor((right - left) * fps + 1e-9)) + 1
    return [left + index / fps for index in range(count) if left + index / fps <= right + 1e-9]


def uniform_timestamps(interval: tuple[float, float], count: int) -> list[float]:
    if count <= 0:
        return []
    left, right = interval
    if count == 1 or math.isclose(left, right, abs_tol=1e-12):
        return [(left + right) / 2.0]
    width = right - left
    return [left + (index + 0.5) * width / count for index in range(count)]


def timestamp_to_frame(timestamp: float, video: VideoMeta) -> int:
    relative = int(math.floor(timestamp * video.fps + 0.5 + 1e-12))
    relative = min(max(relative, 0), video.total_frames - 1)
    return video.start_frame + relative


def evenly_reduce(values: Sequence[int], count: int) -> list[int]:
    if len(values) <= count:
        return list(values)
    if count == 1:
        return [values[len(values) // 2]]
    indices = [round(index * (len(values) - 1) / (count - 1)) for index in range(count)]
    return [values[index] for index in sorted(set(indices))]


def uniform_endpoint_frames(start_frame: int, end_frame: int, budget: int) -> list[int]:
    """Endpoint-inclusive uniform integer frames; identical to the coverage audit."""
    if end_frame < start_frame:
        return []
    available = end_frame - start_frame + 1
    if available <= budget:
        return list(range(start_frame, end_frame + 1))
    if budget == 1:
        return [end_frame]
    width = end_frame - start_frame
    frames = sorted(
        {
            int(math.floor(start_frame + index * width / (budget - 1) + 0.5))
            for index in range(budget)
        }
    )
    if len(frames) != budget:
        selected = set(frames)
        for frame in range(start_frame, end_frame + 1):
            if len(selected) >= budget:
                break
            selected.add(frame)
        frames = sorted(selected)
    if len(frames) != budget or frames[0] != start_frame or frames[-1] != end_frame:
        raise AssertionError("prefix-uniform endpoint sampling invariant failed")
    return frames


def sample_prefix_uniform(
    video: VideoMeta,
    query: QueryRecord,
    frame_cap: int,
    lookback_seconds: float,
    context_mode: str,
) -> dict[str, Any]:
    if context_mode != "prefix":
        raise ValueError("prefix-uniform sampling requires --context-mode prefix")
    requested_frame_count = max(1, int(math.floor(lookback_seconds * video.fps + 0.5)))
    window_start = max(video.start_frame, query.query_frame - requested_frame_count + 1)
    frames = uniform_endpoint_frames(window_start, query.query_frame, frame_cap)
    return {
        "strategy": "prefix-uniform",
        "strategy_name": "Query-anchored fixed-window endpoint-inclusive uniform sampling",
        "lookback_seconds": float(lookback_seconds),
        "requested_window_frames": requested_frame_count,
        "actual_window_start_frame": window_start,
        "actual_window_end_frame": query.query_frame,
        "actual_available_frames": query.query_frame - window_start + 1,
        "sampled_frame_ids": frames,
        "sampled_timestamps": [(frame - video.start_frame) / video.fps for frame in frames],
        "cap_applied": len(frames) == frame_cap and query.query_frame - window_start + 1 > frame_cap,
        "endpoint_inclusive": True,
    }


def sample_strategy_e(video: VideoMeta, query: QueryRecord, frame_cap: int, context_mode: str) -> dict[str, Any]:
    """GT-independent Strategy-E sampling, matching analyze_sampling_coverage.py."""
    last_timestamp = (video.total_frames - 1) / video.fps
    context_end = query.query_timestamp if context_mode == "prefix" else last_timestamp
    intervals, durations = visible_intervals(video.duration_seconds, context_end)
    weights = [duration * fps for duration, fps in zip(durations, STRATEGY_E_FPS)]
    raw_weight = sum(weights)
    direct_timestamps: list[float] = []
    for interval, fps in zip(intervals, STRATEGY_E_FPS):
        if interval is not None:
            direct_timestamps.extend(direct_fps_timestamps(interval, fps))
    direct_frames = sorted({timestamp_to_frame(timestamp, video) for timestamp in direct_timestamps})
    if context_mode == "prefix":
        direct_frames = [frame for frame in direct_frames if frame <= query.query_frame]

    cap_applied = raw_weight > frame_cap + 1e-12 or len(direct_frames) > frame_cap
    budgets = [0, 0, 0]
    if cap_applied:
        budgets = largest_remainder_budgets(weights, frame_cap)
        if not any(budgets):
            active = next((index for index, interval in enumerate(intervals) if interval is not None), 0)
            budgets[active] = 1
        timestamps = [
            timestamp
            for interval, budget in zip(intervals, budgets)
            if interval is not None
            for timestamp in uniform_timestamps(interval, budget)
        ]
    else:
        timestamps = direct_timestamps
        for timestamp in timestamps:
            for index, interval in enumerate(intervals):
                if interval is not None and interval[0] - 1e-9 <= timestamp <= interval[1] + 1e-9:
                    budgets[index] += 1
                    break
    frames = sorted({timestamp_to_frame(timestamp, video) for timestamp in timestamps})
    if context_mode == "prefix":
        frames = [frame for frame in frames if frame <= query.query_frame]
    frames = evenly_reduce(frames, frame_cap)
    return {
        "strategy": "E",
        "strategy_name": "Gentle Decay",
        "segment_ratios": [list(item) for item in STRATEGY_E_SEGMENTS],
        "segment_fps": list(STRATEGY_E_FPS),
        "sampled_frame_ids": frames,
        "sampled_timestamps": [(frame - video.start_frame) / video.fps for frame in frames],
        "raw_sampling_weight": raw_weight,
        "cap_applied": cap_applied,
        "segment_visible_durations": durations,
        "segment_raw_weights": weights,
        "segment_budgets_before_dedup": budgets,
    }


def parse_json_list(value: str) -> list[Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = [item.strip() for item in value.strip("[]").split(",") if item.strip()]
    return parsed if isinstance(parsed, list) else []


def validate_sampling_reference(
    reference_path: Path,
    manifests: Sequence[Mapping[str, Any]],
) -> None:
    expected_contexts = {str(item.get("context_mode", "")) for item in manifests}
    expected_caps = {int(item.get("frame_cap", 0)) for item in manifests}
    if len(expected_contexts) != 1 or len(expected_caps) != 1:
        raise ValueError("Sampling manifests mix context modes or frame caps")
    expected_context = next(iter(expected_contexts))
    expected_cap = next(iter(expected_caps))
    reference: dict[tuple[int, str], list[int]] = {}
    with reference_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            strategy = str(row.get("strategy", row.get("strategy_code", ""))).strip().upper()
            if strategy and strategy != "E" and not strategy.startswith("E ") and not strategy.startswith("E-"):
                continue
            row_context = str(row.get("context_mode", row.get("context", ""))).strip().casefold()
            if row_context and row_context != expected_context.casefold():
                continue
            row_cap_raw = row.get("frame_cap", row.get("max_frames", ""))
            if str(row_cap_raw).strip():
                row_cap = first_int(row_cap_raw)
                if row_cap is None or row_cap != expected_cap:
                    continue
            task = first_int(row.get("task_id"))
            query_id = canonical_id(row.get("query_id"))
            raw_frames = row.get("sampled_frame_ids", row.get("sampled_frames", ""))
            if task is None or not query_id or not raw_frames:
                continue
            key = (task, query_id)
            frames = [int(value) for value in parse_json_list(raw_frames)]
            if key in reference and reference[key] != frames:
                raise ValueError(
                    f"Sampling reference has conflicting Strategy-E rows for task={task} query={query_id}"
                )
            reference[key] = frames
    checked = 0
    mismatches: list[str] = []
    missing: list[str] = []
    for manifest in manifests:
        key = (int(manifest["task_id"]), canonical_id(manifest["query_id"]))
        if key not in reference:
            missing.append(f"task={key[0]} query={key[1]}")
            continue
        actual = [int(frame["original_frame_idx"]) for frame in manifest["frames"]]
        if actual != reference[key]:
            mismatches.append(f"task={key[0]} query={key[1]}")
        checked += 1
    if mismatches:
        preview = ", ".join(mismatches[:10])
        raise ValueError(f"Strategy-E manifest differs from prior analysis for {len(mismatches)} queries: {preview}")
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Sampling reference lacks matching E/{expected_context}/{expected_cap} rows "
            f"for {len(missing)} selected queries: {preview}"
        )
    LOGGER.info("Verified exact Strategy-E frame IDs against %s for %d queries", reference_path, checked)


def aggregate_gt_slots(
    queries: Sequence[QueryRecord],
    boxes: Sequence[GTBox],
    manifests: Mapping[tuple[int, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    box_groups: dict[tuple[int, str, str], list[GTBox]] = defaultdict(list)
    for box in boxes:
        box_groups[(box.task_id, box.query_id, box.category)].append(box)
    slots: list[dict[str, Any]] = []
    for query in queries:
        manifest = manifests[(query.task_id, query.query_id)]
        sampled = {int(frame["original_frame_idx"]) for frame in manifest["frames"]}
        context_mode = str(manifest.get("context_mode", "prefix"))
        for category in CATEGORIES:
            all_category_boxes = sorted(
                box_groups.get((query.task_id, query.query_id, category), []),
                key=lambda item: (item.track_id, item.frame_idx, item.gt_object_id),
            )
            category_boxes = [
                box
                for box in all_category_boxes
                if context_mode != "prefix" or box.frame_idx <= query.query_frame
            ]
            all_track_ids = {box.track_id for box in all_category_boxes}
            retained_track_ids = {box.track_id for box in category_boxes}
            track_groups: dict[str, list[GTBox]] = defaultdict(list)
            for box in category_boxes:
                track_groups[box.track_id].append(box)
            tracks = []
            for track_id, track_boxes in sorted(track_groups.items()):
                first = track_boxes[0]
                tracks.append(
                    {
                        "track_id": track_id,
                        "gt_object_id": first.gt_object_id,
                        "source_type": first.source_type,
                        "boxes": [
                            {
                                "frame_idx": item.frame_idx,
                                "bbox": list(item.bbox),
                                "occluded": item.occluded,
                            }
                            for item in track_boxes
                        ],
                    }
                )
            slots.append(
                {
                    "task_id": query.task_id,
                    "query_id": query.query_id,
                    "category": category,
                    "gt_present": bool(tracks),
                    "num_gt_tracks": len(tracks),
                    "num_gt_tracks_before_context_filter": len(all_track_ids),
                    "num_gt_tracks_excluded_by_context": len(all_track_ids - retained_track_ids),
                    "num_gt_boxes_excluded_by_context": len(all_category_boxes) - len(category_boxes),
                    "sampling_reachable": any(item.frame_idx in sampled for item in category_boxes),
                    "tracks": tracks,
                }
            )
    return slots


def default_sampling_reference(data_root: Path) -> Path | None:
    candidates = sorted(data_root.rglob("query_sampling_analysis.csv"))
    return candidates[0] if candidates else None


def prepare_stage(args: argparse.Namespace) -> None:
    paths = discover_schema_paths(args.data_root)
    label_schema = build_label_schema(paths["labels_path"])
    selected = load_runtime_split(args)
    annotation_paths = sorted(paths["annotation_dir"].glob("task_*.json"))
    if selected is not None:
        selected_tasks = {tid for tid, _ in selected}
        annotation_paths = [p for p in annotation_paths if task_id_from_path(p) in selected_tasks]
    task_ids = [task_id for path in annotation_paths if (task_id := task_id_from_path(path)) is not None]
    tasks_by_id: dict[int, Mapping[str, Any]] = {}
    if paths["tasks_path"]:
        for item in json_results(load_json(paths["tasks_path"])):
            task_id = first_int(item.get("id"), item.get("task_id"))
            if task_id is not None:
                tasks_by_id[task_id] = item
    skipped: list[dict[str, Any]] = []
    videos = build_video_metadata(task_ids, paths, tasks_by_id, args.video_root, args.default_fps, skipped)
    queries, boxes, audit = parse_annotations(
        annotation_paths, label_schema, videos, args.exclude_occluded, skipped
    )
    validate_split_selection(selected, queries)
    if selected is None:
        LOGGER.warning("--allow-all selected; using every discovered benchmark query (development only)")
    else:
        LOGGER.info("Applying task/query split from %s", args.split_file)
    queries = sorted(
        (query for query in queries if in_split(query, selected)),
        key=lambda item: (item.task_id, item.query_frame, item.query_id),
    )
    if args.limit_queries is not None:
        queries = queries[: args.limit_queries]
    if not queries:
        raise ValueError("No queries remain after split selection")
    query_keys = {(query.task_id, query.query_id) for query in queries}
    split_provenance = validate_runtime_split_contract(args, query_keys, "prepare")
    boxes = [box for box in boxes if (box.task_id, box.query_id) in query_keys]

    manifest_records: list[dict[str, Any]] = []
    query_records: list[dict[str, Any]] = []
    cache_root = (args.output_dir / "frame_cache").resolve()
    for query in queries:
        video = videos[query.task_id]
        if args.sampling_strategy == "prefix-uniform":
            sampled = sample_prefix_uniform(
                video,
                query,
                args.frame_cap,
                args.lookback_seconds,
                args.context_mode,
            )
        else:
            sampled = sample_strategy_e(video, query, args.frame_cap, args.context_mode)
        frames = []
        for index, (frame_idx, timestamp) in enumerate(
            zip(sampled["sampled_frame_ids"], sampled["sampled_timestamps"])
        ):
            frames.append(
                {
                    "sample_id": f"F{index:03d}",
                    "original_frame_idx": frame_idx,
                    "relative_video_frame_idx": frame_idx - video.start_frame,
                    "timestamp": timestamp,
                    "path": str(cache_root / f"task_{query.task_id}" / f"frame_{frame_idx:08d}.png"),
                    "width": video.width,
                    "height": video.height,
                }
            )
        common = {
            "task_id": query.task_id,
            "task_name": query.task_name,
            "video_id": query.video_id,
            "query_id": query.query_id,
            "query_frame": query.query_frame,
            "query_timestamp": query.query_timestamp,
            "query_relative_position": query.query_relative_position,
            "video_duration": video.duration_seconds,
            "video_total_frames": video.total_frames,
            "video_fps": video.fps,
            "video_width": video.width,
            "video_height": video.height,
            "video_start_frame": video.start_frame,
            "actual_video_path": video.actual_video_path,
        }
        manifest_records.append(
            {
                **common,
                "context_mode": args.context_mode,
                "frame_cap": args.frame_cap,
                "sampling": {key: value for key, value in sampled.items() if not key.startswith("sampled_")},
                "frames": frames,
            }
        )
        query_records.append({**common, "query_text": query.query_text})

    if args.sampling_strategy == "strategy-e":
        reference = args.sampling_reference or default_sampling_reference(args.data_root)
        if reference and reference.is_file() and not args.skip_sampling_reference_check:
            validate_sampling_reference(reference, manifest_records)
        elif not args.skip_sampling_reference_check:
            LOGGER.warning("No prior Strategy-E sampling CSV found; exact reference comparison was skipped")
    elif args.sampling_reference:
        raise ValueError("--sampling-reference is only valid with --sampling-strategy strategy-e")

    manifest_map = {(int(item["task_id"]), canonical_id(item["query_id"])): item for item in manifest_records}
    gt_slots = aggregate_gt_slots(queries, boxes, manifest_map)
    excluded_context_boxes = sum(int(slot["num_gt_boxes_excluded_by_context"]) for slot in gt_slots)
    excluded_context_tracks = sum(int(slot["num_gt_tracks_excluded_by_context"]) for slot in gt_slots)
    if excluded_context_boxes:
        LOGGER.info(
            "Excluded %d post-query GT boxes from %d tracks under context-mode=%s",
            excluded_context_boxes,
            excluded_context_tracks,
            args.context_mode,
        )
    write_jsonl(args.output_dir / "sampled_frame_manifest.jsonl", manifest_records)
    write_jsonl(args.output_dir / "queries.jsonl", query_records)
    write_jsonl(args.output_dir / "gt_slots.jsonl", gt_slots)
    dump_json(args.output_dir / "split_provenance.json", split_provenance)
    write_skipped(args.output_dir / "skipped_samples.csv", skipped)
    write_skipped(
        args.output_dir / "gt_track_exclusions.csv",
        [
            row
            for row in skipped
            if row.get("reason") == "gt_track_has_no_valid_bbox"
            and (first_int(row.get("task_id")), canonical_id(row.get("query_id")))
            in query_keys
        ],
    )
    query_frame_by_key = {
        (query.task_id, query.query_id): query.query_frame for query in queries
    }
    context_exclusion_rows = [
        {
            "task_id": int(slot["task_id"]),
            "query_id": canonical_id(slot["query_id"]),
            "category": str(slot["category"]),
            "query_frame": query_frame_by_key[
                (int(slot["task_id"]), canonical_id(slot["query_id"]))
            ],
            "num_gt_boxes_excluded_by_context": int(slot["num_gt_boxes_excluded_by_context"]),
            "num_gt_tracks_excluded_by_context": int(slot["num_gt_tracks_excluded_by_context"]),
        }
        for slot in gt_slots
        if int(slot["num_gt_boxes_excluded_by_context"]) > 0
    ]
    write_csv(
        args.output_dir / "gt_context_exclusions.csv",
        context_exclusion_rows,
        (
            "task_id",
            "query_id",
            "category",
            "query_frame",
            "num_gt_boxes_excluded_by_context",
            "num_gt_tracks_excluded_by_context",
        ),
    )
    (args.output_dir / "prompt.txt").write_text(
        "--- JOINT SYSTEM PROMPT ---\n\n"
        + SYSTEM_PROMPT
        + "\n\n--- JOINT USER TEMPLATE ---\n\n"
        + USER_PROMPT_TEMPLATE
        + "\n\n--- SEPARATE SYSTEM PROMPT TEMPLATE ---\n\n"
        + SEPARATE_SYSTEM_PROMPT_TEMPLATE
        + "\n\n--- SEPARATE USER TEMPLATE ---\n\n"
        + SEPARATE_USER_PROMPT_TEMPLATE
        + "\n",
        encoding="utf-8",
    )
    audit.update(
        {
            "detected_paths": {key: str(value) if value else None for key, value in paths.items()},
            "query_id_field": "Query tag CVAT attribute query_id",
            "query_timestamp_source": "(tag.frame - video.start_frame) / video_fps",
            "category_source": "track/shape label_id mapped through labels.json",
            "object_id_source": "track/shape CVAT attribute object_id",
            "track_id_source": "track.id; stable synthetic ID for top-level shapes",
            "bbox_source": "shape.frame and shape.points[:4]",
            "valid_bbox_rule": "outside=false; occluded retained unless --exclude-occluded",
            "gt_episode_contract": (
                "Each annotated category track is GT for the latest intention-state episode; "
                "the evaluator treats this as a dataset contract."
            ),
            "context_gt_rule": "prefix excludes bbox frames strictly after query_frame",
            "video_metadata_sources": [
                str(paths.get("data_meta_dir")),
                str(paths.get("video_length_csv")),
                str(paths.get("video_inventory_csv")),
            ],
            "video_root": str(args.video_root.resolve()),
            "num_selected_queries": len(queries),
            "num_gt_boxes": len(boxes),
            "num_gt_slots": len(gt_slots),
            "num_gt_boxes_excluded_by_context": excluded_context_boxes,
            "num_gt_tracks_excluded_by_context": excluded_context_tracks,
        }
    )
    dump_json(args.output_dir / "schema_audit.json", audit)
    dump_evaluation_config(args, args.output_dir / "evaluation_config.json")
    LOGGER.info("Prepared %d queries, %d slots, and %d GT boxes", len(queries), len(gt_slots), len(boxes))


class ModelAdapter:
    def generate(
        self,
        query: Mapping[str, Any],
        frames: Sequence[Mapping[str, Any]],
        target_category: str | None = None,
    ) -> str:
        raise NotImplementedError


def build_multimodal_messages(
    query: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    image_factory: Any,
    target_category: str | None = None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for frame in frames:
        content.append(
            {
                "type": "text",
                "text": f"[{frame['sample_id']} | timestamp={float(frame['timestamp']):.6f}s]",
            }
        )
        content.append(image_factory(frame))
    if target_category is None:
        system_prompt = SYSTEM_PROMPT
        user_prompt = USER_PROMPT_TEMPLATE.format(
            query_timestamp=float(query["query_timestamp"]),
            query_text=str(query["query_text"]),
        )
    else:
        if target_category not in CATEGORIES:
            raise ValueError(f"Unsupported target category: {target_category}")
        # Use replace rather than str.format because the prompt intentionally
        # contains literal JSON braces.
        system_prompt = SEPARATE_SYSTEM_PROMPT_TEMPLATE.replace(
            "{target_category}", target_category.upper()
        )
        user_prompt = SEPARATE_USER_PROMPT_TEMPLATE.format(
            query_timestamp=float(query["query_timestamp"]),
            query_text=str(query["query_text"]),
            target_category=target_category.upper(),
        )
    content.append(
        {
            "type": "text",
            "text": user_prompt,
        }
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]


class LocalQwen3VLAdapter(ModelAdapter):
    def __init__(self, args: argparse.Namespace) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            ModelClass = AutoModelForImageTextToText
        except ImportError as exc:
            raise RuntimeError(
                "Local Qwen inference requires torch, transformers, and Pillow in the isolated model environment"
            ) from exc
        self.torch = torch
        dtype = {
            "auto": "auto",
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[args.dtype]
        load_kwargs: dict[str, Any] = {
            "device_map": args.device_map,
            "torch_dtype": dtype,
            "local_files_only": True,
            "trust_remote_code": args.trust_remote_code,
        }
        if args.attn_implementation:
            load_kwargs["attn_implementation"] = args.attn_implementation
        LOGGER.info("Loading local model from %s", args.model_path)
        processor_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": args.trust_remote_code,
        }
        if args.image_min_pixels:
            processor_kwargs["min_pixels"] = args.image_min_pixels
        if args.image_max_pixels:
            processor_kwargs["max_pixels"] = args.image_max_pixels
        self.processor = AutoProcessor.from_pretrained(args.model_path, **processor_kwargs)
        self.model = ModelClass.from_pretrained(args.model_path, **load_kwargs).eval()
        self.max_new_tokens = args.max_new_tokens
        self.thinking_mode = args.thinking_mode
        self.do_sample = bool(args.do_sample)
        self.temperature = float(args.temperature)
        self.top_p = float(args.top_p)
        self.top_k = int(args.top_k)
        self.generation_seed = int(args.generation_seed)
        self.thinking_token_budget = int(args.thinking_token_budget)

    def generate(
        self,
        query: Mapping[str, Any],
        frames: Sequence[Mapping[str, Any]],
        target_category: str | None = None,
    ) -> str:
        from PIL import Image

        images: list[Any] = []
        try:
            for frame in frames:
                with Image.open(frame["path"]) as source:
                    images.append(source.convert("RGB"))
            iterator = iter(images)
            messages = build_multimodal_messages(
                query,
                frames,
                lambda _: {"type": "image", "image": next(iterator)},
                target_category,
            )
            template_kwargs: dict[str, Any] = {}
            if self.thinking_mode != "auto":
                template_kwargs["enable_thinking"] = self.thinking_mode == "on"
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **template_kwargs,
            )
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)
            input_length = int(inputs["input_ids"].shape[1])
            generation_kwargs: dict[str, Any] = {
                "do_sample": self.do_sample,
                "max_new_tokens": self.max_new_tokens,
                "use_cache": True,
            }
            if self.thinking_token_budget:
                from transformers import LogitsProcessor, LogitsProcessorList

                think_end_id = self.processor.tokenizer.convert_tokens_to_ids("</think>")
                if think_end_id is None or think_end_id < 0:
                    raise RuntimeError("Tokenizer does not expose a </think> token")

                class ForceThinkEnd(LogitsProcessor):
                    def __init__(self, start_length: int, budget: int, token_id: int) -> None:
                        self.start_length = start_length
                        self.budget = budget
                        self.token_id = token_id

                    def __call__(self, input_ids: Any, scores: Any) -> Any:
                        generated = input_ids[:, self.start_length :]
                        already_closed = bool((generated == self.token_id).any().item())
                        if generated.shape[1] >= self.budget and not already_closed:
                            scores.fill_(float("-inf"))
                            scores[:, self.token_id] = 0.0
                        return scores

                generation_kwargs["logits_processor"] = LogitsProcessorList(
                    [ForceThinkEnd(input_length, self.thinking_token_budget, think_end_id)]
                )
            if self.do_sample:
                seed_text = "|".join(
                    (
                        str(self.generation_seed),
                        str(query.get("task_id", "")),
                        str(query.get("query_id", "")),
                        str(target_category or "joint"),
                    )
                )
                seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)
                self.torch.manual_seed(seed)
                if self.torch.cuda.is_available():
                    self.torch.cuda.manual_seed_all(seed)
                generation_kwargs.update(
                    {
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "top_k": self.top_k,
                    }
                )
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    **generation_kwargs,
                )
            new_tokens = generated[:, input_length:]
            decoded = self.processor.batch_decode(
                new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            # Qwen3-VL-Thinking emits an internal reasoning block even when the
            # requested public answer is JSON-only.  The benchmark parser must
            # score the answer after the final </think>, not braces or quoted
            # examples that may occur inside the reasoning trace.
            if "</think>" in decoded:
                decoded = decoded.rsplit("</think>", 1)[1].strip()
            return decoded
        finally:
            for image in images:
                image.close()


class LocalInternVLAdapter(ModelAdapter):
    """InternVL's official multi-image chat interface with one tile per sampled frame."""

    def __init__(self, args: argparse.Namespace) -> None:
        try:
            import torch
            import torchvision.transforms as transforms
            from torchvision.transforms.functional import InterpolationMode
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Local InternVL inference requires torch, torchvision, and transformers") from exc
        self.torch = torch
        dtype = {
            "auto": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[args.dtype]
        self.dtype = dtype
        self.thinking_mode = str(args.thinking_mode) == "on"
        load_kwargs: dict[str, Any] = {
            "device_map": args.device_map,
            "torch_dtype": dtype,
            "local_files_only": True,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "use_flash_attn": False,
        }
        LOGGER.info("Loading local InternVL model from %s", args.model_path)
        self.model = AutoModel.from_pretrained(args.model_path, **load_kwargs).eval()
        # InternVL's remote model forces eager attention whenever
        # use_flash_attn=False.  Eager attention materializes an O(L^2)
        # matrix and OOMs on the benchmark's long multi-frame sequences even
        # across four 80 GB GPUs.  Transformers Qwen3 supports PyTorch SDPA,
        # which is exact for this inference protocol and memory efficient.
        if args.attn_implementation:
            language_model = getattr(self.model, "language_model", None)
            language_config = getattr(language_model, "config", None)
            if language_config is None:
                raise RuntimeError("InternVL language model config is unavailable")
            language_config._attn_implementation = args.attn_implementation
            LOGGER.info("InternVL language attention implementation: %s", args.attn_implementation)
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            local_files_only=True,
            trust_remote_code=True,
            use_fast=False,
            fix_mistral_regex=True,
        )
        self.model.system_message = SYSTEM_PROMPT
        self.transform = transforms.Compose(
            [
                transforms.Lambda(lambda image: image.convert("RGB") if image.mode != "RGB" else image),
                transforms.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        self.max_new_tokens = int(args.max_new_tokens)
        self.do_sample = bool(args.do_sample)
        self.temperature = float(args.temperature)
        self.top_p = float(args.top_p)
        self.top_k = int(args.top_k)
        self.generation_seed = int(args.generation_seed)
        self.thinking_token_budget = int(args.thinking_token_budget)

    def generate(
        self,
        query: Mapping[str, Any],
        frames: Sequence[Mapping[str, Any]],
        target_category: str | None = None,
    ) -> str:
        from PIL import Image

        if target_category is None:
            base_system_prompt = SYSTEM_PROMPT
            user_prompt = USER_PROMPT_TEMPLATE.format(
                query_timestamp=float(query["query_timestamp"]),
                query_text=str(query["query_text"]),
            )
        else:
            if target_category not in CATEGORIES:
                raise ValueError(f"Unsupported target category: {target_category}")
            base_system_prompt = SEPARATE_SYSTEM_PROMPT_TEMPLATE.replace(
                "{target_category}", target_category.upper()
            )
            user_prompt = SEPARATE_USER_PROMPT_TEMPLATE.format(
                query_timestamp=float(query["query_timestamp"]),
                query_text=str(query["query_text"]),
                target_category=target_category.upper(),
            )

        internvl_r1_system_prompt = """You are an AI assistant that rigorously follows this response protocol:

1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.
2. After the thinking section, provide a clear, concise, and direct answer to the user question. Separate the answer from the think section with a newline.

Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."""
        self.model.system_message = (
            internvl_r1_system_prompt + "\n\n" + base_system_prompt
            if self.thinking_mode
            else base_system_prompt
        )

        tensors = []
        for frame in frames:
            with Image.open(frame["path"]) as source:
                tensors.append(self.transform(source.convert("RGB")))
        pixel_values = self.torch.stack(tensors).to(dtype=self.dtype)
        device = next(self.model.parameters()).device
        pixel_values = pixel_values.to(device)
        prefix = "".join(
            f"[{frame['sample_id']} | timestamp={float(frame['timestamp']):.6f}s] <image>\n"
            for frame in frames
        )
        question = prefix + user_prompt
        if self.do_sample:
            seed_text = "|".join(
                (
                    str(self.generation_seed),
                    str(query.get("task_id", "")),
                    str(query.get("query_id", "")),
                    str(target_category or "joint"),
                )
            )
            seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)
        generation_config: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
        }
        if self.thinking_mode and self.thinking_token_budget:
            # InternVL chat forwards generation_config to transformers.generate().
            # Force the same hard </think> boundary used by the Qwen adapter.
            from transformers import LogitsProcessor, LogitsProcessorList

            think_end_id = self.tokenizer.convert_tokens_to_ids("</think>")
            if think_end_id is None or think_end_id < 0:
                raise RuntimeError("InternVL tokenizer does not expose a </think> token")

            class InternVLForceThinkEnd(LogitsProcessor):
                def __init__(self, budget: int, token_id: int) -> None:
                    self.budget = budget
                    self.token_id = token_id
                    self.start_length: int | None = None

                def __call__(self, input_ids: Any, scores: Any) -> Any:
                    if self.start_length is None:
                        self.start_length = int(input_ids.shape[1])
                    generated = input_ids[:, self.start_length :]
                    already_closed = bool((generated == self.token_id).any().item())
                    if generated.shape[1] >= self.budget and not already_closed:
                        scores.fill_(float("-inf"))
                        scores[:, self.token_id] = 0.0
                    return scores

            generation_config["logits_processor"] = LogitsProcessorList(
                [InternVLForceThinkEnd(self.thinking_token_budget, think_end_id)]
            )
        if self.do_sample:
            generation_config.update(
                {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k}
            )
        response = self.model.chat(
            self.tokenizer,
            pixel_values,
            question,
            generation_config,
            num_patches_list=[1] * len(frames),
            history=None,
            return_history=False,
        )
        text = str(response)
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[1].strip()
        return text


def image_data_url(path: Path) -> str:
    mime = "image/png" if path.suffix.casefold() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class OpenAICompatibleAdapter(ModelAdapter):
    def __init__(self, args: argparse.Namespace) -> None:
        self.url = args.api_base_url.rstrip("/")
        if not self.url.endswith("/chat/completions"):
            self.url += "/chat/completions"
        self.model = args.api_model
        self.api_key = args.api_key or os.environ.get(args.api_key_env, "")
        if not self.api_key:
            raise RuntimeError(f"No API key: set --api-key or environment variable {args.api_key_env}")
        self.timeout = args.api_timeout
        self.max_tokens = args.max_new_tokens
        self.extra = json.loads(args.api_extra_json)
        self.max_retries = args.api_max_retries
        self.retry_base_seconds = args.api_retry_base_seconds
        self.retry_max_seconds = args.api_retry_max_seconds

    def _retry_delay(self, attempt: int, retry_after: Any = None) -> float:
        server_delay = finite_float(retry_after)
        if server_delay is not None and server_delay >= 0:
            return min(server_delay, self.retry_max_seconds)
        return min(self.retry_base_seconds * (2**attempt), self.retry_max_seconds)

    def generate(
        self,
        query: Mapping[str, Any],
        frames: Sequence[Mapping[str, Any]],
        target_category: str | None = None,
    ) -> str:
        messages = build_multimodal_messages(
            query,
            frames,
            lambda frame: {
                "type": "image_url",
                "image_url": {"url": image_data_url(Path(frame["path"]))},
            },
            target_category,
        )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            **self.extra,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        result: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
                if exc.code not in RETRYABLE_HTTP_STATUS or attempt >= self.max_retries:
                    raise RuntimeError(f"API HTTP {exc.code}: {detail}") from exc
                delay = self._retry_delay(attempt, exc.headers.get("Retry-After"))
                LOGGER.warning(
                    "Retryable API HTTP %d; retry %d/%d in %.1fs",
                    exc.code,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"API transport error after retries: {exc}") from exc
                delay = self._retry_delay(attempt)
                LOGGER.warning(
                    "API transport error %s; retry %d/%d in %.1fs",
                    exc,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)
        if result is None:
            raise RuntimeError("API request produced no response")
        content = result["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "".join(
                str(item.get("text", "")) if isinstance(item, Mapping) else str(item)
                for item in content
            )
        return str(content)


class FrameExtractor:
    def __init__(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "Frame extraction requires opencv-python-headless in the isolated inference environment"
            ) from exc
        self.cv2 = cv2
        self.cap: Any = None
        self.current_path = ""

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        self.current_path = ""

    def ensure_frames(self, manifest: Mapping[str, Any]) -> None:
        video_path = str(manifest.get("actual_video_path", ""))
        if not video_path or not Path(video_path).is_file():
            raise FileNotFoundError(f"Video not found for task {manifest['task_id']}: {video_path}")
        missing = [frame for frame in manifest["frames"] if not Path(frame["path"]).is_file()]
        if not missing:
            self._verify_cached_dimensions(manifest["frames"])
            return
        if self.current_path != video_path:
            self.close()
            self.cap = self.cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                raise RuntimeError(f"OpenCV could not open video: {video_path}")
            self.current_path = video_path
        start_frame = int(manifest.get("video_start_frame", 0))
        for frame in missing:
            relative_idx = int(frame["original_frame_idx"]) - start_frame
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, relative_idx)
            ok, image = self.cap.read()
            if not ok or image is None:
                raise RuntimeError(f"Failed to decode frame {relative_idx} from {video_path}")
            height, width = image.shape[:2]
            expected_width, expected_height = frame.get("width"), frame.get("height")
            if (
                (expected_width and int(expected_width) != width)
                or (expected_height and int(expected_height) != height)
            ):
                raise RuntimeError(
                    f"Frame resolution mismatch for task {manifest['task_id']}: "
                    f"metadata={expected_width}x{expected_height}, decoded={width}x{height}"
                )
            output = Path(frame["path"])
            output.parent.mkdir(parents=True, exist_ok=True)
            ok, encoded = self.cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError(f"Failed to encode PNG for {output}")
            temporary = output.with_suffix(".png.tmp")
            temporary.write_bytes(encoded.tobytes())
            temporary.replace(output)
        self._verify_cached_dimensions(manifest["frames"])

    @staticmethod
    def _verify_cached_dimensions(frames: Sequence[Mapping[str, Any]]) -> None:
        from PIL import Image

        for frame in frames:
            path = Path(frame["path"])
            with Image.open(path) as image:
                expected = (frame.get("width"), frame.get("height"))
                if all(expected) and image.size != (int(expected[0]), int(expected[1])):
                    raise RuntimeError(f"Cached frame resolution mismatch: {path}: {image.size} != {expected}")


class DuplicateKeyError(ValueError):
    pass


def no_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def balanced_json_objects(text: str) -> list[str]:
    objects: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for index, character in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            if depth == 0:
                start = index
            depth += 1
        elif character == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start : index + 1])
                start = None
    return objects


def parse_unique_prediction_json(raw: str) -> tuple[dict[str, Any] | None, str]:
    candidates = [raw.strip(), *balanced_json_objects(raw)]
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            value = json.loads(candidate, object_pairs_hook=no_duplicate_keys)
        except (json.JSONDecodeError, DuplicateKeyError):
            continue
        if not isinstance(value, dict):
            continue
        if set(value) == set(KEY_TO_CATEGORY):
            parsed.append(value)
    unique = {json.dumps(value, sort_keys=True, ensure_ascii=False): value for value in parsed}
    if len(unique) != 1:
        return None, "no_unique_valid_outer_json" if not unique else "multiple_valid_json_objects"
    return next(iter(unique.values())), ""


def invalid_slot(category: str, error: str) -> dict[str, Any]:
    return {
        "category": category,
        "is_null": False,
        "frame_id": None,
        "original_frame_idx": None,
        "bbox_norm_1000": None,
        "bbox_pixel": None,
        "valid": False,
        "error": error,
    }


def null_slot(category: str) -> dict[str, Any]:
    return {
        "category": category,
        "is_null": True,
        "frame_id": None,
        "original_frame_idx": None,
        "bbox_norm_1000": None,
        "bbox_pixel": None,
        "valid": True,
        "error": "",
    }


def parse_slot_value(
    item: Any,
    category: str,
    frame_map: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if item is None:
        return null_slot(category)
    if not isinstance(item, dict) or set(item) != {"frame_id", "bbox"}:
        return invalid_slot(category, "slot_schema_invalid")
    frame_id = str(item.get("frame_id", ""))
    if frame_id not in frame_map:
        return invalid_slot(category, "frame_id_not_in_manifest")
    bbox = item.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return invalid_slot(category, "bbox_must_have_four_values")
    coordinates = [finite_float(coordinate) for coordinate in bbox]
    if any(coordinate is None for coordinate in coordinates):
        return invalid_slot(category, "bbox_contains_nonfinite_value")
    numeric = [float(coordinate) for coordinate in coordinates]
    if any(coordinate < 0.0 or coordinate > 1000.0 for coordinate in numeric):
        return invalid_slot(category, "bbox_outside_normalized_range")
    if numeric[2] <= numeric[0] or numeric[3] <= numeric[1]:
        return invalid_slot(category, "bbox_has_nonpositive_area")
    frame = frame_map[frame_id]
    width, height = first_positive_int(frame.get("width")), first_positive_int(frame.get("height"))
    if not width or not height:
        return invalid_slot(category, "frame_dimensions_missing")
    pixel = [
        numeric[0] / 1000.0 * width,
        numeric[1] / 1000.0 * height,
        numeric[2] / 1000.0 * width,
        numeric[3] / 1000.0 * height,
    ]
    return {
        "category": category,
        "is_null": False,
        "frame_id": frame_id,
        "original_frame_idx": int(frame["original_frame_idx"]),
        "bbox_norm_1000": numeric,
        "bbox_pixel": pixel,
        "valid": True,
        "error": "",
    }


def parse_prediction(
    raw: str,
    manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], bool, str]:
    value, outer_error = parse_unique_prediction_json(raw)
    if value is None:
        return (
            {category.lower(): invalid_slot(category, outer_error) for category in CATEGORIES},
            False,
            outer_error,
        )
    frame_map = {str(frame["sample_id"]): frame for frame in manifest["frames"]}
    slots: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for key, category in KEY_TO_CATEGORY.items():
        slots[key] = parse_slot_value(value[key], category, frame_map)
        if not slots[key]["valid"]:
            errors.append(f"{key}:{slots[key]['error']}")
    return slots, not errors, ";".join(errors)


def parse_separate_prediction(
    raw: str,
    category: str,
    manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], bool, str]:
    candidates = [raw.strip(), *balanced_json_objects(raw)]
    parsed: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not candidate or candidate in parsed:
            continue
        try:
            value = json.loads(candidate, object_pairs_hook=no_duplicate_keys)
        except (json.JSONDecodeError, DuplicateKeyError):
            continue
        if isinstance(value, dict) and set(value) == {"prediction"}:
            parsed[candidate] = value
    unique = {
        json.dumps(value, sort_keys=True, ensure_ascii=False): value
        for value in parsed.values()
    }
    if len(unique) != 1:
        error = "no_unique_valid_outer_json" if not unique else "multiple_valid_json_objects"
        return invalid_slot(category, error), False, error
    value = next(iter(unique.values()))
    frame_map = {str(frame["sample_id"]): frame for frame in manifest["frames"]}
    slot = parse_slot_value(value["prediction"], category, frame_map)
    return slot, bool(slot["valid"]), str(slot["error"])


def build_adapter(args: argparse.Namespace) -> ModelAdapter:
    if args.adapter == "local-qwen3-vl":
        return LocalQwen3VLAdapter(args)
    if args.adapter == "local-internvl":
        return LocalInternVLAdapter(args)
    return OpenAICompatibleAdapter(args)


def default_prediction_path(args: argparse.Namespace) -> Path:
    run_name = f"{safe_filename(args.model_name)}__{args.prediction_mode}"
    return args.output_dir / "predictions" / f"{run_name}.jsonl"


def load_resume_keys(
    path: Path,
    retry_invalid: bool,
    args: argparse.Namespace,
    expected_signatures: Mapping[tuple[int, str], str],
    manifests: Mapping[tuple[int, str], Mapping[str, Any]],
) -> set[tuple[str, str, int, str]]:
    if not path.is_file():
        return set()
    completed: set[tuple[str, str, int, str]] = set()
    prior_parse_success: dict[tuple[int, str], bool] = {}
    for record_number, record in enumerate(
        read_prediction_jsonl(path, repair_truncated_last=True), start=1
    ):
        task_query_key = (int(record["task_id"]), canonical_id(record["query_id"]))
        if task_query_key not in expected_signatures:
            raise ValueError(
                f"Resume file contains a query outside the prepared manifest at record {record_number}: "
                f"task={task_query_key[0]} query={task_query_key[1]}"
            )
        record_mode = str(record.get("prediction_mode", "joint"))
        record_model = str(record.get("model_name", ""))
        if record_mode != args.prediction_mode or record_model != args.model_name:
            raise ValueError(
                f"Resume file identity mismatch at record {record_number}: "
                f"mode/model={record_mode}/{record_model}, expected "
                f"{args.prediction_mode}/{args.model_name}"
            )
        expected_signature = expected_signatures[task_query_key]
        actual_signature = str(record.get("inference_signature", ""))
        if actual_signature != expected_signature:
            raise ValueError(
                "Resume cache does not match the current prompt, parser, model configuration, "
                f"query, or sampled frames at record {record_number} "
                f"(task={task_query_key[0]} query={task_query_key[1]}). "
                "Use a new output/prediction file rather than reusing this cache."
            )
        _, actual_parse_success, _ = reparse_prediction_record(
            record,
            manifests[task_query_key],
            args.prediction_mode,
        )
        if prior_parse_success.get(task_query_key, False):
            raise ValueError(
                "Resume file contains a duplicate after an already valid prediction: "
                f"task={task_query_key[0]} query={task_query_key[1]}"
            )
        prior_parse_success[task_query_key] = actual_parse_success
        if retry_invalid and not actual_parse_success:
            continue
        completed.add(
            (
                record_mode,
                record_model,
                task_query_key[0],
                task_query_key[1],
            )
        )
    return completed


def infer_stage(args: argparse.Namespace) -> Path:
    query_path = args.output_dir / "queries.jsonl"
    manifest_path = args.output_dir / "sampled_frame_manifest.jsonl"
    if not query_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Run --stage prepare first; queries.jsonl or sampled_frame_manifest.jsonl is missing")
    queries = read_jsonl(query_path)
    manifest_records = read_jsonl(manifest_path)
    manifests = {
        (int(item["task_id"]), canonical_id(item["query_id"])): item
        for item in manifest_records
    }
    query_map = {
        (int(item["task_id"]), canonical_id(item["query_id"])): item
        for item in queries
    }
    if len(query_map) != len(queries):
        raise ValueError("queries.jsonl contains duplicate task/query keys")
    if len(manifests) != len(manifest_records):
        raise ValueError("sampled_frame_manifest.jsonl contains duplicate task/query keys")
    if set(query_map) != set(manifests):
        raise ValueError("queries.jsonl and sampled_frame_manifest.jsonl contain different query keys")
    split_provenance = validate_runtime_split_contract(args, query_map, "infer")
    dump_json(args.output_dir / "split_provenance_infer.json", split_provenance)
    expected_signatures = {
        key: inference_signature(args, query_map[key], manifests[key])
        for key in query_map
    }
    prediction_path = args.prediction_file or default_prediction_path(args)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    completed = (
        load_resume_keys(
            prediction_path,
            args.retry_invalid,
            args,
            expected_signatures,
            manifests,
        )
        if args.resume
        else set()
    )
    adapter = build_adapter(args)
    extractor = FrameExtractor()
    inference_failures: list[dict[str, Any]] = []
    try:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = lambda values, **_: values  # type: ignore[assignment]
        mode = "a" if args.resume and prediction_path.exists() else "w"
        with prediction_path.open(mode, encoding="utf-8") as output:
            for query in tqdm(queries, desc=f"Inference: {args.model_name}", unit="query"):
                key = (
                    args.prediction_mode,
                    args.model_name,
                    int(query["task_id"]),
                    canonical_id(query["query_id"]),
                )
                if key in completed:
                    continue
                manifest = manifests[(key[2], key[3])]
                signature = expected_signatures[(key[2], key[3])]
                started = time.monotonic()
                raw_response: str | dict[str, str] = "" if args.prediction_mode == "joint" else {}
                parsed = {category.lower(): invalid_slot(category, "inference_not_completed") for category in CATEGORIES}
                parse_success = False
                error = ""
                try:
                    extractor.ensure_frames(manifest)
                    if args.prediction_mode == "joint":
                        raw_response = adapter.generate(query, manifest["frames"])
                        parsed, parse_success, error = parse_prediction(raw_response, manifest)
                    else:
                        separate_errors: list[str] = []
                        separate_raw: dict[str, str] = {}
                        for category in CATEGORIES:
                            category_key = category.lower()
                            try:
                                category_raw = adapter.generate(
                                    query, manifest["frames"], target_category=category
                                )
                                separate_raw[category_key] = category_raw
                                slot, slot_success, slot_error = parse_separate_prediction(
                                    category_raw,
                                    category,
                                    manifest,
                                )
                                parsed[category_key] = slot
                                if not slot_success:
                                    separate_errors.append(f"{category_key}:{slot_error}")
                            except Exception as exc:
                                parsed[category_key] = invalid_slot(
                                    category, f"{type(exc).__name__}: {exc}"
                                )
                                separate_raw[category_key] = ""
                                separate_errors.append(f"{category_key}:{type(exc).__name__}: {exc}")
                                inference_failures.append(
                                    skip_record(
                                        "inference",
                                        key[2],
                                        key[3],
                                        f"{category_key}:{type(exc).__name__}",
                                        str(exc),
                                    )
                                )
                                LOGGER.exception(
                                    "Separate inference failed for task=%s query=%s category=%s",
                                    key[2],
                                    key[3],
                                    category,
                                )
                        raw_response = separate_raw
                        parse_success = not separate_errors
                        error = ";".join(separate_errors)
                except Exception as exc:  # record failure and continue to keep long jobs resumable
                    error = f"{type(exc).__name__}: {exc}"
                    inference_failures.append(
                        skip_record("inference", key[2], key[3], type(exc).__name__, str(exc))
                    )
                    LOGGER.exception("Inference failed for task=%s query=%s", key[2], key[3])
                record = {
                    "task_id": key[2],
                    "query_id": key[3],
                    "model_name": args.model_name,
                    "adapter": args.adapter,
                    "prediction_mode": args.prediction_mode,
                    "protocol_version": PROTOCOL_VERSION,
                    "parser_schema_version": PARSER_SCHEMA_VERSION,
                    "prompt_sha256": active_prompt_sha256(args.prediction_mode),
                    "sampling_manifest_sha256": sampling_manifest_sha256(manifest),
                    "inference_signature": signature,
                    "sampled_frame_ids": [frame["sample_id"] for frame in manifest["frames"]],
                    "sampled_original_frame_indices": [frame["original_frame_idx"] for frame in manifest["frames"]],
                    "raw_response": raw_response,
                    "parsed_ready": parsed["ready"],
                    "parsed_actionable": parsed["actionable"],
                    "parsed_infeasible": parsed["infeasible"],
                    "parse_success": parse_success,
                    "error": error,
                    "elapsed_seconds": time.monotonic() - started,
                }
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                output.flush()
                os.fsync(output.fileno())
    finally:
        extractor.close()
    if inference_failures:
        append_skipped(args.output_dir / "skipped_samples.csv", inference_failures)
    return prediction_path


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    left = max(float(a[0]), float(b[0]))
    top = max(float(a[1]), float(b[1]))
    right = min(float(a[2]), float(b[2]))
    bottom = min(float(a[3]), float(b[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def best_gt_match(
    slot: Mapping[str, Any], prediction: Mapping[str, Any]
) -> tuple[float, str, str, list[float] | None]:
    if not prediction.get("valid") or prediction.get("is_null"):
        return 0.0, "", "", None
    frame_idx = int(prediction["original_frame_idx"])
    predicted_box = prediction["bbox_pixel"]
    candidates = []
    for track in slot.get("tracks", []):
        for box in track.get("boxes", []):
            if int(box["frame_idx"]) == frame_idx:
                candidates.append(
                    (
                        bbox_iou(predicted_box, box["bbox"]),
                        str(track.get("gt_object_id", "")),
                        str(track.get("track_id", "")),
                        [float(value) for value in box["bbox"]],
                    )
                )
    return max(
        candidates,
        default=(0.0, "", "", None),
        key=lambda item: (item[0], item[1], item[2]),
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding=CSV_ENCODING, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(value, (list, dict, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def write_skipped(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = ("stage", "task_id", "query_id", "reason", "detail")
    write_csv(path, rows, fields)


def append_skipped(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    existing: list[dict[str, Any]] = []
    if path.is_file():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            existing = [dict(row) for row in csv.DictReader(handle)]
    write_skipped(path, [*existing, *rows])


def read_single_csv_row(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required comparison input is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one row in {path}, found {len(rows)}")
    return dict(rows[0])


def reparse_prediction_record(
    record: Mapping[str, Any],
    manifest: Mapping[str, Any],
    prediction_mode: str,
) -> tuple[dict[str, dict[str, Any]], bool, str]:
    """Parse raw model output at evaluation time; cached parsed_* fields are not trusted."""
    raw_response = record.get("raw_response")
    if prediction_mode == "joint":
        if not isinstance(raw_response, str):
            error = "joint_raw_response_is_not_string"
            return (
                {category.lower(): invalid_slot(category, error) for category in CATEGORIES},
                False,
                error,
            )
        return parse_prediction(raw_response, manifest)
    if prediction_mode != "separate":
        raise ValueError(f"Unsupported prediction mode: {prediction_mode}")
    if not isinstance(raw_response, Mapping):
        error = "separate_raw_response_is_not_object"
        return (
            {category.lower(): invalid_slot(category, error) for category in CATEGORIES},
            False,
            error,
        )
    parsed: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for category in CATEGORIES:
        category_key = category.lower()
        category_raw = raw_response.get(category_key)
        if not isinstance(category_raw, str):
            parsed[category_key] = invalid_slot(category, "missing_category_raw_response")
            errors.append(f"{category_key}:missing_category_raw_response")
            continue
        slot, success, error = parse_separate_prediction(category_raw, category, manifest)
        parsed[category_key] = slot
        if not success:
            errors.append(f"{category_key}:{error}")
    return parsed, not errors, ";".join(errors)


def validate_prediction_provenance(
    record: Mapping[str, Any],
    args: argparse.Namespace,
    manifest: Mapping[str, Any],
    record_number: int,
) -> None:
    expected = {
        "prediction_mode": args.prediction_mode,
        "model_name": args.model_name,
        "protocol_version": PROTOCOL_VERSION,
        "parser_schema_version": PARSER_SCHEMA_VERSION,
        "prompt_sha256": active_prompt_sha256(args.prediction_mode),
        "sampling_manifest_sha256": sampling_manifest_sha256(manifest),
    }
    mismatches = {
        field: (record.get(field), value)
        for field, value in expected.items()
        if str(record.get(field, "")) != str(value)
    }
    if not str(record.get("inference_signature", "")):
        mismatches["inference_signature"] = (record.get("inference_signature"), "non-empty")
    if mismatches:
        detail = "; ".join(
            f"{field}: cached={actual!r}, expected={wanted!r}"
            for field, (actual, wanted) in mismatches.items()
        )
        raise ValueError(
            f"Prediction provenance mismatch at record {record_number}; refusing stale/incompatible "
            f"cache: {detail}"
        )


def compare_modes_stage(args: argparse.Namespace) -> None:
    summaries = {
        mode: read_single_csv_row(args.output_dir / f"model_evaluation_summary_{mode}.csv")
        for mode in ("joint", "separate")
    }
    for field in (
        "model",
        "protocol_version",
        "parser_schema_version",
        "sampling_manifest_set_sha256",
        "gt_slots_sha256",
        "num_queries",
        "num_slots",
    ):
        if summaries["joint"].get(field) != summaries["separate"].get(field):
            raise ValueError(
                f"Cannot compare joint/separate summaries with different {field}: "
                f"{summaries['joint'].get(field)!r} != {summaries['separate'].get(field)!r}"
            )
    long_rows: list[dict[str, Any]] = []
    ignored = {"model", "prediction_mode"}
    comparable_metrics = (set(summaries["joint"]) & set(summaries["separate"])) - ignored
    for metric in sorted(comparable_metrics):
        joint_value = finite_float(summaries["joint"].get(metric))
        separate_value = finite_float(summaries["separate"].get(metric))
        if joint_value is None or separate_value is None:
            continue
        long_rows.append(
            {
                "model": args.model_name,
                "metric": metric,
                "joint": joint_value,
                "separate": separate_value,
                "separate_minus_joint": separate_value - joint_value,
            }
        )
    write_csv(args.output_dir / "prediction_mode_comparison.csv", long_rows)
    main_rows = [
        read_single_csv_row(args.output_dir / f"main_table_{mode}.csv")
        for mode in ("joint", "separate")
    ]
    write_csv(args.output_dir / "main_table_mode_comparison.csv", main_rows)
    LOGGER.info("Wrote joint-vs-separate comparison for %s", args.model_name)


def evaluate_stage(args: argparse.Namespace, prediction_path: Path | None = None) -> None:
    gt_path = args.output_dir / "gt_slots.jsonl"
    manifest_path = args.output_dir / "sampled_frame_manifest.jsonl"
    predictions_path = prediction_path or args.prediction_file or default_prediction_path(args)
    for path in (gt_path, manifest_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation input is missing: {path}")
    slots = read_jsonl(gt_path)
    manifest_records = read_jsonl(manifest_path)
    manifests = {
        (int(item["task_id"]), canonical_id(item["query_id"])): item
        for item in manifest_records
    }
    if len(manifests) != len(manifest_records):
        raise ValueError("sampled_frame_manifest.jsonl contains duplicate task/query keys")
    split_provenance = validate_runtime_split_contract(args, manifests, "evaluate")
    dump_json(args.output_dir / "split_provenance_evaluate.json", split_provenance)
    slot_keys = [
        (int(slot["task_id"]), canonical_id(slot["query_id"]), str(slot["category"]))
        for slot in slots
    ]
    if len(set(slot_keys)) != len(slot_keys):
        raise ValueError("gt_slots.jsonl contains duplicate task/query/category slots")
    expected_slot_keys = {
        (task_id, query_id, category)
        for task_id, query_id in manifests
        for category in CATEGORIES
    }
    if set(slot_keys) != expected_slot_keys:
        raise ValueError("gt_slots.jsonl does not contain exactly three category slots per manifest query")
    predictions: dict[tuple[int, str], dict[str, Any]] = {}
    reparsed_predictions: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    reparse_success: dict[tuple[int, str], bool] = {}
    for record_number, prediction in enumerate(
        read_prediction_jsonl(predictions_path), start=1
    ):
        record_mode = str(prediction.get("prediction_mode", "joint"))
        if record_mode != args.prediction_mode:
            raise ValueError(
                f"Prediction mode mismatch in {predictions_path}: "
                f"file contains {record_mode!r}, CLI requested {args.prediction_mode!r}"
            )
        key = (int(prediction["task_id"]), canonical_id(prediction["query_id"]))
        if key not in manifests:
            raise ValueError(
                f"Prediction contains task/query outside prepared manifest: task={key[0]} query={key[1]}"
            )
        validate_prediction_provenance(prediction, args, manifests[key], record_number)
        parsed, parsed_success, parsed_error = reparse_prediction_record(
            prediction,
            manifests[key],
            args.prediction_mode,
        )
        if key in predictions:
            if reparse_success[key]:
                raise ValueError(
                    "Duplicate prediction follows an already valid record; only retries after an invalid "
                    f"record are allowed: task={key[0]} query={key[1]}"
                )
            LOGGER.info(
                "Using retry record for previously invalid prediction: task=%s query=%s",
                key[0],
                key[1],
            )
        predictions[key] = prediction
        reparsed_predictions[key] = parsed
        reparse_success[key] = parsed_success
        if str(prediction.get("error", "")) != parsed_error:
            LOGGER.debug(
                "Cached parse error differs from evaluation-time parse for task=%s query=%s",
                key[0],
                key[1],
            )

    missing_prediction_keys = sorted(set(manifests) - set(predictions))
    if missing_prediction_keys and not args.allow_incomplete_predictions:
        preview = ", ".join(
            f"task={task_id} query={query_id}"
            for task_id, query_id in missing_prediction_keys[:20]
        )
        raise ValueError(
            f"Missing predictions for {len(missing_prediction_keys)} prepared queries: {preview}. "
            "Use --allow-incomplete-predictions only for development diagnostics."
        )
    if missing_prediction_keys:
        LOGGER.warning(
            "Scoring %d missing query predictions as invalid because --allow-incomplete-predictions was set",
            len(missing_prediction_keys),
        )

    rows: list[dict[str, Any]] = []
    for slot in slots:
        task_id = int(slot["task_id"])
        query_id = canonical_id(slot["query_id"])
        category = str(slot["category"])
        key = (task_id, query_id)
        prediction_record = predictions.get(key)
        prediction = (
            reparsed_predictions[key].get(category.lower())
            if prediction_record
            else invalid_slot(category, "missing_prediction_record")
        )
        if not isinstance(prediction, dict):
            prediction = invalid_slot(category, "missing_parsed_slot")
        gt_present = bool(slot["gt_present"])
        valid = bool(prediction.get("valid", False))
        is_null = bool(prediction.get("is_null", False)) if valid else False
        best_iou, object_id, track_id, matched_gt_bbox = (
            best_gt_match(slot, prediction) if gt_present else (0.0, "", "", None)
        )
        presence_correct = valid and ((not is_null) == gt_present)
        base_correct = valid and is_null and not gt_present
        threshold_correct = {
            threshold: base_correct or (valid and not is_null and gt_present and best_iou >= threshold)
            for threshold in IOU_THRESHOLDS
        }
        manifest_ids = {frame["sample_id"] for frame in manifests[key]["frames"]}
        if valid and not is_null and prediction.get("frame_id") not in manifest_ids:
            raise AssertionError(f"Prediction frame escaped parser validation: task={task_id} query={query_id}")
        rows.append(
            {
                "model": str(prediction_record.get("model_name", args.model_name)) if prediction_record else args.model_name,
                "prediction_mode": str(prediction_record.get("prediction_mode", args.prediction_mode)) if prediction_record else args.prediction_mode,
                "task_id": task_id,
                "query_id": query_id,
                "category": category,
                "gt_present": gt_present,
                "num_gt_tracks": int(slot["num_gt_tracks"]),
                "num_gt_tracks_before_context_filter": int(
                    slot.get("num_gt_tracks_before_context_filter", slot["num_gt_tracks"])
                ),
                "num_gt_tracks_excluded_by_context": int(
                    slot.get("num_gt_tracks_excluded_by_context", 0)
                ),
                "num_gt_boxes_excluded_by_context": int(
                    slot.get("num_gt_boxes_excluded_by_context", 0)
                ),
                "prediction_is_null": is_null,
                "prediction_frame": prediction.get("frame_id"),
                "prediction_original_frame_idx": prediction.get("original_frame_idx"),
                "prediction_bbox_norm_1000": format_bbox_for_display(
                    prediction.get("bbox_norm_1000")
                ),
                "prediction_bbox_pixel": format_bbox_for_display(prediction.get("bbox_pixel")),
                "prediction_valid": valid,
                "prediction_error": prediction.get("error", ""),
                "sampling_reachable": bool(slot["sampling_reachable"]),
                "best_iou": best_iou,
                "matched_gt_object_id": object_id,
                "matched_track_id": track_id,
                "correct_at_03": threshold_correct[0.3],
                "correct_at_05": threshold_correct[0.5],
                "correct_at_07": threshold_correct[0.7],
                "presence_correct": presence_correct,
                # Private fields remain full-precision Python floats for sanity
                # checks and are removed before writing the human-readable CSV.
                "_prediction_bbox_norm_1000_raw": prediction.get("bbox_norm_1000"),
                "_prediction_bbox_pixel_raw": prediction.get("bbox_pixel"),
                "_matched_gt_bbox_raw": matched_gt_bbox,
            }
        )
    sanity_check(rows, manifests)
    suffix = args.prediction_mode
    public_rows = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in rows
    ]
    write_csv(args.output_dir / f"evaluation_slots_{suffix}.csv", public_rows)
    summary = build_summary(rows, manifests, args.model_name, args.prediction_mode)
    summary.update(
        {
            "protocol_version": PROTOCOL_VERSION,
            "parser_schema_version": PARSER_SCHEMA_VERSION,
            "prompt_sha256": active_prompt_sha256(args.prediction_mode),
            "sampling_manifest_set_sha256": canonical_json_sha256(manifest_records),
            "gt_slots_sha256": canonical_json_sha256(slots),
        }
    )
    write_csv(args.output_dir / f"model_evaluation_summary_{suffix}.csv", [summary])
    write_csv(args.output_dir / f"main_table_{suffix}.csv", [build_main_table_row(summary)])
    write_csv(
        args.output_dir / f"appendix_null_and_complete_metrics_{suffix}.csv",
        [build_appendix_table_row(summary)],
    )
    LOGGER.info("Evaluation complete: %d slots from %d queries", len(rows), len(manifests))


def mean(values: Iterable[float]) -> float:
    materialized = [float(value) for value in values]
    return sum(materialized) / len(materialized) if materialized else float("nan")


def metric_block(rows: Sequence[Mapping[str, Any]], prefix: str) -> dict[str, Any]:
    positive = [row for row in rows if bool(row["gt_present"])]
    null_slots = [row for row in rows if not bool(row["gt_present"])]
    result: dict[str, Any] = {
        f"{prefix}_num_slots": len(rows),
        f"{prefix}_num_positive_slots": len(positive),
        f"{prefix}_num_null_slots": len(null_slots),
        f"{prefix}_positive_miou": mean(row["best_iou"] for row in positive),
        f"{prefix}_presence_accuracy": mean(bool(row["presence_correct"]) for row in rows),
        f"{prefix}_null_accuracy": mean(
            bool(row["prediction_valid"]) and bool(row["prediction_is_null"])
            for row in null_slots
        ),
        f"{prefix}_null_false_positive_rate": mean(
            bool(row["prediction_valid"]) and not bool(row["prediction_is_null"])
            for row in null_slots
        ),
        f"{prefix}_null_invalid_rate": mean(
            not bool(row["prediction_valid"]) for row in null_slots
        ),
        f"{prefix}_sampling_reachability_rate": mean(bool(row["sampling_reachable"]) for row in positive),
    }
    for threshold, suffix in ((0.3, "03"), (0.5, "05"), (0.7, "07")):
        result[f"{prefix}_slot_acc_{suffix}"] = mean(bool(row[f"correct_at_{suffix}"]) for row in rows)
        result[f"{prefix}_positive_acc_{suffix}"] = mean(
            bool(row[f"correct_at_{suffix}"]) for row in positive
        )
    return result


def build_summary(
    rows: Sequence[Mapping[str, Any]],
    manifests: Mapping[tuple[int, str], Mapping[str, Any]],
    model_name: str,
    prediction_mode: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "model": model_name,
        "prediction_mode": prediction_mode,
        "calls_per_query": 1 if prediction_mode == "joint" else 3,
        "num_queries": len(manifests),
        "num_slots": len(rows),
    }
    summary.update(metric_block(rows, "overall"))
    for category in CATEGORIES:
        summary.update(metric_block([row for row in rows if row["category"] == category], category.lower()))
    for suffix in ("03", "05", "07"):
        summary[f"macro_category_acc_{suffix}"] = mean(
            summary[f"{category.lower()}_slot_acc_{suffix}"] for category in CATEGORIES
        )
        summary[f"micro_positive_acc_{suffix}"] = summary[f"overall_positive_acc_{suffix}"]
        summary[f"macro_positive_acc_{suffix}"] = mean(
            summary[f"{category.lower()}_positive_acc_{suffix}"] for category in CATEGORIES
        )
    summary["micro_positive_miou"] = summary["overall_positive_miou"]
    summary["macro_positive_miou"] = mean(
        summary[f"{category.lower()}_positive_miou"] for category in CATEGORIES
    )
    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["task_id"]), str(row["query_id"]))].append(row)
    for suffix in ("03", "05", "07"):
        summary[f"complete_query_acc_{suffix}"] = mean(
            len(items) == 3 and all(bool(item[f"correct_at_{suffix}"]) for item in items)
            for items in grouped.values()
        )
    summary["complete_query_presence_accuracy"] = mean(
        len(items) == 3 and all(bool(item["presence_correct"]) for item in items)
        for items in grouped.values()
    )
    sampled_counts = [len(manifest["frames"]) for manifest in manifests.values()]
    summary["avg_sampled_frames"] = mean(sampled_counts)
    summary["max_sampled_frames"] = max(sampled_counts, default=0)
    return summary


def build_main_table_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Primary table: GT-positive category slots only; null slots never enter denominators."""
    row: dict[str, Any] = {
        "Model": summary["model"],
        "Prediction Mode": summary["prediction_mode"],
        "Calls per Query": summary["calls_per_query"],
        "Queries": summary["num_queries"],
        "Total Positive Slots": summary["overall_num_positive_slots"],
    }
    for display, prefix in (
        ("Ready", "ready"),
        ("Actionable", "actionable"),
        ("Infeasible", "infeasible"),
    ):
        row[f"{display} Positive Slots"] = summary[f"{prefix}_num_positive_slots"]
        row[f"{display} Pos Acc@0.3"] = summary[f"{prefix}_positive_acc_03"]
        row[f"{display} Pos Acc@0.5"] = summary[f"{prefix}_positive_acc_05"]
        row[f"{display} Pos Acc@0.7"] = summary[f"{prefix}_positive_acc_07"]
        row[f"{display} Pos mIoU"] = summary[f"{prefix}_positive_miou"]
    for suffix, display in (("03", "0.3"), ("05", "0.5"), ("07", "0.7")):
        row[f"Micro Pos Acc@{display}"] = summary[f"micro_positive_acc_{suffix}"]
        row[f"Macro Pos Acc@{display}"] = summary[f"macro_positive_acc_{suffix}"]
    row["Micro Pos mIoU"] = summary["micro_positive_miou"]
    row["Macro Pos mIoU"] = summary["macro_positive_miou"]
    row["Average Sampled Frames"] = summary["avg_sampled_frames"]
    row["Maximum Sampled Frames"] = summary["max_sampled_frames"]
    return row


def build_appendix_table_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Auxiliary null/presence/all-slot/complete-query metrics excluded from the main table."""
    row: dict[str, Any] = {
        "Model": summary["model"],
        "Prediction Mode": summary["prediction_mode"],
        "Queries": summary["num_queries"],
    }
    for display, prefix in (
        ("Ready", "ready"),
        ("Actionable", "actionable"),
        ("Infeasible", "infeasible"),
        ("Overall", "overall"),
    ):
        row[f"{display} Null Slots"] = summary[f"{prefix}_num_null_slots"]
        row[f"{display} Null Accuracy"] = summary[f"{prefix}_null_accuracy"]
        row[f"{display} Null FPR"] = summary[f"{prefix}_null_false_positive_rate"]
        row[f"{display} Null Invalid Rate"] = summary[f"{prefix}_null_invalid_rate"]
        row[f"{display} Presence Accuracy"] = summary[f"{prefix}_presence_accuracy"]
        for suffix, threshold in (("03", "0.3"), ("05", "0.5"), ("07", "0.7")):
            row[f"{display} All-slot Acc@{threshold}"] = summary[f"{prefix}_slot_acc_{suffix}"]
    row["Complete Query Acc@0.3"] = summary["complete_query_acc_03"]
    row["Complete Query Acc@0.5"] = summary["complete_query_acc_05"]
    row["Complete Query Acc@0.7"] = summary["complete_query_acc_07"]
    row["Complete Query Presence Accuracy"] = summary["complete_query_presence_accuracy"]
    return row


def sanity_check(
    rows: Sequence[Mapping[str, Any]],
    manifests: Mapping[tuple[int, str], Mapping[str, Any]],
) -> None:
    num_queries = len(manifests)
    if len(rows) != num_queries * 3:
        raise AssertionError(f"TOTAL_SLOTS={len(rows)} != NUM_QUERIES*3={num_queries * 3}")
    counts = Counter(str(row["category"]) for row in rows)
    if any(counts[category] != num_queries for category in CATEGORIES):
        raise AssertionError(f"Category slot counts are not balanced: {dict(counts)}")
    for row in rows:
        if not 0 <= float(row["best_iou"]) <= 1:
            raise AssertionError(f"IoU out of range: {row}")
        if row["gt_present"] and row["prediction_valid"] and row["prediction_is_null"] and float(row["best_iou"]) != 0:
            raise AssertionError("GT-positive null prediction must have IoU=0")
        if not row["gt_present"] and float(row["best_iou"]) != 0:
            raise AssertionError("GT-null slot must not contribute positive IoU")
        raw_norm = row.get("_prediction_bbox_norm_1000_raw")
        raw_pixel = row.get("_prediction_bbox_pixel_raw")
        matched_gt = row.get("_matched_gt_bbox_raw")
        if row["prediction_valid"] and not row["prediction_is_null"]:
            if not isinstance(raw_norm, list) or not isinstance(raw_pixel, list):
                raise AssertionError("Evaluation lost the raw float prediction bbox")
            if len(raw_norm) != 4 or len(raw_pixel) != 4:
                raise AssertionError("Raw prediction bbox must have four coordinates")
            if not all(isinstance(value, float) for value in [*raw_norm, *raw_pixel]):
                raise AssertionError("Evaluation bbox coordinates must be Python floats")
            manifest = manifests[(int(row["task_id"]), canonical_id(row["query_id"]))]
            selected_frame = next(
                frame
                for frame in manifest["frames"]
                if frame["sample_id"] == row["prediction_frame"]
            )
            width = float(selected_frame["width"])
            height = float(selected_frame["height"])
            expected_pixel = [
                raw_norm[0] / 1000.0 * width,
                raw_norm[1] / 1000.0 * height,
                raw_norm[2] / 1000.0 * width,
                raw_norm[3] / 1000.0 * height,
            ]
            if raw_pixel != expected_pixel:
                raise AssertionError(
                    "Prediction pixel bbox was not computed directly from full-precision normalized floats"
                )
            if matched_gt is not None:
                recomputed_iou = bbox_iou(raw_pixel, matched_gt)
                if not math.isclose(
                    float(row["best_iou"]), recomputed_iou, rel_tol=0.0, abs_tol=1e-15
                ):
                    raise AssertionError(
                        "Evaluation IoU does not match the full-precision prediction/GT bboxes"
                    )
            elif float(row["best_iou"]) != 0.0:
                raise AssertionError("Prediction without a same-frame GT candidate must have IoU=0")
        for threshold, suffix in ((0.3, "03"), (0.5, "05"), (0.7, "07")):
            expected_correct = (
                bool(row["prediction_valid"])
                and bool(row["prediction_is_null"])
                and not bool(row["gt_present"])
            ) or (
                bool(row["prediction_valid"])
                and not bool(row["prediction_is_null"])
                and bool(row["gt_present"])
                and float(row["best_iou"]) >= threshold
            )
            if bool(row[f"correct_at_{suffix}"]) != expected_correct:
                raise AssertionError(
                    f"Acc@{threshold} was not derived from the full-precision IoU"
                )
    for suffix in ("03", "05", "07"):
        overall = mean(bool(row[f"correct_at_{suffix}"]) for row in rows)
        macro = mean(
            mean(bool(row[f"correct_at_{suffix}"]) for row in rows if row["category"] == category)
            for category in CATEGORIES
        )
        if not math.isclose(overall, macro, abs_tol=1e-12):
            raise AssertionError(f"Macro/overall mismatch at {suffix}: {macro} != {overall}")


def dump_evaluation_config(args: argparse.Namespace, path: Path) -> None:
    arguments = vars(args).copy()
    arguments["api_key"] = "<redacted>" if args.api_key else None
    for key, value in list(arguments.items()):
        if isinstance(value, Path):
            arguments[key] = str(value.resolve())
    config = {
        "pipeline": "zero-shot Visual Intention Grounding",
        "dataset_split": {
            "role": split_role(args),
            "split_file": str(args.split_file.resolve()) if args.split_file else None,
            "split_file_sha256": (
                file_sha256(args.split_file)
                if args.split_file is not None and args.split_file.is_file()
                else None
            ),
            "defaulted_to_official_validation": bool(args.official_validation_default),
            "official_expected_num_tasks": OFFICIAL_VALIDATION_NUM_TASKS,
            "official_expected_num_queries": OFFICIAL_VALIDATION_NUM_QUERIES,
        },
        "sampling": {
            "strategy": args.sampling_strategy,
            "lookback_seconds": (
                args.lookback_seconds if args.sampling_strategy == "prefix-uniform" else None
            ),
            "segments": (
                [list(item) for item in STRATEGY_E_SEGMENTS]
                if args.sampling_strategy == "strategy-e" else None
            ),
            "fps": list(STRATEGY_E_FPS) if args.sampling_strategy == "strategy-e" else None,
            "frame_cap": args.frame_cap,
            "context_mode": args.context_mode,
            "endpoint_inclusive": args.sampling_strategy == "prefix-uniform",
            "largest_remainder_when_capped": args.sampling_strategy == "strategy-e",
            "gt_independent": True,
        },
        "bounding_boxes": {
            "model_coordinate_space": "normalized_0_1000",
            "gt_coordinate_space": "original_frame_pixels",
            "computation_precision": "full_python_float_no_rounding",
            "human_readable_display_decimal_places": DISPLAY_BBOX_DECIMALS,
            "gt_clipped_to_frame": False,
            "prediction_out_of_range_policy": "invalid_no_clamping",
            "iou_coordinate_space": "original_frame_pixels",
        },
        "inference": {
            "zero_shot": True,
            "fine_tuning": False,
            "few_shot_examples": False,
            "prediction_mode": args.prediction_mode,
            "calls_per_query": 1 if args.prediction_mode == "joint" else 3,
            "do_sample": bool(args.do_sample),
            "temperature": args.temperature if args.do_sample else 0,
            "top_p": args.top_p if args.do_sample else None,
            "top_k": args.top_k if args.do_sample else None,
            "generation_seed": args.generation_seed if args.do_sample else None,
            "thinking_token_budget": args.thinking_token_budget or None,
            "thinking_mode": args.thinking_mode,
            "joint_invalid_slot_policy": (
                "slot_level: an invalid joint slot is wrong, while other valid slots remain scoreable"
            ),
            "evaluation_reparses_raw_response": True,
            "api_retryable_http_status": sorted(RETRYABLE_HTTP_STATUS),
            "api_max_retries": args.api_max_retries,
        },
        "protocol_version": PROTOCOL_VERSION,
        "parser_schema_version": PARSER_SCHEMA_VERSION,
        "prompt_sha256": active_prompt_sha256(args.prediction_mode),
        "prompt_sha256_by_mode": {
            mode: active_prompt_sha256(mode) for mode in ("joint", "separate")
        },
        "prediction_cache_binding": [
            "prompt_sha256",
            "parser_schema_version",
            "protocol_version",
            "model/adapter configuration",
            "query text and timestamp",
            "sampling manifest",
            "validated split query-key set",
        ],
        "metrics": {
            "main_table_denominator": "GT-positive category slots only; one slot per query/category with one or more legal GT tracks",
            "positive_accuracy": "GT-positive slots only; a prediction matches the best legal GT track in that slot",
            "positive_miou": "mean best-match IoU over all GT-positive slots; null/invalid/no-match contributes zero",
            "micro_positive_accuracy": "all positive slots pooled; category frequency weighted",
            "macro_positive_accuracy": "unweighted mean of Ready, Actionable, and Infeasible positive accuracies",
            "null_metrics": "reported only in appendix_null_and_complete_metrics CSV",
            "slot_accuracy": "all GT-positive and GT-null category slots; appendix only",
            "presence_accuracy": "correct positive-vs-null decision regardless of IoU; appendix only",
            "complete_query_accuracy": "all three category slots correct; appendix only",
        },
        "arguments": arguments,
        "notes": [
            "The official baseline set is the 208-video/918-query Validation split; all-data runs require --allow-all.",
            "Original extracted images are not externally resized.",
            "A model's official processor may resize internally.",
            "All GT matching uses exact task/query/category/original-frame identity.",
            "Prediction and GT bboxes retain full Python float precision for IoU and every metric.",
            "Two-decimal bbox formatting is used only in human-readable CSV columns.",
            "Invalid parses are scored as wrong and are never manually repaired.",
            "Each annotation category track is assumed by dataset contract to represent GT for the latest intention-state episode.",
            "In prefix mode, GT bbox frames strictly after query_frame are excluded before gt_present and IoU evaluation.",
            "Joint parsing is slot-level after a valid outer object: one malformed slot does not invalidate other valid slots.",
        ],
    }
    dump_json(path, config)


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    configure_logging(args.output_dir, args.log_level)
    if args.context_mode != "prefix":
        LOGGER.warning("context-mode=full is a sanity-check mode, not the official benchmark setting")
    if args.sampling_strategy != DEFAULT_SAMPLING_STRATEGY:
        LOGGER.warning(
            "sampling-strategy=%s is nonstandard; the official baseline uses %s",
            args.sampling_strategy,
            DEFAULT_SAMPLING_STRATEGY,
        )
    if not math.isclose(args.lookback_seconds, DEFAULT_LOOKBACK_SECONDS):
        LOGGER.warning(
            "lookback-seconds=%g is nonstandard; the official baseline uses %g",
            args.lookback_seconds,
            DEFAULT_LOOKBACK_SECONDS,
        )
    if args.frame_cap != DEFAULT_FRAME_CAP:
        LOGGER.warning("frame-cap=%d is nonstandard; the official baseline uses %d", args.frame_cap, DEFAULT_FRAME_CAP)
    if args.stage in {"infer", "evaluate", "all"}:
        dump_evaluation_config(
            args,
            args.output_dir / f"evaluation_config_{args.prediction_mode}.json",
        )
    if args.stage in {"prepare", "all"}:
        prepare_stage(args)
    prediction_path: Path | None = None
    if args.stage in {"infer", "all"}:
        prediction_path = infer_stage(args)
    if args.stage in {"evaluate", "all"}:
        evaluate_stage(args, prediction_path)
    if args.stage == "compare":
        compare_modes_stage(args)


if __name__ == "__main__":
    main()
