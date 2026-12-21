#!/usr/bin/env python3
"""Build an offline, frame-level visual audit from dart_video_replay output."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np


TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = 1
VIDEO_EXTENSIONS = frozenset(
    {".3gp", ".avi", ".flv", ".m4v", ".mkv", ".mov", ".mp4", ".mpg", ".mpeg", ".ts", ".webm", ".wmv"}
)
KNOWN_CANDIDATE_SOURCES = frozenset(
    {"unknown", "halo", "saturated_core", "normalized_response"}
)
REJECT_FIELDS = (
    "rejected_no_seed",
    "rejected_size",
    "rejected_color_contrast",
    "rejected_shape_support",
    "rejected_score",
    "rejected_capture_cone",
    "rejected_association",
    "rejected_confirmation",
)
BRIGHTNESS_FIELDS = (
    "luma_mean",
    "luma_p95",
    "luma_max",
    "green_mean",
    "saturated_fraction",
)
BRIGHTNESS_PREFIXES = ("final_roi", "candidate_roi")
LIMITATIONS = [
    "此工具分析的是主机 RGB 视频回放，不等同于板端 NV21 ROI 流程，也不证明板端 180 fps 实时性能。",
    "detector_diagnostics 中的早期拒绝原因是帧级聚合计数，不能定位到已被聚合丢弃的具体 seed 或候选。",
    "候选 decision_reason 仅按 selected、inside_capture_cone 和同帧是否存在 selected 候选推导，不代表检测器内部全部拒绝原因。",
    "时间戳沿用 dart_video_replay 按视频标称帧率生成的时间轴，不恢复录制丢帧造成的真实时间间隙。",
]

FRAME_CSV_FIELDS = (
    "video_id",
    "video_path",
    "label",
    "frame",
    "source_frame",
    "timestamp_us",
    "state",
    "valid",
    "predicted",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "equivalent_diameter_px",
    *BRIGHTNESS_FIELDS,
    *REJECT_FIELDS,
    "candidate_count",
)
CANDIDATE_CSV_FIELDS = (
    "video_id",
    "video_path",
    "label",
    "frame",
    "timestamp_us",
    "candidate_index",
    "source",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "width_px",
    "height_px",
    "equivalent_diameter_px",
    "score",
    *BRIGHTNESS_FIELDS,
    "selected",
    "inside_capture_cone",
    "decision_reason",
)
SUMMARY_BASE_FIELDS = (
    "video_id",
    "video_path",
    "label",
    "status",
    "error",
    "processed_frames",
    "final_valid_frames",
    "final_observed_frames",
    "final_tracking_frames",
    "candidate_count",
    "selected_candidate_count",
    *REJECT_FIELDS,
    "final_diameter_px_count",
    "final_diameter_px_mean",
    "final_diameter_px_min",
    "final_diameter_px_max",
    "candidate_diameter_px_count",
    "candidate_diameter_px_mean",
    "candidate_diameter_px_min",
    "candidate_diameter_px_max",
)


class AuditError(Exception):
    """A user-correctable input or replay-contract error."""


class OutputDirectoryError(AuditError):
    """The requested output path cannot be safely used."""


@dataclass
class RunningStats:
    count: int = 0
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: float) -> None:
        if not math.isfinite(value):
            raise AuditError("统计值不是有限数")
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def csv_values(self) -> tuple[int, float | str, float | str, float | str]:
        if self.count == 0:
            return 0, "", "", ""
        return (
            self.count,
            self.total / self.count,
            self.minimum if self.minimum is not None else "",
            self.maximum if self.maximum is not None else "",
        )


@dataclass
class VideoMetrics:
    video_id: str
    video_path: str
    label: str
    status: str = "success"
    error: str = ""
    processed_frames: int = 0
    final_valid_frames: int = 0
    final_observed_frames: int = 0
    final_tracking_frames: int = 0
    candidate_count: int = 0
    selected_candidate_count: int = 0
    source_counts: dict[str, int] = field(default_factory=dict)
    reject_totals: dict[str, int] = field(
        default_factory=lambda: {name: 0 for name in REJECT_FIELDS}
    )
    final_diameter: RunningStats = field(default_factory=RunningStats)
    candidate_diameter: RunningStats = field(default_factory=RunningStats)
    brightness: dict[str, RunningStats] = field(
        default_factory=lambda: {
            f"{prefix}_{name}": RunningStats()
            for prefix in BRIGHTNESS_PREFIXES
            for name in BRIGHTNESS_FIELDS
        }
    )

    def summary_row(self, sources: set[str]) -> dict[str, Any]:
        row: dict[str, Any] = {
            "video_id": self.video_id,
            "video_path": self.video_path,
            "label": self.label,
            "status": self.status,
            "error": self.error,
            "processed_frames": self.processed_frames,
            "final_valid_frames": self.final_valid_frames,
            "final_observed_frames": self.final_observed_frames,
            "final_tracking_frames": self.final_tracking_frames,
            "candidate_count": self.candidate_count,
            "selected_candidate_count": self.selected_candidate_count,
        }
        row.update(self.reject_totals)
        for prefix, stats in (
            ("final_diameter_px", self.final_diameter),
            ("candidate_diameter_px", self.candidate_diameter),
        ):
            count, mean, minimum, maximum = stats.csv_values()
            row[f"{prefix}_count"] = count
            row[f"{prefix}_mean"] = mean
            row[f"{prefix}_min"] = minimum
            row[f"{prefix}_max"] = maximum
        for name, stats in self.brightness.items():
            count, mean, minimum, maximum = stats.csv_values()
            row[f"{name}_count"] = count
            row[f"{name}_avg"] = mean
            row[f"{name}_min"] = minimum
            row[f"{name}_max"] = maximum
        for source in sources:
            row[f"source_{_source_column_name(source)}_count"] = self.source_counts.get(source, 0)
        return row


class CsvSink:
    def __init__(self, path: Path, fieldnames: tuple[str, ...]) -> None:
        self._file: TextIO = path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._file, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        self._writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是正整数") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return result


def _nonnegative_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是非负整数") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("必须是非负整数")
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="串行运行 dart_video_replay 并生成离线逐帧、候选和亮度审计数据。"
    )
    parser.add_argument("--input", type=Path, action="append", default=[], help="视频文件或递归扫描目录，可重复")
    parser.add_argument("--manifest", type=Path, help="递归发现现存视频路径的 JSON manifest")
    parser.add_argument("--binary", type=Path, required=True, help="dart_video_replay 可执行文件")
    parser.add_argument("--config", type=Path, required=True, help="源检测器配置，不会被修改")
    parser.add_argument("--output-dir", type=Path, required=True, help="必须为空或不存在的输出目录")
    parser.add_argument("--frame-step", type=_positive_int, default=1)
    parser.add_argument("--max-frames", type=_nonnegative_int, default=0)
    parser.add_argument("--annotated-every", type=_positive_int, default=30)
    parser.add_argument("--opencv-threads", type=_positive_int, default=1)
    parser.add_argument("--label", help="写入表格与标注图的统一标签")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_file(path: Path, role: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError as exc:
        raise AuditError(f"{role}路径不存在或无法读取：{path}（{exc}）") from exc
    if not resolved.is_file():
        raise AuditError(f"{role}不是文件：{resolved}")
    return resolved


def _video_files_from_input(path: Path) -> list[Path]:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError as exc:
        raise AuditError(f"输入路径不存在或无法读取：{path}（{exc}）") from exc
    if resolved.is_file():
        if resolved.suffix.lower() not in VIDEO_EXTENSIONS:
            raise AuditError(f"输入文件扩展名不是支持的视频格式：{resolved}")
        return [resolved]
    if not resolved.is_dir():
        raise AuditError(f"输入路径既不是文件也不是目录：{resolved}")
    return [
        child.resolve()
        for child in resolved.rglob("*")
        if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS
    ]


def _manifest_video_strings(value: Any):
    if isinstance(value, str):
        if Path(value).suffix.lower() in VIDEO_EXTENSIONS:
            yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _manifest_video_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _manifest_video_strings(child)


def _video_files_from_manifest(path: Path) -> tuple[list[Path], int]:
    manifest_path = _normalize_file(path, "manifest")
    try:
        with manifest_path.open("r", encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"无法读取 JSON manifest {manifest_path}：{exc}") from exc
    videos: list[Path] = []
    missing = 0
    for reference in _manifest_video_strings(data):
        candidate = Path(reference).expanduser()
        options = [candidate] if candidate.is_absolute() else [manifest_path.parent / candidate, candidate]
        found: Path | None = None
        for option in options:
            try:
                resolved = option.resolve(strict=True)
            except OSError:
                continue
            if resolved.is_file() and resolved.suffix.lower() in VIDEO_EXTENSIONS:
                found = resolved
                break
        if found is None:
            missing += 1
        else:
            videos.append(found)
    return videos, missing


def _collect_videos(inputs: list[Path], manifest_path: Path | None) -> tuple[list[Path], int]:
    videos: list[Path] = []
    missing_manifest_paths = 0
    for input_path in inputs:
        videos.extend(_video_files_from_input(input_path))
    if manifest_path is not None:
        found, missing_manifest_paths = _video_files_from_manifest(manifest_path)
        videos.extend(found)
    deduplicated: dict[str, Path] = {}
    for video in videos:
        resolved = video.resolve(strict=True)
        deduplicated.setdefault(os.path.normcase(str(resolved)), resolved)
    result = sorted(deduplicated.values(), key=lambda item: (str(item).casefold(), str(item)))
    if not result:
        raise AuditError("没有发现现存的支持格式视频；请检查 --input 或 --manifest")
    return result, missing_manifest_paths


def _rewrite_config_setting(text: str, key: str, value: str) -> str:
    active_key = re.compile(rf"^\ufeff?[ \t]*{re.escape(key)}(?=$|[ \t=])")
    setting = re.compile(
        rf"(?P<prefix>\ufeff?[ \t]*{re.escape(key)}[ \t]*=[ \t]*)"
        rf"(?P<value>[^ \t\r\n#;]+)"
        rf"(?P<suffix>[ \t]*(?:[#;][^\r\n]*)?)"
        rf"(?P<newline>\r?\n?)$"
    )
    matches = 0
    rewritten: list[str] = []
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("#", ";")) or not active_key.match(line):
            rewritten.append(line)
            continue
        matches += 1
        parsed = setting.match(line)
        if parsed is None:
            raise AuditError(f"配置键格式无效：{key}")
        rewritten.append(
            f"{parsed.group('prefix')}{value}{parsed.group('suffix')}{parsed.group('newline')}"
        )
    if matches != 1:
        raise AuditError(f"配置中必须恰有一个有效 {key}，实际找到 {matches} 个")
    return "".join(rewritten)


def _effective_config(source_config: Path, output_path: Path) -> None:
    try:
        with source_config.open("r", encoding="utf-8", newline="") as source:
            text = source.read()
        text = _rewrite_config_setting(text, "debug.log_candidates", "true")
        text = _rewrite_config_setting(text, "debug.json_log_every_n_frames", "1")
        with output_path.open("w", encoding="utf-8", newline="") as target:
            target.write(text)
    except (OSError, UnicodeError) as exc:
        raise AuditError(f"无法读取或写入 effective 配置：{exc}") from exc


def _video_id(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-") or "video"
    digest = hashlib.sha256(os.path.normcase(str(path)).encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{digest}"


def _source_column_name(source: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", source).strip("_").lower()
    return slug or "unknown"


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(f"JSON 字段 {field_name} 不是数值")
    result = float(value)
    if not math.isfinite(result):
        raise AuditError(f"JSON 字段 {field_name} 不是有限数")
    return result


def _integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AuditError(f"JSON 字段 {field_name} 不是非负整数")
    return value


def _boolean(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise AuditError(f"JSON 字段 {field_name} 不是布尔值")
    return value


def _bbox(record: dict[str, Any], prefix: str = "") -> tuple[float, float, float, float]:
    names = ("bbox_x", "bbox_y", "bbox_w", "bbox_h")
    return tuple(_number(record.get(name), f"{prefix}{name}") for name in names)  # type: ignore[return-value]


def _equivalent_diameter(width: float, height: float) -> float | None:
    if width <= 0 or height <= 0:
        return None
    return math.sqrt(width * height)


def _roi_bounds(
    image: np.ndarray, bbox: tuple[float, float, float, float]
) -> tuple[int, int, int, int] | None:
    x, y, width, height = bbox
    if width <= 0 or height <= 0:
        return None
    image_height, image_width = image.shape[:2]
    x0 = max(0, math.floor(x))
    y0 = max(0, math.floor(y))
    x1 = min(image_width, math.ceil(x + width))
    y1 = min(image_height, math.ceil(y + height))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _roi_metrics(
    image: np.ndarray, bbox: tuple[float, float, float, float]
) -> dict[str, float | int | None]:
    bounds = _roi_bounds(image, bbox)
    if bounds is None:
        return {name: None for name in BRIGHTNESS_FIELDS}
    x0, y0, x1, y1 = bounds
    roi = image[y0:y1, x0:x1]
    luma = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return {
        "luma_mean": float(np.mean(luma, dtype=np.float64)),
        "luma_p95": float(np.percentile(luma, 95)),
        "luma_max": int(np.max(luma)),
        "green_mean": float(np.mean(roi[:, :, 1], dtype=np.float64)),
        "saturated_fraction": float(np.mean(np.any(roi >= 250, axis=2))),
    }


def _add_brightness(metrics: VideoMetrics, prefix: str, values: dict[str, Any]) -> None:
    for name in BRIGHTNESS_FIELDS:
        value = values[name]
        if value is not None:
            metrics.brightness[f"{prefix}_{name}"].add(float(value))


def _diagnostic_counts(record: dict[str, Any]) -> dict[str, int]:
    diagnostics = record.get("detector_diagnostics")
    if not isinstance(diagnostics, dict):
        raise AuditError("JSONL 缺少 detector_diagnostics；effective 配置未产生逐帧拒绝计数")
    return {name: _integer(diagnostics.get(name), f"detector_diagnostics.{name}") for name in REJECT_FIELDS}


def _candidate_reason(selected: bool, inside_cone: bool, any_selected: bool) -> str:
    if selected:
        return "accepted_selected"
    if not inside_cone:
        return "rejected_capture_cone"
    if any_selected:
        return "rejected_lower_rank"
    return "not_selected_unattributed"


def _run_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        environment[name] = "1"
    environment["OMP_DYNAMIC"] = "FALSE"
    return environment


def _read_replay_summary(stdout: str) -> dict[str, Any]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise AuditError("dart_video_replay 没有输出 JSON 汇总")
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise AuditError(f"无法解析 dart_video_replay 汇总 JSON：{exc}") from exc
    if not isinstance(result, dict):
        raise AuditError("dart_video_replay 汇总不是 JSON 对象")
    return result


def _draw_labeled_box(
    image: np.ndarray,
    bbox: tuple[float, float, float, float],
    color: tuple[int, int, int],
    label: str,
) -> None:
    bounds = _roi_bounds(image, bbox)
    if bounds is None:
        return
    x0, y0, x1, y1 = bounds
    cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), color, 2, cv2.LINE_AA)
    font_scale = 0.42
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    text_x = x0
    text_y = y0 - 5 if y0 > text_height + 8 else min(image.shape[0] - 2, y0 + text_height + 7)
    background_top = max(0, text_y - text_height - 4)
    background_bottom = min(image.shape[0] - 1, text_y + baseline + 2)
    background_right = min(image.shape[1] - 1, text_x + text_width + 5)
    cv2.rectangle(
        image,
        (text_x, background_top),
        (background_right, background_bottom),
        (0, 0, 0),
        cv2.FILLED,
    )
    cv2.putText(
        image,
        label,
        (text_x + 2, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _annotate_frame(
    image: np.ndarray,
    row: dict[str, Any],
    candidates: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> np.ndarray:
    final_color = (255, 255, 0)
    if row["valid"]:
        bbox = (row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"])
        diameter = row["equivalent_diameter_px"]
        luma = row["luma_mean"]
        _draw_labeled_box(
            image,
            bbox,
            final_color,
            f"FINAL size={diameter:.1f}px Ymean={luma:.1f}" if luma is not None else f"FINAL size={diameter:.1f}px",
        )
    source_colors = {
        "halo": (0, 180, 255),
        "saturated_core": (255, 180, 0),
        "normalized_response": (255, 0, 255),
        "unknown": (190, 190, 190),
    }
    for candidate, output_row in zip(candidates, candidate_rows, strict=True):
        bbox = _bbox(candidate, "candidate.")
        selected = output_row["selected"]
        color = (0, 255, 0) if selected else source_colors.get(output_row["source"], source_colors["unknown"])
        diameter = output_row["equivalent_diameter_px"]
        luma = output_row["luma_mean"]
        luma_text = "--" if luma is None else f"{luma:.1f}"
        label = (
            f"{output_row['source']} size={diameter:.1f}px Y={luma_text} "
            f"{output_row['decision_reason']}"
        )
        _draw_labeled_box(image, bbox, color, label)

    legend = [
        ("final", final_color),
        ("selected candidate", (0, 255, 0)),
        ("halo", (0, 180, 255)),
        ("saturated_core", (255, 180, 0)),
        ("normalized_response", (255, 0, 255)),
        ("other source", (190, 190, 190)),
    ]
    line_height = 17
    panel_width = 0
    for text, _ in legend:
        width, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        panel_width = max(panel_width, width)
    cv2.rectangle(image, (0, 0), (panel_width + 24, len(legend) * line_height + 6), (0, 0, 0), cv2.FILLED)
    for index, (text, color) in enumerate(legend):
        y = 17 + index * line_height
        cv2.putText(image, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return image


def _frame_record(
    metrics: VideoMetrics,
    row: dict[str, Any],
    image: np.ndarray,
    source_frame: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frame = _integer(row.get("frame"), "frame")
    if frame != source_frame:
        raise AuditError(f"JSONL 帧号 {frame} 与第二遍视频读取帧号 {source_frame} 不一致")
    timestamp_us = _integer(row.get("timestamp_us"), "timestamp_us")
    valid = _boolean(row.get("valid"), "valid")
    predicted = _boolean(row.get("predicted"), "predicted")
    state = row.get("state")
    if not isinstance(state, str):
        raise AuditError("JSONL 字段 state 不是字符串")
    bbox = _bbox(row)
    diameter = _equivalent_diameter(bbox[2], bbox[3])
    final_brightness = _roi_metrics(image, bbox) if valid else {
        name: None for name in BRIGHTNESS_FIELDS
    }
    reject_counts = _diagnostic_counts(row)
    raw_candidates = row.get("candidates")
    if not isinstance(raw_candidates, list):
        raise AuditError("JSONL 缺少 candidates 数组")
    if any(not isinstance(candidate, dict) for candidate in raw_candidates):
        raise AuditError("JSONL candidates 中存在非对象值")
    any_selected = any(candidate.get("selected") is True for candidate in raw_candidates)
    candidate_rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(raw_candidates):
        candidate_bbox = _bbox(candidate, "candidate.")
        candidate_width, candidate_height = candidate_bbox[2], candidate_bbox[3]
        selected = _boolean(candidate.get("selected"), "candidate.selected")
        inside_cone = _boolean(candidate.get("inside_capture_cone"), "candidate.inside_capture_cone")
        source = candidate.get("source")
        if not isinstance(source, str):
            raise AuditError("JSONL 字段 candidate.source 不是字符串")
        score_value = candidate.get("score")
        score = None if score_value is None else _number(score_value, "candidate.score")
        candidate_brightness = _roi_metrics(image, candidate_bbox)
        candidate_diameter = _equivalent_diameter(candidate_width, candidate_height)
        candidate_rows.append(
            {
                "video_id": metrics.video_id,
                "video_path": metrics.video_path,
                "label": metrics.label,
                "frame": frame,
                "timestamp_us": timestamp_us,
                "candidate_index": index,
                "source": source,
                "bbox_x": candidate_bbox[0],
                "bbox_y": candidate_bbox[1],
                "bbox_w": candidate_width,
                "bbox_h": candidate_height,
                "width_px": candidate_width,
                "height_px": candidate_height,
                "equivalent_diameter_px": candidate_diameter,
                "score": score,
                **candidate_brightness,
                "selected": selected,
                "inside_capture_cone": inside_cone,
                "decision_reason": _candidate_reason(selected, inside_cone, any_selected),
            }
        )
    frame_record = {
        "video_id": metrics.video_id,
        "video_path": metrics.video_path,
        "label": metrics.label,
        "frame": frame,
        "source_frame": frame,
        "timestamp_us": timestamp_us,
        "state": state,
        "valid": valid,
        "predicted": predicted,
        "bbox_x": bbox[0],
        "bbox_y": bbox[1],
        "bbox_w": bbox[2],
        "bbox_h": bbox[3],
        "equivalent_diameter_px": diameter,
        **final_brightness,
        "reject_counts": reject_counts,
        "candidate_count": len(raw_candidates),
    }
    return frame_record, candidate_rows


def _process_jsonl(
    video: Path,
    jsonl_path: Path,
    metrics: VideoMetrics,
    frame_csv: CsvSink,
    candidate_csv: CsvSink,
    frames_jsonl: TextIO,
    frame_step: int,
    max_frames: int,
    annotated_every: int,
    output_dir: Path,
    replay_summary: dict[str, Any],
) -> None:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise AuditError(f"第二遍 OpenCV 无法打开视频：{video}")
    annotation_dir = output_dir / "annotated" / metrics.video_id
    source_frame = 0
    try:
        with jsonl_path.open("r", encoding="utf-8") as jsonl_source:
            while max_frames == 0 or source_frame < max_frames:
                ok, image = capture.read()
                if not ok:
                    break
                if source_frame % frame_step == 0:
                    line = jsonl_source.readline()
                    if not line:
                        raise AuditError(f"视频第 {source_frame} 帧有采样，但回放 JSONL 已提前结束")
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise AuditError(f"JSONL 第 {metrics.processed_frames + 1} 行无效：{exc}") from exc
                    if not isinstance(record, dict):
                        raise AuditError("JSONL 帧记录不是对象")
                    frame_record, candidate_rows = _frame_record(
                        metrics, record, image, source_frame
                    )
                    reject_counts = frame_record["reject_counts"]
                    for name, count in reject_counts.items():
                        metrics.reject_totals[name] += count
                    if frame_record["valid"]:
                        metrics.final_valid_frames += 1
                        if frame_record["predicted"]:
                            pass
                        else:
                            metrics.final_observed_frames += 1
                    if str(frame_record["state"]).lower() == "tracking":
                        metrics.final_tracking_frames += 1
                    final_diameter = frame_record["equivalent_diameter_px"]
                    if frame_record["valid"] and final_diameter is not None:
                        metrics.final_diameter.add(final_diameter)
                    _add_brightness(metrics, "final_roi", frame_record)
                    metrics.candidate_count += len(candidate_rows)
                    metrics.selected_candidate_count += sum(
                        1 for candidate in candidate_rows if candidate["selected"]
                    )
                    for candidate in candidate_rows:
                        metrics.source_counts[candidate["source"]] = (
                            metrics.source_counts.get(candidate["source"], 0) + 1
                        )
                        candidate_diameter = candidate["equivalent_diameter_px"]
                        if candidate_diameter is not None:
                            metrics.candidate_diameter.add(candidate_diameter)
                        _add_brightness(metrics, "candidate_roi", candidate)
                        candidate_csv.write(candidate)
                    csv_frame = {key: frame_record.get(key, "") for key in FRAME_CSV_FIELDS}
                    csv_frame.update(reject_counts)
                    frame_csv.write(csv_frame)
                    frames_jsonl.write(json.dumps(frame_record, ensure_ascii=False, allow_nan=False) + "\n")
                    if metrics.processed_frames % annotated_every == 0:
                        annotation_dir.mkdir(parents=True, exist_ok=True)
                        annotated = _annotate_frame(image, frame_record, record["candidates"], candidate_rows)
                        image_path = annotation_dir / f"frame_{source_frame:08d}.png"
                        if not cv2.imwrite(str(image_path), annotated):
                            raise AuditError(f"无法写入标注 PNG：{image_path}")
                    metrics.processed_frames += 1
                source_frame += 1
            if next((line for line in jsonl_source if line.strip()), None) is not None:
                raise AuditError("回放 JSONL 含有第二遍视频读取未覆盖的额外帧记录")
    finally:
        capture.release()
    expected_frames = replay_summary.get("frames")
    if not isinstance(expected_frames, int) or isinstance(expected_frames, bool):
        raise AuditError("dart_video_replay 汇总缺少有效 frames 字段")
    if expected_frames != metrics.processed_frames:
        raise AuditError(
            f"JSONL 处理帧数 {metrics.processed_frames} 与回放汇总 frames={expected_frames} 不一致"
        )


def _run_replay(
    binary: Path,
    video: Path,
    config: Path,
    jsonl: Path,
    frame_step: int,
    max_frames: int,
    opencv_threads: int,
) -> tuple[dict[str, Any], str, str, list[str]]:
    command = [
        str(binary),
        "--input",
        str(video),
        "--config",
        str(config),
        "--jsonl",
        str(jsonl),
        "--no-overlay-video",
        "--frame-step",
        str(frame_step),
        "--max-frames",
        str(max_frames),
        "--opencv-threads",
        str(opencv_threads),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[2],
            env=_run_environment(),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise AuditError(f"无法启动 dart_video_replay：{exc}") from exc
    if completed.returncode != 0:
        details = completed.stderr.strip() or completed.stdout.strip() or "没有错误输出"
        raise AuditError(f"dart_video_replay 退出码 {completed.returncode}：{details[-4000:]}")
    return _read_replay_summary(completed.stdout), completed.stdout, completed.stderr, command


def _summary_fields(sources: set[str]) -> tuple[str, ...]:
    fields = list(SUMMARY_BASE_FIELDS)
    for prefix in BRIGHTNESS_PREFIXES:
        for name in BRIGHTNESS_FIELDS:
            fields.extend(
                (
                    f"{prefix}_{name}_count",
                    f"{prefix}_{name}_avg",
                    f"{prefix}_{name}_min",
                    f"{prefix}_{name}_max",
                )
            )
    fields.extend(f"source_{_source_column_name(source)}_count" for source in sorted(sources))
    return tuple(fields)


def _write_summary(path: Path, metrics: list[VideoMetrics]) -> None:
    sources = set(KNOWN_CANDIDATE_SOURCES) | {
        source for item in metrics for source in item.source_counts
    }
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=_summary_fields(sources),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for item in metrics:
            writer.writerow(item.summary_row(sources))


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as target:
        json.dump(manifest, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write("\n")
    temporary.replace(path)


def _empty_outputs(output_dir: Path) -> tuple[CsvSink, CsvSink, TextIO]:
    frame_csv = CsvSink(output_dir / "frames.csv", FRAME_CSV_FIELDS)
    candidate_csv = CsvSink(output_dir / "candidates.csv", CANDIDATE_CSV_FIELDS)
    frames_jsonl = (output_dir / "frames.jsonl").open("w", encoding="utf-8", newline="\n")
    return frame_csv, candidate_csv, frames_jsonl


def _existing_output_check(output_dir: Path) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise OutputDirectoryError(f"输出路径不是目录：{output_dir}")
    if output_dir.is_dir() and next(output_dir.iterdir(), None) is not None:
        raise OutputDirectoryError(f"输出目录非空，为保护现场证据已拒绝覆盖：{output_dir}")


def run_audit(args: argparse.Namespace) -> int:
    try:
        output_dir = args.output_dir.expanduser().resolve()
        _existing_output_check(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, OutputDirectoryError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "python_version": platform.python_version(),
        "binary_version": "not_reported_by_dart_video_replay_cli",
        "status": "failed",
        "success": False,
        "command": command,
        "input_sha256": [],
        "binary_sha256": None,
        "source_config_sha256": None,
        "effective_config_sha256": None,
        "selection_manifests": [],
        "missing_manifest_video_paths": 0,
        "videos": [],
        "errors": [],
        "limitations": LIMITATIONS,
    }
    metrics_list: list[VideoMetrics] = []
    frame_csv: CsvSink | None = None
    candidate_csv: CsvSink | None = None
    frames_jsonl: TextIO | None = None
    try:
        if not args.input and args.manifest is None:
            raise AuditError("至少提供一次 --input 或一个 --manifest")
        binary = _normalize_file(args.binary, "二进制")
        source_config = _normalize_file(args.config, "源配置")
        videos, missing_paths = _collect_videos(args.input, args.manifest)
        manifest["missing_manifest_video_paths"] = missing_paths
        if args.manifest is not None:
            manifest_path = _normalize_file(args.manifest, "manifest")
            manifest["selection_manifests"].append(
                {"path": str(manifest_path), "sha256": _sha256(manifest_path)}
            )
        manifest["input_sha256"] = [
            {"path": str(video), "sha256": _sha256(video)} for video in videos
        ]
        manifest["binary_sha256"] = {"path": str(binary), "sha256": _sha256(binary)}
        manifest["source_config_sha256"] = {
            "path": str(source_config),
            "sha256": _sha256(source_config),
        }
        effective_config = output_dir / "effective_config.conf"
        _effective_config(source_config, effective_config)
        manifest["effective_config_sha256"] = {
            "path": str(effective_config),
            "sha256": _sha256(effective_config),
        }
        manifest["options"] = {
            "frame_step": args.frame_step,
            "max_frames": args.max_frames,
            "annotated_every": args.annotated_every,
            "opencv_threads": args.opencv_threads,
            "label": args.label,
        }
        frame_csv, candidate_csv, frames_jsonl = _empty_outputs(output_dir)
        for video in videos:
            video_id = _video_id(video)
            metrics = VideoMetrics(
                video_id=video_id,
                video_path=str(video),
                label=args.label if args.label is not None else video.stem,
            )
            metrics_list.append(metrics)
            entry: dict[str, Any] = {
                "video_id": video_id,
                "path": str(video),
                "status": "running",
                "replay_summary": None,
                "error": "",
            }
            manifest["videos"].append(entry)
            raw_jsonl = output_dir / f".{video_id}.replay.jsonl"
            try:
                replay_summary, stdout, stderr, replay_command = _run_replay(
                    binary,
                    video,
                    effective_config,
                    raw_jsonl,
                    args.frame_step,
                    args.max_frames,
                    args.opencv_threads,
                )
                entry["replay_summary"] = replay_summary
                entry["command"] = replay_command
                entry["stdout"] = stdout[-4000:]
                if stderr.strip():
                    entry["stderr"] = stderr[-4000:]
                _process_jsonl(
                    video,
                    raw_jsonl,
                    metrics,
                    frame_csv,
                    candidate_csv,
                    frames_jsonl,
                    args.frame_step,
                    args.max_frames,
                    args.annotated_every,
                    output_dir,
                    replay_summary,
                )
                entry["status"] = "success"
            except Exception as exc:
                metrics.status = "failed"
                metrics.error = f"{type(exc).__name__}: {exc}"
                entry["status"] = "failed"
                entry["error"] = metrics.error
                manifest["errors"].append(f"{video}: {metrics.error}")
                print(f"处理失败 {video}：{metrics.error}", file=sys.stderr)
            finally:
                try:
                    raw_jsonl.unlink(missing_ok=True)
                except OSError as exc:
                    manifest["errors"].append(f"无法删除中间 JSONL {raw_jsonl}：{exc}")
        frame_csv.close()
        frame_csv = None
        candidate_csv.close()
        candidate_csv = None
        frames_jsonl.close()
        frames_jsonl = None
        _write_summary(output_dir / "summary.csv", metrics_list)
        manifest["outputs"] = {
            "effective_config": str(effective_config),
            "summary_csv": str(output_dir / "summary.csv"),
            "frames_csv": str(output_dir / "frames.csv"),
            "frames_jsonl": str(output_dir / "frames.jsonl"),
            "candidates_csv": str(output_dir / "candidates.csv"),
            "annotated_dir": str(output_dir / "annotated"),
        }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        manifest["errors"].append(error)
        print(f"错误：{error}", file=sys.stderr)
    finally:
        for sink in (frame_csv, candidate_csv):
            if sink is not None:
                sink.close()
        if frames_jsonl is not None:
            frames_jsonl.close()

    manifest["success"] = not manifest["errors"] and bool(metrics_list) and all(
        item.status == "success" for item in metrics_list
    )
    manifest["status"] = "success" if manifest["success"] else "failed"
    try:
        _write_manifest(output_dir / "manifest.json", manifest)
    except OSError as exc:
        print(f"无法写入 manifest.json：{exc}", file=sys.stderr)
        return 1
    return 0 if manifest["success"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.frame_step <= 0 or args.max_frames < 0 or args.annotated_every <= 0 or args.opencv_threads <= 0:
        parser.error("数值参数超出允许范围")
    cv2.setNumThreads(args.opencv_threads)
    return run_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
