#!/usr/bin/env python3
"""构建飞行日志 1200 帧人工标注批次；仅从日志排序，不生成标注。"""
from __future__ import annotations

import argparse
import bisect
import collections
import datetime as dt
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE.parents[3]
METADATA = SOURCE / "metadata"
RUN_MAP_PATH = METADATA / "flight_20261204_05_run_map.json"
REVIEW54_PATH = METADATA / "flight_20261204_05_review54.json"
DEFAULT_OUTPUT_ROOT = Path("D:/Developer/RoboMaster/仿真/label_web_out/flight_20261204_05_1200")
LEGACY_OUTPUT = Path("D:/Developer/RoboMaster/仿真/label_web_out/tasks_pack")
SEED = 20261217
DEFAULT_SSIM_THRESHOLD = 0.995
DEFAULT_COUNTS = {"review54": 54, "far": 528, "baseline": 456, "no_target": 162}
POOL_ORDER = ("review54", "far", "baseline", "no_target")
SELECTION_POOL_ORDER = POOL_ORDER
REASONS = {
    "review54": "historical_pending_review",
    "far": "far_stage_sample",
    "baseline": "per_flight_coverage_sample",
    "no_target": "no_target_occlusion_candidate",
}
STANDARD_GAP_NS = 500_000_000
FAST_GAP_NS = 250_000_000
FAR_CONTEXT_STEPS = 16
FEATURE_SIZE = (64, 36)
MANIFEST_NAME = ".build_flight1200.json"


class BuildError(RuntimeError):
    """输入或输出不满足新批次契约。"""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BuildError(message)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"非有限 JSON 数值：{value}")


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise BuildError(f"无法读取有效 JSON：{path}：{exc}") from exc


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise BuildError(f"无法读取文件：{path}：{exc}") from exc
    return digest.hexdigest()


def _resolve_path(value: Any, base_path: Path, label: str) -> Path:
    require(isinstance(value, str) and value.strip(), f"{label} 必须是非空路径。")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_path / path
    return path.resolve()


def _date_digits(value: Any) -> str:
    require(isinstance(value, str), "run_map.date 必须是字符串。")
    digits = "".join(character for character in value if character.isdigit())
    if len(digits) == 4:
        digits = "2026" + digits
    require(len(digits) == 8 and digits.startswith("202612"), f"不支持的发次日期：{value!r}")
    try:
        dt.datetime.strptime(digits, "%Y%m%d")
    except ValueError as exc:
        raise BuildError(f"无效发次日期：{value!r}") from exc
    require(digits in ("20261204", "20261205"), f"发次日期超出冻结范围：{value!r}")
    return digits


def _numeric(value: Any, label: str) -> float:
    require(type(value) in (int, float) and math.isfinite(float(value)), f"{label} 必须是有限数值。")
    return float(value)


def _read_source_ns(path: Path) -> list[int]:
    require(path.is_file(), f"缺少 source_ns 时间索引：{path}")
    values: list[int] = []
    try:
        with path.open("r", encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                text = line.strip()
                require(bool(text), f"source_ns 时间索引第 {line_number} 行为空：{path}")
                try:
                    value = int(text, 10)
                except ValueError as exc:
                    raise BuildError(f"source_ns 时间索引第 {line_number} 行不是整数：{path}") from exc
                require(value > 0, f"source_ns 时间戳必须为正数：{path}:{line_number}")
                if values:
                    require(value > values[-1], f"source_ns 必须严格递增：{path}:{line_number}")
                values.append(value)
    except OSError as exc:
        raise BuildError(f"无法读取 source_ns 时间索引：{path}：{exc}") from exc
    require(bool(values), f"source_ns 时间索引为空：{path}")
    return values


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    require(ffprobe is not None, "找不到 ffprobe；请先安装 FFmpeg 并加入 PATH。")
    command = [
        ffprobe,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        streams = json.loads(result.stdout, parse_constant=_reject_json_constant).get("streams", [])
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as exc:
        raise BuildError(f"ffprobe 无法读取媒体：{path}：{exc}") from exc
    require(bool(streams), f"媒体没有可解码的视频流：{path}")
    stream = streams[0]
    try:
        frame_count = int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0)
        width = int(stream["width"])
        height = int(stream["height"])
        numerator, denominator = (float(part) for part in stream["avg_frame_rate"].split("/", 1))
        fps = numerator / denominator
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise BuildError(f"媒体缺少有效的尺寸、帧数或帧率：{path}") from exc
    require(frame_count > 0 and width > 0 and height > 0 and math.isfinite(fps) and fps > 0,
            f"媒体信息无效：{path}")
    return {"frames": frame_count, "width": width, "height": height, "fps": fps}


def _read_run_map(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = load_json(path)
    require(isinstance(raw, dict) and raw.get("schema_version") == 1, "run_map schema_version 必须为 1。")
    base_path = _resolve_path(raw.get("paths_relative_to"), PROJECT_ROOT, "run_map.paths_relative_to")
    runs = raw.get("runs")
    require(isinstance(runs, list) and len(runs) == 38, "run_map 必须恰含 38 发。")
    prepared: list[dict[str, Any]] = []
    seen_clips: set[int] = set()
    seen_keys: set[str] = set()
    for position, item in enumerate(runs, 1):
        require(isinstance(item, dict), f"run_map.runs[{position - 1}] 必须是对象。")
        for key in (
            "clip", "date", "aircraft", "flight_index", "run_alias", "run_key", "release", "run",
            "video_path", "source_time_index_path", "source_time_index_zero_based",
            "source_time_index_count", "camera_settings_path", "camera_settings_status",
            "camera_exposure_config_path", "camera_settings_json_pointers", "split", "launch_evidence",
        ):
            require(key in item, f"第 {position} 发缺少 run_map 字段 {key}。")
        clip = item["clip"]
        flight_index = item["flight_index"]
        aircraft = item["aircraft"]
        require(type(clip) is int and clip >= 38, f"第 {position} 发 clip 无效。")
        require(type(flight_index) is int and flight_index > 0, f"第 {position} 发 flight_index 无效。")
        require(type(aircraft) is int and aircraft in (1, 2), f"第 {position} 发 aircraft 必须是 1 或 2。")
        require(clip not in seen_clips, f"run_map 存在重复 clip：{clip}")
        seen_clips.add(clip)
        for key in ("run_alias", "run_key", "release", "run"):
            require(isinstance(item[key], str) and item[key].strip(), f"第 {position} 发 {key} 必须是非空字符串。")
        require(item["run_key"] not in seen_keys, f"run_map 存在重复 run_key：{item['run_key']}")
        seen_keys.add(item["run_key"])
        date_key = _date_digits(item["date"])
        expected_alias = f"{date_key}-{flight_index:02d}"
        require(item["run_alias"] == expected_alias, f"run_alias 与日期/发次序号不一致：{item['run_alias']}")
        require(item["source_time_index_zero_based"] is True,
                f"第 {position} 发 source_time_index 必须以零为起点。")
        require(type(item["source_time_index_count"]) is int and item["source_time_index_count"] > 0,
                f"第 {position} 发 source_time_index_count 无效。")
        require(isinstance(item["camera_settings_json_pointers"], dict),
                f"第 {position} 发 camera_settings_json_pointers 必须是对象。")
        require(isinstance(item["split"], str) and item["split"] in ("train", "val", "validation", "test"),
                f"第 {position} 发 split 必须为 train、validation/val 或 test。")
        require(bool(item["launch_evidence"]), f"第 {position} 发缺少 launch_evidence。")

        video_path = _resolve_path(item["video_path"], base_path, f"第 {position} 发 video_path")
        time_path = _resolve_path(item["source_time_index_path"], base_path, f"第 {position} 发 source_time_index_path")
        settings_path = _resolve_path(item["camera_settings_path"], base_path, f"第 {position} 发 camera_settings_path")
        config_path = _resolve_path(
            item["camera_exposure_config_path"], base_path, f"第 {position} 发 camera_exposure_config_path"
        )
        require(isinstance(item["camera_settings_status"], str) and item["camera_settings_status"].strip(),
                f"第 {position} 发 camera_settings_status 必须为非空字符串。")
        require(video_path.is_file(), f"第 {position} 发视频缺失：{video_path}")
        source_ns = _read_source_ns(time_path)
        require(len(source_ns) == item["source_time_index_count"],
                f"第 {position} 发 source_time_index_count 与文件行数不一致：{item['run_alias']}")
        video = probe_video(video_path)
        require(video["frames"] == len(source_ns),
                f"第 {position} 发媒体帧数与 source_ns 行数不一致：{item['run_alias']}")
        require((video["width"], video["height"]) == (1344, 760),
                f"第 {position} 发媒体尺寸不是 1344x760：{item['run_alias']}")
        require(settings_path.is_file(), f"第 {position} 发相机设置文件缺失：{settings_path}")
        require(config_path.is_file(), f"第 {position} 发曝光配置文件缺失：{config_path}")
        try:
            settings_text = settings_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise BuildError(f"无法读取相机设置文件：{settings_path}：{exc}") from exc
        has_settings_json = bool(settings_text.strip())
        if has_settings_json:
            try:
                camera_settings = json.loads(settings_text, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise BuildError(f"相机设置 JSON 无效：{settings_path}：{exc}") from exc
            require(isinstance(camera_settings, dict), f"第 {position} 发 camera_settings.json 必须是对象。")
        else:
            camera_settings = {}
        pointer_values: dict[str, Any] = {}
        for name, pointer in item["camera_settings_json_pointers"].items():
            require(isinstance(name, str) and isinstance(pointer, str),
                    f"第 {position} 发相机设置 JSON Pointer 格式无效。")
            if has_settings_json:
                pointer_values[name] = _json_pointer(camera_settings, pointer)
            else:
                require(pointer == "" or pointer.startswith("/"),
                        f"第 {position} 发相机设置 JSON Pointer 无效。")
        if has_settings_json:
            exposure_us, exposure_source = _actual_exposure(
                camera_settings, pointer_values, item["camera_settings_json_pointers"], settings_path
            )
        else:
            exposure_us, exposure_source = 0, "unknown"
        prepared.append({
            **item,
            "split": "val" if item["split"] == "validation" else item["split"],
            "_date_key": date_key,
            "_video_path": video_path,
            "_time_path": time_path,
            "_settings_path": settings_path,
            "_config_path": config_path,
            "_settings_status": item["camera_settings_status"],
            "_source_ns": source_ns,
            "_video_info": video,
            "_camera_settings": camera_settings,
            "_exposure_us": exposure_us,
            "_exposure_source": exposure_source,
        })

    require(seen_clips == set(range(38, 76)), "clip 映射必须恰为冻结编号 38–75。")
    ordered = sorted(prepared, key=lambda run: (run["_date_key"], run["flight_index"]))
    require([run["clip"] for run in ordered] == list(range(38, 76)),
            "clip 映射必须按日期和当日发次顺序冻结为 38–75。")
    dates = collections.Counter(run["_date_key"] for run in prepared)
    require(dates == {"20261204": 8, "20261205": 30}, "发次日期分布必须为 12-04 的 8 发、12-05 的 30 发。")
    aircraft_by_date = collections.Counter((run["_date_key"], run["aircraft"]) for run in prepared)
    require(aircraft_by_date == {
        ("20261204", 2): 8, ("20261205", 1): 27, ("20261205", 2): 3,
    }, "飞行器分布与冻结的 38 发范围不一致。")
    split_counts = collections.Counter(run["split"] for run in prepared)
    require(split_counts == {"train": 30, "val": 4, "test": 4}, "训练/验证/测试发次必须为 30/4/4。")
    for split in ("val", "test"):
        subset = [run for run in prepared if run["split"] == split]
        require({run["_date_key"] for run in subset} == {"20261204", "20261205"}
                and {run["aircraft"] for run in subset} == {1, 2},
                f"{split} 发次必须覆盖两天和两架飞行器。")
    return raw, ordered


def _json_pointer(document: Any, pointer: str) -> Any:
    if pointer == "":
        return document
    require(pointer.startswith("/"), f"无效 JSON Pointer：{pointer!r}")
    current = document
    for raw_part in pointer[1:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError) as exc:
                raise BuildError(f"JSON Pointer 不存在：{pointer!r}") from exc
        else:
            raise BuildError(f"JSON Pointer 不存在：{pointer!r}")
    return current


def _actual_exposure(
    settings: dict[str, Any], pointer_values: dict[str, Any], pointers: dict[str, str], settings_path: Path
) -> tuple[int, str]:
    actual_names = ("manual_shutter_us", "actual_exposure_us", "exposure_us", "manual_exposure_us")
    value: Any = None
    pointer = ""
    for name in actual_names:
        if name in pointer_values:
            value = pointer_values[name]
            pointer = pointers[name]
            break
    if value is None:
        for name in actual_names:
            if name in settings:
                value = settings[name]
                pointer = f"/{name}"
                break
    if value is None:
        return 0, "unknown"
    require(type(value) is int and 0 < value <= 1_000_000,
            f"相机设置中的实际曝光值无效：{settings_path}")
    return value, f"{settings_path.name}#{pointer}"


def _read_review54(path: Path, runs: list[dict[str, Any]], requested: int) -> list[dict[str, Any]]:
    raw = load_json(path)
    require(isinstance(raw, dict) and raw.get("schema_version") == 1, "review54 schema_version 必须为 1。")
    frames = raw.get("frames")
    require(isinstance(frames, list) and len(frames) >= requested,
            f"历史待复核帧不足：需要 {requested}，元数据仅有 {len(frames) if isinstance(frames, list) else 0}。")
    if requested == DEFAULT_COUNTS["review54"]:
        require(len(frames) == DEFAULT_COUNTS["review54"], "冻结历史清单必须恰含 54 帧。")
    by_clip = {run["clip"]: run for run in runs}
    seen: set[tuple[int, int]] = set()
    prepared: list[dict[str, Any]] = []
    for position, row in enumerate(frames, 1):
        require(isinstance(row, dict), f"review54.frames[{position - 1}] 必须是对象。")
        for key in (
            "pool", "log_order", "priority", "sample_id", "source_record_id", "clip", "run_alias",
            "run_key", "frame", "source_time_index_position", "source_ns",
        ):
            require(key in row, f"review54 第 {position} 项缺少字段 {key}。")
        require(row["pool"] == "historical_pending_review", f"review54 第 {position} 项 pool 无效。")
        require(type(row["clip"]) is int and row["clip"] in by_clip, f"review54 第 {position} 项 clip 无效。")
        require(type(row["frame"]) is int and row["frame"] >= 0, f"review54 第 {position} 项 frame 无效。")
        require(type(row["source_time_index_position"]) is int and row["source_time_index_position"] == row["frame"],
                f"review54 第 {position} 项源帧位置必须等于零基 frame。")
        require(type(row["source_ns"]) is int and row["source_ns"] > 0, f"review54 第 {position} 项 source_ns 无效。")
        require(type(row["log_order"]) is int and row["log_order"] > 0, f"review54 第 {position} 项 log_order 无效。")
        _numeric(row["priority"], f"review54 第 {position} 项 priority")
        require(isinstance(row["sample_id"], str) and row["sample_id"], f"review54 第 {position} 项 sample_id 无效。")
        require(isinstance(row["source_record_id"], str) and row["source_record_id"],
                f"review54 第 {position} 项 source_record_id 无效。")
        run = by_clip[row["clip"]]
        require(row["run_alias"] == run["run_alias"] and row["run_key"] == run["run_key"],
                f"review54 第 {position} 项发次映射与 run_map 不一致。")
        require(row["frame"] < len(run["_source_ns"])
                and row["source_ns"] == run["_source_ns"][row["frame"]],
                f"review54 第 {position} 项 source_ns 与冻结时间索引不一致。")
        identity = (row["clip"], row["frame"])
        require(identity not in seen, f"review54 含重复源帧：clip{identity[0]} frame{identity[1]}")
        seen.add(identity)
        prepared.append({**row, "sort_order": row["log_order"]})
    require(len({row["sample_id"] for row in prepared}) == len(prepared), "review54 含重复 sample_id。")
    return prepared


def ranked_candidates(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从每发 targets.jsonl 建立排序候选；机器结果仅作候选排序，不进入标签或任务字段。"""
    result: list[dict[str, Any]] = []
    for run in runs:
        index_path = run["_source_ns"]
        times_us = [value / 1000.0 for value in index_path]
        differences = [times_us[i] - times_us[i - 1] for i in range(1, len(times_us))]
        median_gap = sorted(differences)[len(differences) // 2] if differences else 33_333.0
        max_delta_us = max(20_000.0, median_gap * 0.55 + 1_000.0)
        log_path = _targets_log_path(run)
        require(log_path.is_file(), f"缺少发次 targets.jsonl 候选排序日志：{log_path}")
        best_far: dict[int, tuple[float, int]] = {}
        no_target_frames: set[int] = set()
        try:
            with log_path.open("r", encoding="utf-8-sig") as source:
                for log_order, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line, parse_constant=_reject_json_constant)
                    except (json.JSONDecodeError, ValueError) as exc:
                        if not line.endswith(("\n", "\r")) and source.read(1) == "":
                            print(
                                f"警告：忽略截断的 targets.jsonl 尾行 {log_order}：{log_path}",
                                file=sys.stderr,
                            )
                            continue
                        raise BuildError(f"targets.jsonl 第 {log_order} 行无效：{log_path}") from exc
                    if not isinstance(row, dict):
                        continue
                    source_received = row.get("source_received_us")
                    source_valid = row.get("source_metadata_valid") is True
                    timestamp = source_received if source_valid and type(source_received) is int and source_received > 0 \
                        else row.get("timestamp_us")
                    if type(timestamp) is not int or timestamp <= 0:
                        continue
                    frame = _nearest_index(times_us, timestamp, max_delta_us)
                    if frame is None:
                        continue
                    green = row.get("green") if isinstance(row.get("green"), dict) else {}
                    valid = row.get("valid") is True or green.get("valid") is True
                    predicted = row.get("predicted") is True or green.get("predicted") is True
                    if valid:
                        size = row.get("apparent_size")
                        if not isinstance(size, (int, float)) or not math.isfinite(float(size)) or size <= 0:
                            size = green.get("apparent_size")
                        if isinstance(size, (int, float)) and math.isfinite(float(size)) and size > 0:
                            candidate = (float(size), log_order)
                            prior = best_far.get(frame)
                            if prior is None or candidate < prior:
                                best_far[frame] = candidate
                    elif not predicted:
                        no_target_frames.add(frame)
        except OSError as exc:
            raise BuildError(f"无法读取 targets.jsonl：{log_path}：{exc}") from exc
        expanded_far: dict[int, tuple[float, int]] = dict(best_far)
        for frame, (size, log_order) in best_far.items():
            center_us = times_us[frame]
            for step in range(1, FAR_CONTEXT_STEPS + 1):
                for direction in (-1, 1):
                    neighbor = _nearest_index(
                        times_us,
                        center_us + direction * step * FAST_GAP_NS / 1000,
                        max_delta_us,
                    )
                    if neighbor is None:
                        continue
                    candidate = (size + step * 0.01, log_order)
                    prior = expanded_far.get(neighbor)
                    if prior is None or candidate < prior:
                        expanded_far[neighbor] = candidate
        far_rows = [
            {"clip": run["clip"], "frame": frame, "pool": "far", "sort_order": score,
             "fast": True, "_log_order": log_order}
            for frame, (score, log_order) in expanded_far.items()
        ]
        far_rows.sort(key=lambda row: (row["sort_order"], row["_log_order"], row["frame"]))
        result.extend(far_rows)
        no_target_order = _midpoint_spread(sorted(no_target_frames))
        result.extend(
            {"clip": run["clip"], "frame": frame, "pool": "no_target", "sort_order": order,
             "fast": False}
            for order, frame in enumerate(no_target_order)
        )
    return result


def _targets_log_path(run: dict[str, Any]) -> Path:
    explicit = run.get("candidate_log_path")
    if isinstance(explicit, str) and explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = run["_settings_path"].parent / path
        return path.resolve()
    return run["_settings_path"].parent / "targets.jsonl"


def _nearest_index(times_us: list[float], target_us: int, max_delta_us: float) -> int | None:
    position = bisect.bisect_left(times_us, target_us)
    choices = [index for index in (position - 1, position) if 0 <= index < len(times_us)]
    if not choices:
        return None
    nearest = min(choices, key=lambda index: (abs(times_us[index] - target_us), index))
    return nearest if abs(times_us[nearest] - target_us) <= max_delta_us else None


def _midpoint_spread(values: list[int]) -> list[int]:
    if not values:
        return []
    queue = collections.deque([(0, len(values))])
    result: list[int] = []
    while queue:
        start, stop = queue.popleft()
        if start >= stop:
            continue
        middle = (start + stop - 1) // 2
        result.append(values[middle])
        queue.append((start, middle))
        queue.append((middle + 1, stop))
    return result


def _normalize_counts(counts: dict[str, int] | None) -> dict[str, int]:
    if counts is None:
        normalized = dict(DEFAULT_COUNTS)
    else:
        require(isinstance(counts, dict), "counts 必须是池名到非负整数的对象。")
        require(set(counts) <= set(DEFAULT_COUNTS), "counts 含未知池名。")
        normalized = {pool: 0 for pool in POOL_ORDER}
        for pool, value in counts.items():
            require(type(value) is int and value >= 0, f"counts.{pool} 必须是非负整数。")
            normalized[pool] = value
    if normalized == DEFAULT_COUNTS:
        require(sum(normalized.values()) == 1200, "默认池计数必须合计 1200。")
    return normalized


def _baseline_candidates(runs: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count == 0:
        return []
    ordered_runs = sorted(runs, key=lambda run: run["clip"])
    quotient, remainder = divmod(count, len(ordered_runs))
    result: list[dict[str, Any]] = []
    for run_position, run in enumerate(ordered_runs):
        slots = quotient + (1 if run_position < remainder else 0)
        if slots == 0:
            continue
        source_ns = run["_source_ns"]
        frame_count = len(source_ns)
        targets = [
            (source_ns[0] + (source_ns[-1] - source_ns[0]) * slot // max(1, slots - 1))
            for slot in range(slots)
        ]
        zones: list[list[int]] = []
        for target in targets:
            zones.append(sorted(range(frame_count), key=lambda frame: (abs(source_ns[frame] - target), frame)))
        candidate_order: list[int] = []
        seen: set[int] = set()
        depth = 0
        while len(candidate_order) < frame_count:
            added = False
            for zone in zones:
                if depth < len(zone):
                    frame = zone[depth]
                    if frame not in seen:
                        candidate_order.append(frame)
                        seen.add(frame)
                        added = True
            if not added:
                break
            depth += 1
        result.extend(
            {"clip": run["clip"], "frame": frame, "pool": "baseline", "sort_order": order, "fast": False}
            for order, frame in enumerate(candidate_order)
        )
    return result


def _candidate_rows(ranked: list[dict[str, Any]], pool: str) -> list[dict[str, Any]]:
    aliases = {"far": "far", "far_stage_sample": "far", "no_target": "no_target",
               "no_target_occlusion_candidate": "no_target"}
    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for position, row in enumerate(ranked, 1):
        require(isinstance(row, dict), f"第 {position} 个日志候选必须是对象。")
        require(type(row.get("clip")) is int and type(row.get("frame")) is int and row["frame"] >= 0,
                f"第 {position} 个日志候选的 clip/frame 无效。")
        normalized_pool = aliases.get(row.get("pool"))
        require(normalized_pool in ("far", "no_target"), f"第 {position} 个候选 pool 无效。")
        if normalized_pool != pool:
            continue
        key = (row["clip"], row["frame"])
        if key in seen:
            continue
        seen.add(key)
        order = _numeric(row.get("sort_order", position), f"第 {position} 个候选 sort_order")
        result.append({
            "clip": row["clip"], "frame": row["frame"], "pool": pool, "sort_order": order,
            "fast": row.get("fast") is True if "fast" in row else pool == "far",
        })
    return result


def _seeded_order(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda row: (row["clip"], row["sort_order"], row["frame"]))
    rng = random.Random(SEED)
    result: list[dict[str, Any]] = []
    position = 0
    while position < len(ordered):
        end = position + 1
        key = (ordered[position]["clip"], ordered[position]["sort_order"])
        while end < len(ordered) and (ordered[end]["clip"], ordered[end]["sort_order"]) == key:
            end += 1
        tied = ordered[position:end]
        rng.shuffle(tied)
        result.extend(tied)
        position = end
    return result


def _round_robin(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    per_clip: dict[int, collections.deque[dict[str, Any]]] = {}
    for row in _seeded_order(candidates):
        per_clip.setdefault(row["clip"], collections.deque()).append(row)
    active = collections.deque(sorted(per_clip))
    result: list[dict[str, Any]] = []
    while active:
        clip = active.popleft()
        queue = per_clip[clip]
        result.append(queue.popleft())
        if queue:
            active.append(clip)
    return result


def _feature_array(value: Any) -> Any:
    import numpy as np

    array = np.asarray(value)
    if array.ndim == 3:
        import cv2

        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        array = cv2.resize(array, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
    require(array.ndim == 2 and array.size > 0, "SSIM 输入必须为非空灰度图。")
    return array


def ssim_gray(first: Any, second: Any) -> float:
    """计算已下采样灰度图的全局 SSIM。"""
    import numpy as np

    left = _feature_array(first).astype(np.float64, copy=False)
    right = _feature_array(second).astype(np.float64, copy=False)
    require(left.shape == right.shape, "SSIM 灰度图尺寸不一致。")
    mean_left = float(left.mean())
    mean_right = float(right.mean())
    centered_left = left - mean_left
    centered_right = right - mean_right
    variance_left = float(np.mean(centered_left * centered_left))
    variance_right = float(np.mean(centered_right * centered_right))
    covariance = float(np.mean(centered_left * centered_right))
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    numerator = (2 * mean_left * mean_right + c1) * (2 * covariance + c2)
    denominator = (mean_left * mean_left + mean_right * mean_right + c1) * (variance_left + variance_right + c2)
    return numerator / denominator


def decode_frames(video_path: Path, frame_indices: list[int]) -> dict[int, Any]:
    """将候选帧流式解码为下采样灰度图，供 SSIM 筛除使用。"""
    import cv2

    indices = sorted(set(frame_indices))
    if not indices:
        return {}
    capture = cv2.VideoCapture(str(video_path))
    require(capture.isOpened(), f"OpenCV 无法读取媒体：{video_path}")
    decoded: dict[int, Any] = {}
    current = -1
    try:
        for index in indices:
            require(index >= 0, f"帧号必须非负：{index}")
            while current < index:
                require(capture.grab(), f"无法解码 {video_path} 的第 {current + 1} 帧。")
                current += 1
            ok, image = capture.retrieve()
            require(ok and image is not None, f"无法读取 {video_path} 的第 {index} 帧。")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            decoded[index] = cv2.resize(gray, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
    finally:
        capture.release()
    return decoded


def write_png_frames(video_path: Path, frame_to_path: dict[int, Path]) -> None:
    """将最终入选的 MP4 帧无损写为 PNG。"""
    import cv2

    indices = sorted(frame_to_path)
    if not indices:
        return
    capture = cv2.VideoCapture(str(video_path))
    require(capture.isOpened(), f"OpenCV 无法读取媒体：{video_path}")
    current = -1
    try:
        for index in indices:
            while current < index:
                require(capture.grab(), f"无法解码 {video_path} 的第 {current + 1} 帧。")
                current += 1
            ok, image = capture.retrieve()
            require(ok and image is not None, f"无法读取 {video_path} 的第 {index} 帧。")
            target = frame_to_path[index]
            target.parent.mkdir(parents=True, exist_ok=True)
            require(bool(cv2.imwrite(str(target), image)), f"无法写入 PNG：{target}")
    finally:
        capture.release()


def _candidate_frame_features(
    runs: list[dict[str, Any]], pools: dict[str, list[dict[str, Any]]]
) -> dict[tuple[int, int], Any]:
    run_by_clip = {run["clip"]: run for run in runs}
    needed: dict[int, set[int]] = collections.defaultdict(set)
    for rows in pools.values():
        for row in rows:
            require(row["clip"] in run_by_clip, f"候选引用了未知 clip：{row['clip']}")
            run = run_by_clip[row["clip"]]
            require(row["frame"] < len(run["_source_ns"]),
                    f"候选帧超出媒体范围：clip{row['clip']} frame{row['frame']}")
            needed[row["clip"]].add(row["frame"])
    features: dict[tuple[int, int], Any] = {}
    for run in sorted(runs, key=lambda item: item["clip"]):
        indices = sorted(needed.get(run["clip"], set()))
        decoded = decode_frames(run["_video_path"], indices)
        require(set(decoded) == set(indices), f"SSIM 灰度帧解码不完整：{run['run_alias']}")
        features.update(((run["clip"], frame), value) for frame, value in decoded.items())
    return features


def select_frames(
    runs: list[dict[str, Any]],
    review_frames: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    counts: dict[str, int] | None = None,
    ssim_threshold: float = DEFAULT_SSIM_THRESHOLD,
    features: dict[tuple[int, int], Any] | None = None,
) -> list[dict[str, Any]]:
    """按固定池顺序、发次轮转、时间间隔和灰度 SSIM 选帧。

    runs 可直接使用正式字段 source_time_index_path、source_time_index_count 和
    video_path；已由 _read_run_map 读取的时间索引和媒体路径会被复用。
    """
    quotas = _normalize_counts(counts)
    require(math.isfinite(ssim_threshold) and 0.0 <= ssim_threshold <= 1.0,
            "ssim_threshold 必须处于 [0,1]。")
    normalized_runs = []
    for run in runs:
        normalized = run
        if "_source_ns" not in run:
            time_path = _resolve_path(run.get("source_time_index_path"), Path.cwd(), "source_time_index_path")
            source_ns = _read_source_ns(time_path)
            require(type(run.get("source_time_index_count")) is int
                    and run["source_time_index_count"] == len(source_ns),
                    f"source_time_index_count 与文件行数不一致：{time_path}")
            normalized = {**run, "_source_ns": source_ns}
        if features is None and "_video_path" not in normalized:
            video_path = _resolve_path(run.get("video_path"), Path.cwd(), "video_path")
            normalized = {**normalized, "_video_path": video_path}
        normalized_runs.append(normalized)
    runs = normalized_runs
    require(bool(runs) or quotas["baseline"] == 0, "baseline 候选需要至少一发。")
    by_clip = {run["clip"]: run for run in runs}
    require(len(by_clip) == len(runs), "run map 存在重复 clip。")
    baseline = _baseline_candidates(runs, quotas["baseline"])
    pools = {
        "review54": sorted(review_frames, key=lambda row: (_numeric(row["priority"], "priority"), row["log_order"])),
        "far": _candidate_rows(ranked, "far"),
        "baseline": baseline,
        "no_target": _candidate_rows(ranked, "no_target"),
    }
    for pool, rows in pools.items():
        for row in rows:
            require(row["clip"] in by_clip, f"{pool} 候选引用未知 clip：{row['clip']}")
            require(type(row["frame"]) is int and 0 <= row["frame"] < len(by_clip[row["clip"]]["_source_ns"]),
                    f"{pool} 候选帧超出媒体范围：clip{row['clip']} frame{row['frame']}")
    if features is None:
        features = _candidate_frame_features(runs, pools)

    selected: list[dict[str, Any]] = []
    selected_by_clip: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    seen: set[tuple[int, int]] = set()

    def consider(
        row: dict[str, Any],
        pool: str,
        strict: bool = False,
        allow_similar: bool = False,
    ) -> bool:
        run = by_clip[row["clip"]]
        key = (row["clip"], row["frame"])
        if key in seen:
            if strict:
                raise BuildError(f"历史待复核帧与已选源帧重复：clip{key[0]} frame{key[1]}")
            return False
        source_ns = run["_source_ns"][row["frame"]]
        fast = row.get("fast") is True and pool == "far"
        feature = features.get(key)
        require(feature is not None, f"缺少候选帧的 SSIM 图像：clip{key[0]} frame{key[1]}")
        for prior in selected_by_clip[row["clip"]]:
            if strict:
                continue
            if pool == "baseline" and allow_similar and prior["pool"] != "baseline":
                continue
            prior_fast = prior["_fast"]
            required_gap = FAST_GAP_NS if fast and prior_fast else STANDARD_GAP_NS
            if abs(source_ns - prior["source"]["source_ns"]) < required_gap:
                return False
            if not allow_similar and ssim_gray(feature, prior["_feature"]) > ssim_threshold:
                return False
        time_s = (source_ns - run["_source_ns"][0]) / 1_000_000_000
        source = {
            "date": run["date"],
            "aircraft": run["aircraft"],
            "flight_index": run["flight_index"],
            "run_alias": run["run_alias"],
            "run_key": run["run_key"],
            "source_ns": source_ns,
            "time_s": round(time_s, 9),
        }
        selected_row = {
            "clip": row["clip"],
            "frame": row["frame"],
            "pool": pool,
            "reason": REASONS[pool],
            "source": source,
            "_fast": fast,
            "_feature": feature,
        }
        selected.append(selected_row)
        selected_by_clip[row["clip"]].append(selected_row)
        seen.add(key)
        return True

    for pool in SELECTION_POOL_ORDER:
        if pool == "baseline":
            ordered_runs = sorted(runs, key=lambda run: run["clip"])
            quotient, remainder = divmod(quotas[pool], len(ordered_runs))
            candidates_by_clip: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
            for row in pools[pool]:
                candidates_by_clip[row["clip"]].append(row)
            cursors = {run["clip"]: 0 for run in ordered_runs}
            accepted = 0

            def accept_next(run: dict[str, Any]) -> bool:
                clip = run["clip"]
                candidates = candidates_by_clip[clip]
                while cursors[clip] < len(candidates):
                    row = candidates[cursors[clip]]
                    cursors[clip] += 1
                    if consider(row, pool):
                        return True
                return False

            for position, run in enumerate(ordered_runs):
                coverage_target = quotient + (1 if position < remainder else 0)
                required = coverage_target
                run_accepted = 0
                while run_accepted < required:
                    clip = run["clip"]
                    candidates = candidates_by_clip[clip]
                    selected_candidate = False
                    while cursors[clip] < len(candidates):
                        row = candidates[cursors[clip]]
                        cursors[clip] += 1
                        if consider(row, pool, allow_similar=True):
                            selected_candidate = True
                            break
                    if not selected_candidate:
                        break
                    run_accepted += 1
                    accepted += 1
                require(
                    run_accepted == required,
                    f"baseline 覆盖候选不足：clip{run['clip']} 需要补 {required}，仅选出 {run_accepted}。",
                )
            while accepted < quotas[pool]:
                progressed = False
                for run in ordered_runs:
                    if accepted >= quotas[pool]:
                        break
                    if accept_next(run):
                        accepted += 1
                        progressed = True
                require(progressed, f"baseline 候选不足：需要 {quotas[pool]}，仅选出 {accepted}。")
        else:
            candidates = pools[pool] if pool == "review54" else _round_robin(pools[pool])
            accepted = 0
            for row in candidates:
                if accepted >= quotas[pool]:
                    break
                if consider(row, pool, strict=pool == "review54"):
                    accepted += 1
        require(accepted == quotas[pool],
                f"{pool} 候选不足：需要 {quotas[pool]}，通过去重、间隔和 SSIM 筛选仅有 {accepted}。")

    selected.sort(key=lambda row: POOL_ORDER.index(row["pool"]))
    counts_by_pool = collections.Counter(row["pool"] for row in selected)
    require(counts_by_pool == {pool: quota for pool, quota in quotas.items() if quota > 0},
            f"最终池计数错误：{dict(counts_by_pool)}，预期 {quotas}。")
    total = sum(quotas.values())
    require(len(selected) == total, f"最终任务数错误：{len(selected)}，预期 {total}。")
    if quotas == DEFAULT_COUNTS:
        require(total == 1200 and len(selected) == 1200, "默认新批次必须恰为 1200 帧。")
    return selected


def _task_identifier(run: dict[str, Any], frame: int) -> str:
    day_month = run["_date_key"][4:]
    return f"fl1200_d{day_month}_a{run['aircraft']:02d}_r{run['flight_index']:02d}_f{frame:06d}"


def _build_tasks(runs: list[dict[str, Any]], selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_clip = {run["clip"]: run for run in runs}
    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for chosen in selected:
        run = by_clip[chosen["clip"]]
        frame = chosen["frame"]
        identifier = _task_identifier(run, frame)
        require(identifier not in seen_ids, f"生成了重复任务 ID：{identifier}")
        seen_ids.add(identifier)
        image = f"frames/flight1200/{identifier}.png"
        task = {
            "id": identifier,
            "web_task_id": identifier,
            "clip": run["clip"],
            "frame": frame,
            "image": image,
            "width": run["_video_info"]["width"],
            "height": run["_video_info"]["height"],
            "split": run["split"],
            "exposure_us": run["_exposure_us"],
            "exposure_source": run["_exposure_source"],
            "reasons": [chosen["reason"]],
            "source": chosen["source"],
        }
        tasks.append(task)
    return tasks


def _source_rows_for_tasks(
    tasks: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    review_frames: list[dict[str, Any]],
    runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_clip = {run["clip"]: run for run in runs}
    review_by_key = {(row["clip"], row["frame"]): row for row in review_frames}
    rows: list[dict[str, Any]] = []
    for task, chosen in zip(tasks, selected, strict=True):
        row = {
            "task_id": task["id"],
            "clip": task["clip"],
            "frame": task["frame"],
            "pool": chosen["pool"],
            "reason": chosen["reason"],
            "source": task["source"],
            "video_path": str(by_clip[task["clip"]]["_video_path"]),
            "source_time_index_path": str(by_clip[task["clip"]]["_time_path"]),
            "camera_settings_path": str(by_clip[task["clip"]]["_settings_path"]),
            "camera_exposure_config_path": str(by_clip[task["clip"]]["_config_path"]),
            "camera_settings_status": by_clip[task["clip"]]["_settings_status"],
            "exposure_us": task["exposure_us"],
            "exposure_source": task["exposure_source"],
        }
        if chosen["pool"] == "review54":
            review = review_by_key[(task["clip"], task["frame"])]
            row["sample_id"] = review["sample_id"]
            row["source_record_id"] = review["source_record_id"]
            row["log_order"] = review["log_order"]
        rows.append(row)
    return rows


def _file_inventory(root: Path) -> dict[str, str]:
    inventory: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"输出树中不允许符号链接：{path}")
        if path.is_file() and path.name != MANIFEST_NAME:
            inventory[path.relative_to(root).as_posix()] = sha256_file(path)
    return inventory


def _fingerprint(
    run_map_path: Path,
    review54_path: Path,
    runs: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    counts: dict[str, int],
    ssim_threshold: float,
) -> str:
    inputs = {
        "schema_version": 1,
        "run_map_sha256": sha256_file(run_map_path),
        "review54_sha256": sha256_file(review54_path),
        "files": [
            {
                "clip": run["clip"],
                "video_sha256": sha256_file(run["_video_path"]),
                "source_time_index_sha256": sha256_file(run["_time_path"]),
                "camera_settings_sha256": sha256_file(run["_settings_path"]),
                "camera_exposure_config_sha256": sha256_file(run["_config_path"]),
            }
            for run in runs
        ],
        "ranked_candidates_sha256": hashlib.sha256(
            json.dumps(ranked, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest(),
        "counts": counts,
        "ssim_threshold": ssim_threshold,
        "seed": SEED,
    }
    content = json.dumps(inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _safe_output_root(output_root: Path) -> None:
    normalized = os.path.normcase(os.path.abspath(output_root))
    legacy = os.path.normcase(os.path.abspath(LEGACY_OUTPUT))
    legacy_parent = os.path.normcase(os.path.abspath(LEGACY_OUTPUT.parent))
    require(normalized != legacy_parent
            and normalized != legacy
            and not normalized.startswith(legacy + os.sep),
            "输出目录不得指向旧 tasks_pack 或会覆盖其目录的位置。")


def _verify_existing(output_root: Path, fingerprint: str) -> dict[str, Any]:
    marker = output_root / MANIFEST_NAME
    require(output_root.is_dir() and not output_root.is_symlink(),
            f"输出根已存在但不是普通目录，拒绝覆盖：{output_root}")
    require(marker.is_file() and not marker.is_symlink(),
            f"输出根已存在且不完整，缺少构建清单，拒绝覆盖：{output_root}")
    data = load_json(marker)
    require(isinstance(data, dict) and data.get("schema_version") == 1,
            f"现有构建清单无效，拒绝覆盖：{marker}")
    require(data.get("input_fingerprint") == fingerprint,
            f"输出根已存在，但冻结输入或参数不同，拒绝覆盖：{output_root}")
    expected = data.get("artifacts")
    require(isinstance(expected, dict) and expected, f"现有构建清单缺少产物哈希，拒绝覆盖：{marker}")
    actual = _file_inventory(output_root)
    require(actual == expected, f"输出根产物缺失、被改动或含额外文件，拒绝覆盖：{output_root}")
    require((output_root / "work/project.json").is_file()
            and (output_root / "work/tasks.json").is_file()
            and (output_root / "work/reviews.json").is_file()
            and (output_root / "work/frame_hashes.json").is_file()
            and (output_root / "tasks_pack/manifest.json").is_file()
            and (output_root / "private/task_sources.jsonl").is_file(),
            f"输出根缺少必需产物，拒绝覆盖：{output_root}")
    return {"output_root": str(output_root), "idempotent": True, "task_count": len(load_json(output_root / "work/tasks.json"))}


def _validate_exported_pack(root: Path, tasks: list[dict[str, Any]], counts: dict[str, int]) -> None:
    manifest_path = root / "tasks_pack/manifest.json"
    manifest = load_json(manifest_path)
    exported = manifest.get("tasks") if isinstance(manifest, dict) else None
    require(isinstance(exported, list) and len(exported) == len(tasks),
            "kit.py export-web 导出的任务数与 work/tasks.json 不一致。")
    require(len(tasks) == sum(counts.values()), "tasks.json 总任务数与池计数不一致。")
    if counts == DEFAULT_COUNTS:
        require(len(tasks) == 1200, "正式新批次必须恰为 1200 张。")
    forbidden_keys = {"run_key", "source", "video_path", "source_time_index_path", "camera_settings_path"}
    required_public = {"source_date", "aircraft", "flight_index", "run_alias", "source_ns", "time_s", "exposure_source"}
    for index, (task, public) in enumerate(zip(tasks, exported, strict=True)):
        require(isinstance(public, dict), f"manifest 第 {index + 1} 项不是对象。")
        require(public.get("task_id") == task["web_task_id"], f"manifest 第 {index + 1} 项任务 ID 不匹配。")
        require(public.get("clip") == task["clip"] and public.get("frame_index") == task["frame"],
                f"manifest 第 {index + 1} 项源帧映射不匹配。")
        require(not forbidden_keys.intersection(public), f"manifest 第 {index + 1} 项泄漏私有字段。")
        require(required_public <= set(public), f"manifest 第 {index + 1} 项缺少公开追溯字段。")
        source = task["source"]
        require(public["source_date"] == source["date"]
                and public["aircraft"] == source["aircraft"]
                and public["flight_index"] == source["flight_index"]
                and public["run_alias"] == source["run_alias"]
                and public["source_ns"] == source["source_ns"]
                and public["time_s"] == source["time_s"]
                and public["exposure_source"] == task["exposure_source"],
                f"manifest 第 {index + 1} 项公开追溯字段值不匹配。")


def _write_private_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def build(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    *,
    run_map_path: Path | str = RUN_MAP_PATH,
    review54_path: Path | str = REVIEW54_PATH,
    counts: dict[str, int] | None = None,
    ssim_threshold: float = DEFAULT_SSIM_THRESHOLD,
) -> dict[str, Any]:
    """校验来源并原子生成新批次；已有完整同内容产物时只校验并返回。"""
    quotas = _normalize_counts(counts)
    require(math.isfinite(ssim_threshold) and 0.0 <= ssim_threshold <= 1.0,
            "ssim_threshold 必须处于 [0,1]。")
    requested_output = Path(output_root).expanduser()
    require(not requested_output.is_symlink(), f"输出根不能是符号链接：{requested_output}")
    output = requested_output.resolve()
    _safe_output_root(output)
    run_map_file = Path(run_map_path).expanduser().resolve()
    review_file = Path(review54_path).expanduser().resolve()
    _, runs = _read_run_map(run_map_file)
    review_frames = _read_review54(review_file, runs, quotas["review54"])
    ranked = ranked_candidates(runs)
    fingerprint = _fingerprint(run_map_file, review_file, runs, ranked, quotas, ssim_threshold)

    if output.exists() or output.is_symlink():
        result = _verify_existing(output, fingerprint)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    selected = select_frames(runs, review_frames, ranked, quotas, ssim_threshold)
    tasks = _build_tasks(runs, selected)
    private_rows = _source_rows_for_tasks(tasks, selected, review_frames, runs)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_root: Path | None = None
    try:
        stage_root = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
        work = stage_root / "work"
        work.mkdir()
        videos = []
        for run in runs:
            videos.append({
                "clip": run["clip"],
                "date": run["date"],
                "aircraft": run["aircraft"],
                "flight_index": run["flight_index"],
                "run_alias": run["run_alias"],
                "split": run["split"],
                "path": str(run["_video_path"]),
                "sha256": sha256_file(run["_video_path"]),
                "frame_count": run["_video_info"]["frames"],
                "width": run["_video_info"]["width"],
                "height": run["_video_info"]["height"],
                "fps": run["_video_info"]["fps"],
                "source_time_index_path": str(run["_time_path"]),
                "source_time_index_sha256": sha256_file(run["_time_path"]),
            "camera_settings_path": str(run["_settings_path"]),
            "camera_exposure_config_path": str(run["_config_path"]),
            "camera_settings_status": run["_settings_status"],
            "exposure_us": run["_exposure_us"],
                "exposure_source": run["_exposure_source"],
            })
        write_json(work / "project.json", {
            "schema": 1,
            "batch": "flight_20261204_05_1200",
            "source_metadata": {
                "run_map": str(run_map_file),
                "run_map_sha256": sha256_file(run_map_file),
                "review54": str(review_file),
                "review54_sha256": sha256_file(review_file),
            },
            "selection": {"seed": SEED, "ssim_threshold": ssim_threshold, "pool_counts": quotas},
            "videos": videos,
        })
        write_json(work / "tasks.json", tasks)
        write_json(work / "reviews.json", {})
        write_json(work / "frame_hashes.json", {})

        run_by_clip = {run["clip"]: run for run in runs}
        frame_paths: dict[tuple[int, int], Path] = {}
        for task in tasks:
            frame_paths[(task["clip"], task["frame"])] = work / task["image"]
        for clip in sorted({clip for clip, _ in frame_paths}):
            run = run_by_clip[clip]
            mapping = {
                frame: frame_paths[(clip, frame)]
                for selected_clip, frame in frame_paths
                if selected_clip == clip
            }
            write_png_frames(run["_video_path"], mapping)
        hashes: dict[str, str] = {}
        for task in tasks:
            image_path = work / task["image"]
            require(image_path.is_file(), f"未生成任务 PNG：{task['id']}")
            hashes[task["id"]] = sha256_file(image_path)
        write_json(work / "frame_hashes.json", hashes)
        _write_private_jsonl(stage_root / "private/task_sources.jsonl", private_rows)

        kit = SOURCE / "kit.py"
        command = [sys.executable, str(kit), "export-web", "--work", str(work),
                   "--output", str(stage_root / "tasks_pack")]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            details = getattr(exc, "stderr", None) or str(exc)
            raise BuildError(f"kit.py export-web 失败：{details}") from exc
        _validate_exported_pack(stage_root, tasks, quotas)
        require((stage_root / "tasks_pack/manifest.json").is_file(), "kit.py export-web 未生成 manifest.json。")

        artifacts = _file_inventory(stage_root)
        write_json(stage_root / MANIFEST_NAME, {
            "schema_version": 1,
            "input_fingerprint": fingerprint,
            "task_count": len(tasks),
            "pool_counts": {
                pool: sum(1 for task in selected if task["pool"] == pool)
                for pool in POOL_ORDER
            },
            "artifacts": artifacts,
        })
        require(not output.exists() and not output.is_symlink(), f"输出根在构建期间被创建，拒绝覆盖：{output}")
        stage_root.rename(output)
        stage_root = None
    finally:
        if stage_root is not None:
            shutil.rmtree(stage_root, ignore_errors=True)

    result = {"output_root": str(output), "idempotent": False, "task_count": len(tasks)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _parse_counts(args: argparse.Namespace) -> dict[str, int] | None:
    values = {
        "review54": args.count_review54,
        "far": args.count_far,
        "baseline": args.count_baseline,
        "no_target": args.count_no_target,
    }
    if all(value is None for value in values.values()):
        return None
    return {pool: value for pool, value in values.items() if value is not None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-map", type=Path, default=RUN_MAP_PATH)
    parser.add_argument("--review54", type=Path, default=REVIEW54_PATH)
    parser.add_argument("--ssim-threshold", type=float, default=DEFAULT_SSIM_THRESHOLD)
    parser.add_argument("--count-review54", type=int)
    parser.add_argument("--count-far", type=int)
    parser.add_argument("--count-baseline", type=int)
    parser.add_argument("--count-no-target", type=int)
    args = parser.parse_args(argv)
    try:
        build(
            args.output_root,
            run_map_path=args.run_map,
            review54_path=args.review54,
            counts=_parse_counts(args),
            ssim_threshold=args.ssim_threshold,
        )
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
