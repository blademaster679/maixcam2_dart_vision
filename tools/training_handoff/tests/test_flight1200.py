"""Flight1200 builder tests use synthetic metadata and frames only."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_flight1200 as flight1200
import kit


SMALL_COUNTS = {"review54": 2, "far": 4, "baseline": 2, "no_target": 1}


def _image(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (24, 32, 3), dtype=np.uint8)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


class Flight1200BuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="flight1200 synthetic ")
        self.root = Path(self.temporary.name)
        self.input_root = self.root / "synthetic input"
        self.input_root.mkdir()
        root_patch = patch.object(flight1200, "PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        probe_patch = patch.object(
            flight1200, "probe_video", return_value={"frames": 12, "width": 1344, "height": 760, "fps": 2.0}
        )
        probe_patch.start()
        self.addCleanup(probe_patch.stop)
        self.runs = []
        run_specs = []
        for flight_index in range(1, 9):
            split = "validation" if flight_index == 4 else "test" if flight_index == 8 else "train"
            run_specs.append(
                (len(run_specs) + 38, "2026-12-04", 2, flight_index, split)
            )
        for flight_index in range(1, 31):
            aircraft = 2 if flight_index in {2, 9, 12} else 1
            split = "validation" if flight_index in {2, 10, 21} else "test" if flight_index in {12, 15, 25} else "train"
            run_specs.append(
                (len(run_specs) + 38, "2026-12-05", aircraft, flight_index, split)
            )
        for clip, date, aircraft, flight_index, split in run_specs:
            alias = f"{date.replace('-', '')}-{flight_index:02d}"
            video = self.input_root / f"run{clip}.mp4"
            video.write_bytes(b"SYNTHETIC VIDEO PLACEHOLDER; decoder is patched")
            time_index = self.input_root / f"run{clip}_source_ns.txt"
            time_index.write_text(
                "".join(f"{1_000_000_000 + frame * 500_000_000}\n" for frame in range(12)),
                encoding="utf-8",
            )
            camera_settings_path = self.input_root / f"run{clip}_camera_settings.json"
            exposure_us = 2500 if clip == 38 else 996
            camera_settings_path.write_text(
                json.dumps(
                    {
                        "requested_shutter_us": exposure_us,
                        "manual_shutter_us": exposure_us,
                        "requested_conversion_gain": "lcg",
                        "sensor_conversion_gain": "lcg",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            config_path = self.input_root / f"run{clip}_green_guidance.conf"
            config_path.write_text(f"camera.exposure_us={exposure_us}\n", encoding="utf-8")
            (self.input_root / "targets.jsonl").write_text("", encoding="utf-8")
            self.runs.append(
                {
                    "clip": clip,
                    "date": date,
                    "aircraft": aircraft,
                    "flight_index": flight_index,
                    "run_alias": alias,
                    "run_key": f"synthetic-run-{clip}",
                    "release": f"synthetic-release-{date}",
                    "run": f"synthetic-run-name-{clip}",
                    "video_path": video.name,
                    "source_time_index_path": time_index.name,
                    "source_time_index_zero_based": True,
                    "source_time_index_count": 12,
                    "camera_settings_path": camera_settings_path.name,
                    "camera_settings_status": "captured_json",
                    "camera_settings_json_pointers": {
                        "requested_shutter_us": "/requested_shutter_us",
                        "manual_shutter_us": "/manual_shutter_us",
                        "requested_conversion_gain": "/requested_conversion_gain",
                        "sensor_conversion_gain": "/sensor_conversion_gain",
                    },
                    "camera_exposure_config_path": config_path.name,
                    "camera_exposure_config_key": "camera.exposure_us",
                    "split": split,
                    "launch_evidence": [{"fixture": "synthetic"}],
                    "historical_record_ids": [f"synthetic-source-{clip}"] if clip in {38, 41} else [],
                }
            )
        self.run_map_path = self.input_root / "run_map.json"
        self.run_map_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "paths_relative_to": self.input_root.name,
                    "selection_scope": "synthetic fixture only",
                    "flight_index_order": "synthetic fixed order",
                    "source_time_index_position_definition": "zero-based line index in source_time_index_path; source_ns is the value at that line.",
                    "camera_settings_scope": "run-level synthetic settings, not per-frame truth",
                    "split_counts": {"train": 30, "validation": 4, "test": 4},
                    "runs": self.runs,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.review_frames = [
            {
                "pool": "historical_pending_review",
                "log_order": 1,
                "priority": 0.0,
                "sample_id": "synthetic-source-38_f000000",
                "source_record_id": "synthetic-source-38",
                "clip": 38,
                "run_alias": "20261204-01",
                "run_key": "synthetic-run-38",
                "frame": 0,
                "split": "train",
                "source_time_index_position": 0,
                "source_ns": 1_000_000_000,
            },
            {
                "pool": "historical_pending_review",
                "log_order": 2,
                "priority": 0.0,
                "sample_id": "synthetic-source-41_f000000",
                "source_record_id": "synthetic-source-41",
                "clip": 41,
                "run_alias": "20261204-04",
                "run_key": "synthetic-run-41",
                "frame": 0,
                "split": "validation",
                "source_time_index_position": 0,
                "source_ns": 1_000_000_000,
            },
        ]
        self.review54_path = self.input_root / "review54.json"
        self.review54_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "ordering": "synthetic fixture order",
                    "frame_index_origin": 0,
                    "source_time_index_position_definition": "zero-based line index in the run source_time_index_path.",
                    "frames": self.review_frames,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def synthetic_decode(self, video_path: str | Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
        clip = int(Path(video_path).stem.removeprefix("run"))
        return {frame: _image(clip * 1000 + frame) for frame in frame_indices}

    def synthetic_write_png_frames(self, video_path: str | Path, frame_to_path: dict[int, Path]) -> None:
        images = self.synthetic_decode(video_path, list(frame_to_path))
        for frame, destination in frame_to_path.items():
            image = cv2.resize(images[frame], (1344, 760), interpolation=cv2.INTER_NEAREST)
            kit.write_image(destination, image)

    def build_fixture(self, output_root: Path, ranked: list[dict]) -> None:
        with (
            patch.object(flight1200, "ranked_candidates", return_value=ranked),
            patch.object(flight1200, "decode_frames", side_effect=self.synthetic_decode),
            patch.object(flight1200, "write_png_frames", side_effect=self.synthetic_write_png_frames),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            flight1200.build(
                output_root=output_root,
                run_map_path=self.run_map_path,
                review54_path=self.review54_path,
                counts=SMALL_COUNTS,
                ssim_threshold=0.995,
            )

    def candidates(self) -> list[dict]:
        # Extra fields model private detector output and must not reach public tasks.
        private = {
            "machine_score": 0.91,
            "machine_bbox": [4, 5, 10, 12],
            "apparent_size": 3.2,
            "estimated_distance_m": 7.5,
            "machine_result_marker": "SYNTHETIC_MACHINE_ONLY",
        }
        rows = [
            {"clip": 38, "frame": 1, "pool": "far", "sort_order": 1, "fast": True},
            {"clip": 38, "frame": 3, "pool": "far", "sort_order": 2, "fast": True},
            {"clip": 39, "frame": 1, "pool": "far", "sort_order": 3, "fast": True},
            {"clip": 39, "frame": 3, "pool": "far", "sort_order": 4, "fast": True},
            {"clip": 41, "frame": 1, "pool": "far", "sort_order": 5, "fast": True},
            {"clip": 41, "frame": 3, "pool": "far", "sort_order": 6, "fast": True},
            {"clip": 38, "frame": 7, "pool": "no_target", "sort_order": 1, "fast": False},
        ]
        for row in rows:
            row.update(private)
        return rows

    def test_small_build_keeps_priority_ids_run_splits_and_public_metadata(self) -> None:
        output_root = self.root / "flight_20261204_05_1200"
        self.build_fixture(output_root, self.candidates())

        work = output_root / "work"
        tasks = json.loads((work / "tasks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tasks), sum(SMALL_COUNTS.values()))
        ids = [task["id"] for task in tasks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(task_id.startswith("fl1200_") for task_id in ids))
        web_ids = [task["web_task_id"] for task in tasks]
        self.assertEqual(len(web_ids), len(set(web_ids)))
        self.assertTrue(all(task_id.startswith("fl1200_") for task_id in web_ids))
        self.assertEqual(
            [(task["source"]["run_key"], task["frame"]) for task in tasks[:2]],
            [("synthetic-run-38", 0), ("synthetic-run-41", 0)],
        )

        splits_by_run: dict[str, set[str]] = {}
        for task in tasks:
            source = task["source"]
            splits_by_run.setdefault(source["run_key"], set()).add(task["split"])
            run = self.runs[task["clip"] - 38]
            self.assertTrue(task["exposure_source"])
            self.assertIn("manual_shutter_us", task["exposure_source"])
            self.assertEqual(
                task["exposure_us"],
                2500 if run["clip"] == 38 else 996,
            )
            self.assertEqual(
                source["source_ns"],
                1_000_000_000 + task["frame"] * 500_000_000,
            )
        self.assertEqual(splits_by_run["synthetic-run-38"], {"train"})
        self.assertEqual(splits_by_run["synthetic-run-41"], {"val"})
        self.assertEqual(
            {reason: sum(task["reasons"] == [reason] for task in tasks) for reason in flight1200.REASONS.values()},
            {flight1200.REASONS[pool]: count for pool, count in SMALL_COUNTS.items()},
        )

        self.assertEqual(json.loads((work / "reviews.json").read_text(encoding="utf-8")), {})
        self.assertEqual(len(list((work / "frames").rglob("*.png"))), len(tasks))
        for task in tasks:
            self.assertEqual(kit.read_image(work / task["image"]).shape[:2], (760, 1344))
        self.assertEqual(len((output_root / "private" / "task_sources.jsonl").read_text(encoding="utf-8").splitlines()), len(tasks))

        manifest_path = output_root / "tasks_pack" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        allowed_public_fields = {
            "task_id", "clip", "frame_index", "image", "width", "height", "exposure_us", "reason",
            "source_date", "aircraft", "flight_index", "run_alias", "source_ns", "time_s", "exposure_source",
        }
        public_rows = manifest["tasks"]
        self.assertEqual(len(public_rows), len(tasks))
        self.assertTrue(all(set(row) <= allowed_public_fields for row in public_rows))
        self.assertTrue(all(row["task_id"].startswith("fl1200_") for row in public_rows))
        public_by_id = {row["task_id"]: row for row in public_rows}
        for task in tasks:
            public = public_by_id[task["web_task_id"]]
            self.assertEqual(public["source_ns"], task["source"]["source_ns"])
            self.assertEqual(public["exposure_source"], task["exposure_source"])
        public_text = json.dumps(manifest, ensure_ascii=False)
        internal_text = json.dumps(tasks, ensure_ascii=False)
        for text in (public_text, internal_text):
            self.assertNotIn(str(self.input_root.resolve()), text)
            for private_value in (
                "SYNTHETIC_MACHINE_ONLY", "machine_score", "machine_bbox", "apparent_size",
                "estimated_distance_m", "confidence",
            ):
                self.assertNotIn(private_value, text)

    def test_selection_uses_priority_spacing_and_ssim_on_synthetic_frames(self) -> None:
        time_values = [
            1_000_000_000,
            1_250_000_000,
            1_490_000_000,
            1_500_000_000,
            1_990_000_000,
            2_000_000_000,
            2_250_000_000,
            2_500_000_000,
            2_750_000_000,
            3_250_000_000,
            3_500_000_000,
            3_750_000_000,
        ]
        run = dict(self.runs[0])
        time_index = self.input_root / run["source_time_index_path"]
        time_index.write_text("".join(f"{value}\n" for value in time_values), encoding="utf-8")
        run["source_time_index_path"] = str(time_index)
        review_run = dict(self.runs[3])
        review_run["source_time_index_path"] = str(self.input_root / review_run["source_time_index_path"])
        review = [dict(self.review_frames[1])]
        ranked = [
            {"clip": 38, "frame": 0, "pool": "far", "sort_order": 0, "fast": True},
            {"clip": 38, "frame": 1, "pool": "far", "sort_order": 1, "fast": True},
            {"clip": 38, "frame": 2, "pool": "far", "sort_order": 2, "fast": True},
            {"clip": 38, "frame": 3, "pool": "far", "sort_order": 3, "fast": True},
            {"clip": 38, "frame": 4, "pool": "no_target", "sort_order": 1, "fast": False},
            {"clip": 38, "frame": 5, "pool": "no_target", "sort_order": 2, "fast": False},
            {"clip": 38, "frame": 7, "pool": "no_target", "sort_order": 3, "fast": False},
            {"clip": 38, "frame": 8, "pool": "no_target", "sort_order": 4, "fast": False},
        ]
        features = {
            (38, frame): np.random.default_rng(5000 + frame).integers(0, 256, (24, 32), dtype=np.uint8)
            for frame in range(len(time_values))
        }
        features[(38, 7)] = features[(38, 5)].copy()
        features[(41, 0)] = np.random.default_rng(6000).integers(0, 256, (24, 32), dtype=np.uint8)

        selected = flight1200.select_frames(
            [run, review_run],
            review,
            ranked,
            counts={"review54": 1, "far": 3, "baseline": 0, "no_target": 2},
            ssim_threshold=0.995,
            features=features,
        )
        self.assertEqual(
            [(row["clip"], row["frame"]) for row in selected],
            [(41, 0), (38, 0), (38, 1), (38, 3), (38, 5), (38, 8)],
        )

    def test_baseline_quota_is_filled_for_each_run(self) -> None:
        runs = [dict(self.runs[0]), dict(self.runs[1])]
        features: dict[tuple[int, int], np.ndarray] = {}
        for run in runs:
            run["source_time_index_path"] = str(self.input_root / run["source_time_index_path"])
            for frame in range(12):
                features[(run["clip"], frame)] = (
                    np.zeros((24, 32), dtype=np.uint8)
                    if run["clip"] == 38
                    else np.random.default_rng(run["clip"] * 100 + frame).integers(
                        0, 256, (24, 32), dtype=np.uint8
                    )
                )

        selected = flight1200.select_frames(
            runs,
            [],
            [],
            counts={"review54": 0, "far": 0, "baseline": 4, "no_target": 0},
            ssim_threshold=0.995,
            features=features,
        )

        self.assertEqual(
            dict(collections.Counter(row["clip"] for row in selected)),
            {38: 2, 39: 2},
        )

    def test_historical_frames_do_not_reduce_per_run_baseline_quota(self) -> None:
        runs = [dict(self.runs[0]), dict(self.runs[1])]
        features: dict[tuple[int, int], np.ndarray] = {}
        for run in runs:
            run["source_time_index_path"] = str(self.input_root / run["source_time_index_path"])
            for frame in range(12):
                features[(run["clip"], frame)] = np.random.default_rng(
                    run["clip"] * 100 + frame
                ).integers(0, 256, (24, 32), dtype=np.uint8)

        selected = flight1200.select_frames(
            runs,
            [{"clip": 38, "frame": 0, "priority": 0, "log_order": 1}],
            [],
            counts={"review54": 1, "far": 0, "baseline": 4, "no_target": 0},
            ssim_threshold=0.995,
            features=features,
        )

        baseline_counts = collections.Counter(
            row["clip"] for row in selected if row["pool"] == "baseline"
        )
        self.assertEqual(dict(baseline_counts), {38: 2, 39: 2})

    def test_historical_review_frames_bypass_spacing_and_ssim_filters(self) -> None:
        run = dict(self.runs[0])
        run["source_time_index_path"] = str(self.input_root / run["source_time_index_path"])
        review = [
            {"clip": 38, "frame": 0, "priority": 0, "log_order": 1},
            {"clip": 38, "frame": 1, "priority": 1, "log_order": 2},
        ]
        feature = np.zeros((24, 32), dtype=np.uint8)

        selected = flight1200.select_frames(
            [run],
            review,
            [],
            counts={"review54": 2, "far": 0, "baseline": 0, "no_target": 0},
            ssim_threshold=0.995,
            features={(38, 0): feature, (38, 1): feature.copy()},
        )

        self.assertEqual(
            [(row["clip"], row["frame"]) for row in selected],
            [(38, 0), (38, 1)],
        )

    def test_candidate_shortage_fails_without_publishing_partial_output(self) -> None:
        output_root = self.root / "insufficient"
        ranked = [{"clip": 38, "frame": 1, "pool": "far", "sort_order": 1, "fast": True}]
        counts = {"review54": 2, "far": 2, "baseline": 0, "no_target": 0}
        with (
            patch.object(flight1200, "ranked_candidates", return_value=ranked),
            patch.object(flight1200, "decode_frames", side_effect=self.synthetic_decode),
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(flight1200, "write_png_frames", side_effect=self.synthetic_write_png_frames),
            self.assertRaisesRegex(flight1200.BuildError, "far 候选不足"),
        ):
            flight1200.build(
                output_root=output_root,
                run_map_path=self.run_map_path,
                review54_path=self.review54_path,
                counts=counts,
                ssim_threshold=0.995,
            )
        self.assertFalse((output_root / "work").exists())
        self.assertFalse((output_root / "tasks_pack").exists())
        self.assertFalse((output_root / "private").exists())

    def test_partial_output_is_refused_without_overwriting_existing_data(self) -> None:
        output_root = self.root / "partial"
        output_root.mkdir()
        sentinel = output_root / "keep.txt"
        sentinel.write_text("leave this partial output untouched", encoding="utf-8")
        before = _tree_hashes(output_root)
        with (
            patch.object(flight1200, "ranked_candidates", return_value=self.candidates()),
            patch.object(flight1200, "decode_frames", side_effect=self.synthetic_decode),
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(flight1200, "write_png_frames", side_effect=self.synthetic_write_png_frames),
            self.assertRaisesRegex(flight1200.BuildError, "输出根已存在且不完整"),
        ):
            flight1200.build(
                output_root=output_root,
                run_map_path=self.run_map_path,
                review54_path=self.review54_path,
                counts=SMALL_COUNTS,
                ssim_threshold=0.995,
            )
        self.assertEqual(_tree_hashes(output_root), before)

    def test_ranked_candidates_expands_context_around_small_lamp_hit(self) -> None:
        targets = self.input_root / "targets.jsonl"
        targets.write_text(
            json.dumps(
                {
                    "source_metadata_valid": True,
                    "source_received_us": 1_250_000,
                    "valid": True,
                    "predicted": False,
                    "apparent_size": 4.0,
                },
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        run = {
            "clip": 38,
            "_source_ns": [1_000_000_000, 1_250_000_000, 1_500_000_000],
            "_settings_path": self.input_root / "camera_settings.json",
        }

        candidates = flight1200.ranked_candidates([run])

        self.assertEqual(
            sorted(row["frame"] for row in candidates if row["pool"] == "far"),
            [0, 1, 2],
        )

    def test_ranked_candidates_ignores_only_truncated_tail(self) -> None:
        targets = self.input_root / "targets.jsonl"
        valid = {
            "source_metadata_valid": True,
            "source_received_us": 1000,
            "valid": True,
            "predicted": False,
            "apparent_size": 4.0,
        }
        targets.write_text(
            json.dumps(valid, separators=(",", ":")) + "\n" + '{"source_received_us":',
            encoding="utf-8",
        )
        run = {
            "clip": 38,
            "_source_ns": [1_000_000],
            "_settings_path": self.input_root / "camera_settings.json",
        }

        with contextlib.redirect_stderr(io.StringIO()):
            candidates = flight1200.ranked_candidates([run])

        self.assertEqual(
            [(row["clip"], row["frame"], row["pool"]) for row in candidates],
            [(38, 0, "far")],
        )

    def test_complete_output_is_idempotent(self) -> None:
        output_root = self.root / "idempotent"
        ranked = self.candidates()
        self.build_fixture(output_root, ranked)
        first = _tree_hashes(output_root)
        first_ids = [row["id"] for row in json.loads((output_root / "work" / "tasks.json").read_text(encoding="utf-8"))]
        self.build_fixture(output_root, ranked)
        second = _tree_hashes(output_root)
        second_ids = [row["id"] for row in json.loads((output_root / "work" / "tasks.json").read_text(encoding="utf-8"))]
        self.assertEqual(second, first)
        self.assertEqual(second_ids, first_ids)


if __name__ == "__main__":
    unittest.main()
