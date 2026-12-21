#!/usr/bin/env python3
"""Small real-binary end-to-end checks for the offline vision audit CLI."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("vision_audit.py")
DEFAULT_BINARY = ROOT / "build/video-replay/dart_video_replay"
BINARY = Path(os.environ.get("DART_VIDEO_REPLAY_BINARY", DEFAULT_BINARY))


class VisionAuditCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file():
            raise RuntimeError(
                f"dart_video_replay binary not found: {BINARY}; pass --binary or set DART_VIDEO_REPLAY_BINARY"
            )
        cls.temporary = tempfile.TemporaryDirectory(prefix="vision-audit-test-")
        cls.root = Path(cls.temporary.name)
        cls.input_dir = cls.root / "recordings"
        cls.input_dir.mkdir()
        cls.video = cls.input_dir / "sample.avi"
        writer = cv2.VideoWriter(
            str(cls.video), cv2.VideoWriter_fourcc(*"MJPG"), 60, (320, 240)
        )
        if not writer.isOpened():
            raise RuntimeError("cannot create synthetic vision-audit fixture")
        for _ in range(6):
            frame = np.full((240, 320, 3), 10, dtype=np.uint8)
            cv2.circle(frame, (160, 145), 9, (30, 250, 30), -1)
            cv2.rectangle(frame, (138, 95), (141, 115), (30, 30, 250), -1)
            cv2.rectangle(frame, (179, 95), (182, 115), (30, 30, 250), -1)
            writer.write(frame)
        writer.release()

        base_config = (ROOT / "config/green_detector.conf").read_text(encoding="utf-8")
        overrides = """
camera.width=320
camera.height=240
camera.fps=60
calibration.fx=320
calibration.fy=320
calibration.principal_x=160
calibration.principal_y=120
visual_motion.enabled=false
"""
        cls.config = cls.root / "audit-source.conf"
        cls.config.write_text(base_config + overrides, encoding="utf-8")
        cls.selection = cls.root / "selection.json"
        cls.selection.write_text(
            json.dumps({"summary": {"input": str(cls.video), "video": str(cls.video)}}),
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def invoke(self, output_dir):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--input",
                str(self.input_dir),
                "--manifest",
                str(self.selection),
                "--binary",
                str(BINARY.resolve()),
                "--config",
                str(self.config),
                "--output-dir",
                str(output_dir),
                "--frame-step",
                "2",
                "--max-frames",
                "5",
                "--annotated-every",
                "2",
                "--opencv-threads",
                "1",
                "--label",
                "offline-fixture",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )

    def test_directory_and_manifest_inputs_write_auditable_outputs(self):
        output_dir = self.root / "audit"
        result = self.invoke(output_dir)
        self.assertEqual(result.returncode, 0, result.stderr)

        manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["success"])
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(manifest["tool_version"], "1.0.0")
        self.assertEqual(len(manifest["videos"]), 1, "directory and manifest discovery must deduplicate")
        self.assertEqual(manifest["videos"][0]["replay_summary"]["frames"], 3)
        self.assertEqual(len(manifest["input_sha256"]), 1)
        self.assertEqual(manifest["input_sha256"][0]["sha256"], self.sha256(self.video))
        self.assertEqual(manifest["binary_sha256"]["sha256"], self.sha256(BINARY))
        self.assertEqual(manifest["source_config_sha256"]["sha256"], self.sha256(self.config))
        effective = output_dir / "effective_config.conf"
        self.assertEqual(manifest["effective_config_sha256"]["sha256"], self.sha256(effective))
        self.assert_effective_config_changes_only_debug_keys(effective)

        with (output_dir / "frames.csv").open(encoding="utf-8", newline="") as source:
            frame_reader = csv.DictReader(source)
            frame_rows = list(frame_reader)
            self.assertTrue(
                {
                    "video_id",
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
                    "luma_mean",
                    "luma_p95",
                    "luma_max",
                    "green_mean",
                    "saturated_fraction",
                    "rejected_no_seed",
                    "rejected_confirmation",
                    "candidate_count",
                }.issubset(frame_reader.fieldnames)
            )
        self.assertEqual([int(row["frame"]) for row in frame_rows], [0, 2, 4])

        with (output_dir / "candidates.csv").open(encoding="utf-8", newline="") as source:
            candidate_reader = csv.DictReader(source)
            candidate_rows = list(candidate_reader)
            self.assertTrue(
                {
                    "source",
                    "bbox_x",
                    "bbox_y",
                    "width_px",
                    "height_px",
                    "equivalent_diameter_px",
                    "score",
                    "luma_mean",
                    "selected",
                    "inside_capture_cone",
                    "decision_reason",
                }.issubset(candidate_reader.fieldnames)
            )
        self.assertTrue(
            set(row["decision_reason"] for row in candidate_rows).issubset(
                {
                    "accepted_selected",
                    "rejected_capture_cone",
                    "rejected_lower_rank",
                    "not_selected_unattributed",
                }
            )
        )

        jsonl_rows = [
            json.loads(line)
            for line in (output_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(jsonl_rows), 3)
        for row in jsonl_rows:
            self.assertEqual(row["frame"], row["source_frame"])
            self.assertEqual(
                set(row["reject_counts"]),
                {
                    "rejected_no_seed",
                    "rejected_size",
                    "rejected_color_contrast",
                    "rejected_shape_support",
                    "rejected_score",
                    "rejected_capture_cone",
                    "rejected_association",
                    "rejected_confirmation",
                },
            )

        brightness_values = [row["luma_mean"] for row in jsonl_rows if row["luma_mean"]]
        brightness_values.extend(row["luma_mean"] for row in candidate_rows if row["luma_mean"])
        self.assertTrue(brightness_values, "fixture should yield at least one measured ROI")
        self.assertTrue(all(0 <= float(value) <= 255 for value in brightness_values))
        self.assertTrue(
            all(0 <= float(row["saturated_fraction"]) <= 1 for row in jsonl_rows if row["saturated_fraction"])
        )
        self.assertEqual(len(list((output_dir / "annotated").glob("*/frame_*.png"))), 2)

        with (output_dir / "summary.csv").open(encoding="utf-8", newline="") as source:
            summary = list(csv.DictReader(source))
        self.assertEqual(len(summary), 1)
        self.assertEqual(int(summary[0]["processed_frames"]), 3)
        self.assertIn("rejected_capture_cone", summary[0])
        self.assertTrue(list(output_dir.glob("manifest.json")))

        refused = self.invoke(output_dir)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("非空", refused.stderr)
        self.assertEqual(len(list((output_dir / "annotated").glob("*/frame_*.png"))), 2)

    @staticmethod
    def sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def assert_effective_config_changes_only_debug_keys(self, effective):
        source_lines = self.config.read_text(encoding="utf-8").splitlines()
        effective_lines = effective.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(source_lines), len(effective_lines))
        changes = [
            (old, new)
            for old, new in zip(source_lines, effective_lines, strict=True)
            if old != new
        ]
        self.assertEqual(len(changes), 2)
        self.assertIn(("debug.log_candidates=false", "debug.log_candidates=true"), changes)
        self.assertIn(
            ("debug.json_log_every_n_frames=6", "debug.json_log_every_n_frames=1"),
            changes,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(os.environ.get("DART_VIDEO_REPLAY_BINARY", DEFAULT_BINARY)),
    )
    arguments, remaining = parser.parse_known_args()
    BINARY = arguments.binary.resolve()
    unittest.main(argv=[__file__, *remaining])
