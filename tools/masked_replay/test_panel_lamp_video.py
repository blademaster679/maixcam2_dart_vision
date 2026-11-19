import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


TOOL = Path(__file__).with_name("panel_lamp_video.py")


class PanelVideoTest(unittest.TestCase):
    def test_recorded_panel(self):
        slot = [37, 19, 107, 75]
        # The calibration is deliberately wider than every illuminated face.
        off = np.full((96, 144, 3), 26, dtype=np.uint8)
        cv2.rectangle(off, (40, 24), (51, 30), (25, 180, 20), -1)
        examples = []

        def add_lamp(axes, color, expected, white_core=False):
            image = off.copy()
            cv2.ellipse(image, (71, 46), axes, 0, 0, 360, color, -1)
            if white_core:
                cv2.circle(image, (71, 46), 5, (255, 255, 255), -1)
            examples.append((image, expected))

        examples.append((off, None))
        add_lamp((20, 13), (30, 220, 32), [51, 33, 92, 60])
        add_lamp((8, 6), (28, 84, 27), [63, 40, 80, 53])
        add_lamp((16, 10), (32, 254, 38), [55, 36, 88, 57], white_core=True)
        add_lamp((12, 9), (215, 215, 215), None)
        distractor = off.copy()
        cv2.circle(distractor, (98, 65), 4, (0, 255, 0), -1)
        examples.append((distractor, None))
        examples.append((off, None))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertTrue(cv2.imwrite(str(path / "off.png"), off))
            video = path / "panel.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 10, (144, 96))
            self.assertTrue(writer.isOpened())
            try:
                for frame, _ in examples:
                    writer.write(frame)
            finally:
                writer.release()
            result = subprocess.run(
                [sys.executable, str(TOOL), str(video), str(path / "off.png"),
                 "--slot", *map(str, slot)], capture_output=True, text=True, check=True)

        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(rows), len(examples))
        for index, ((_, expected), row) in enumerate(zip(examples, rows)):
            with self.subTest(frame=index):
                self.assertEqual(row["frame"], index)
                if expected is None:
                    self.assertEqual(row["proposals"], [])
                else:
                    proposal, = row["proposals"]
                    self.assertEqual(proposal["bbox"], expected)
                    self.assertEqual(proposal["center"], [71, 46])


if __name__ == "__main__":
    unittest.main()
