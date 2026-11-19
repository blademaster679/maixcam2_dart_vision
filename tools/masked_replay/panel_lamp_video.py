"""Measure a fixed panel indicator in recorded video using its lamp-off reference.

Supply the slot in original image coordinates (left, top, right, bottom).
The slot midpoint must lie inside the indicator. Each JSON line contains the
zero-based frame index and any measured lamp face in half-open pixel coordinates.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


class PanelLamp:
    def __init__(self, off_image, slot, min_rise):
        height, width = off_image.shape[:2]
        left, top, right, bottom = slot
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("The panel slot must fit inside the lamp-off image")
        if not 1 <= min_rise <= 255:
            raise ValueError("Minimum channel increase must be between 1 and 255")
        self.slot = slot
        self.shape = off_image.shape
        self.reference = off_image[top:bottom, left:right].astype(np.int16)
        self.min_rise = min_rise

    def measure(self, frame):
        if frame.shape != self.shape:
            raise ValueError("Video and lamp-off image must have identical dimensions")
        left, top, right, bottom = self.slot
        slot_image = frame[top:bottom, left:right]
        rise = slot_image.astype(np.int16) - self.reference
        blue, green, red = cv2.split(rise)
        lit = (green >= self.min_rise).astype(np.uint8)
        cx, cy = (right - left) // 2, (bottom - top) // 2
        if not lit[cy, cx]:
            return []

        # Only measure the lamp at the calibrated panel position. The green
        # channel also rises in a white core, so include it in the footprint.
        count, lit, _, rect = cv2.floodFill(lit, None, (cx, cy), 2)
        footprint = lit == 2
        green_rise = green - np.maximum(blue, red)
        green_pixels = np.count_nonzero(footprint & (green_rise >= self.min_rise))
        if count < 4 or green_pixels * 2 < count:
            return []

        x, y, width, height = rect
        x += left
        y += top
        return [{"center": [x + (width - 1) / 2, y + (height - 1) / 2],
                 "bbox": [x, y, x + width, y + height]}]


def read_video(video, off_image, slot, min_rise):
    reference = cv2.imread(str(off_image), cv2.IMREAD_COLOR)
    if reference is None:
        raise ValueError(f"Cannot read lamp-off image {off_image}")
    lamp = PanelLamp(reference, slot, min_rise)
    stream = cv2.VideoCapture(str(video))
    try:
        if not stream.isOpened():
            raise ValueError(f"Cannot open video {video}")
        frame_index = 0
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            yield {"frame": frame_index, "proposals": lamp.measure(frame)}
            frame_index += 1
        if not frame_index:
            raise ValueError(f"No decodable frames in {video}")
    finally:
        stream.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("off_image", type=Path)
    parser.add_argument("--slot", type=int, nargs=4, required=True,
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--min-rise", type=int, default=20,
                        help="Minimum increase relative to lamp-off (8-bit channel levels)")
    args = parser.parse_args()
    for record in read_video(args.video, args.off_image, args.slot, args.min_rise):
        print(json.dumps(record))
