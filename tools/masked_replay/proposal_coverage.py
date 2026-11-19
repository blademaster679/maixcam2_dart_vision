"""Score saved proposal points or lamp-face boxes against approved image annotations.

The probe's legacy [x,y] format contains no extent. A box-bearing record uses
{"center": [x,y], "bbox": [left,top,right,bottom]} in source pixels.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


DEFAULT_BATCH = Path(__file__).resolve().parents[2] / "artifacts/masked_replay_20261118"


def box_area(box):
    left, top, right, bottom = box
    if not all(math.isfinite(v) for v in box) or right <= left or bottom <= top:
        raise ValueError(f"Invalid source rectangle {box}")
    return (right - left) * (bottom - top)


def overlap(box, reference):
    area, reference_area = box_area(box), box_area(reference)
    width = max(0, min(box[2], reference[2]) - max(box[0], reference[0]))
    height = max(0, min(box[3], reference[3]) - max(box[1], reference[1]))
    shared = width * height
    return {"reference_fraction": shared / reference_area, "iou": shared / (area + reference_area - shared)}


def score_face(case, target):
    reference = target["bbox"]
    box_area(reference)
    hits = 0
    bounds = []
    for proposal in case["proposals"]:
        point = proposal["center"] if isinstance(proposal, dict) else proposal
        x, y = point
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"Invalid proposal center {point}")
        hits += reference[0] <= x < reference[2] and reference[1] <= y < reference[3]
        if isinstance(proposal, dict) and proposal.get("bbox") is not None:
            bounds.append(overlap(proposal["bbox"], reference))
    actual, = (c["roi"] for c in case["crops"] if c["kind"] == "actual_pipeline_roi")
    x, y, w, h = actual
    return {
        "reference_bbox_xyxy": reference,
        "proposal_count": len(case["proposals"]),
        "proposal_centers_in_reference": hits,
        "proposals_with_bbox": len(bounds),
        "best_proposal_iou": max((v["iou"] for v in bounds), default=None),
        "best_proposal_reference_fraction": max((v["reference_fraction"] for v in bounds), default=None),
        "selected_crop_xywh": actual,
        "selected_crop_reference_fraction": overlap([x, y, x + w, y + h], reference)["reference_fraction"],
    }


def audit(batch):
    diagnostic = json.loads((batch / "diagnostic/RESULTS.json").read_bytes())
    data = (batch / "HUMAN_LABELS.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != diagnostic["labels_sha256"]:
        raise ValueError("Labels differ from those used for the crop probe")
    labels = {r["id"]: r for r in json.loads(data) if r["origin"] == "human_browser_ui" and r["status"] == "approved"}
    rows = []
    for case in diagnostic["cases"]:
        label = labels.get(case["id"])
        if label is None and not case["human_target_supplied_for_diagnosis_only"]:
            continue
        if label is None or case["frame"] != label["frame"]:
            raise ValueError(f"Missing matching approved frame for {case['id']}")
        rows.append({"id": case["id"], "faces": [score_face(case, target) for target in label["targets"]]})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    print(json.dumps(audit(parser.parse_args().batch), indent=2, allow_nan=False))
