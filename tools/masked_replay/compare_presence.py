"""Compare frame-level green presence and previously scored centers on masked replay clips."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'artifacts/masked_replay_20261118'
SCALES = {'native': 1, 'native_reuse': 1, 'quarter_width_height': 4}


def verify(path, digest):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError(f'Input fingerprint differs: {path}')


def green_score(image, scale, planes=None):
    if scale != 1:
        image = cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    if planes is None:
        blue, green, red = cv2.split(image)
        excess = cv2.subtract(green, cv2.max(blue, red))
    else:
        blue, green, red = cv2.split(image, planes)
        cv2.max(blue, red, dst=blue)
        excess = cv2.subtract(green, blue, dst=green)
    # An image histogram contains no pixel positions. Average its greenest
    # 1/16000 of the image area to compare the same fraction at both sizes.
    histogram = cv2.calcHist([excess], [0], None, [256], [0, 256]).ravel()
    count = max(1, round(excess.size / 16000))
    cumulative = np.minimum(np.cumsum(histogram[:0:-1], dtype=np.int64), count)
    return int(cumulative.sum()) / count


def measure_clip(clip, info, frames):
    cv2.setNumThreads(1)
    path = ROOT / info['local']
    verify(path, info['sha256'])
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
    try:
        if not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != info['frames']:
            raise ValueError(f'Cannot open expected video: {path}')
        shape = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        planes = [np.empty(shape, np.uint8) for _ in range(3)]
        samples = []
        next_frame = 0
        for index in sorted(frames):
            if index - next_frame > 180:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError(f'Cannot seek clip {clip} to frame {index}')
                next_frame = index
            while next_frame <= index:
                if not cap.grab():
                    raise EOFError(f'Clip {clip} stopped at frame {next_frame}')
                next_frame += 1
            ok, image = cap.retrieve()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index - 1) > .01:
                raise ValueError(f'Frame mismatch at {clip}/{index}')
            sample = {'clip': clip, 'positive': frames[index], 'scores': {}, 'ms': {}}
            variants = list(SCALES)
            offset = len(samples) % len(variants)
            for name in variants[offset:] + variants[:offset]:
                start = perf_counter_ns()
                buffers = planes if name == 'native_reuse' else None
                sample['scores'][name] = green_score(image, SCALES[name], buffers)
                sample['ms'][name] = (perf_counter_ns() - start) / 1e6
            if sample['scores']['native'] != sample['scores']['native_reuse']:
                raise ValueError(f'Buffer reuse changed the score at {clip}/{index}')
            samples.append(sample)
        return samples
    finally:
        cap.release()


def fit_threshold(samples, name):
    """Maximize training balanced accuracy, breaking ties by fewer false positives."""
    positive = Counter(s['scores'][name] for s in samples if s['positive'])
    negative = Counter(s['scores'][name] for s in samples if not s['positive'])
    if not positive or not negative:
        raise ValueError('Each training fold needs both classes')
    positives, negatives = positive.total(), negative.total()
    hits = false_positives = best = 0
    threshold = 256.0
    for value in sorted(positive.keys() | negative.keys(), reverse=True):
        hits += positive[value]
        false_positives += negative[value]
        objective = hits * negatives - false_positives * positives
        if objective > best:
            best, threshold = objective, value
    return threshold


def compare(images, labels, streams):
    paired = {}
    for name in ('traditional_current', 'model_current_when_scheduled', 'final_gate'):
        rows = streams[name]
        indexed = {(r['clip'], r['frame']): r for r in rows}
        if len(indexed) != len(rows) or not indexed.keys() <= labels.keys():
            raise ValueError(f'Unexpected or duplicate scored frame in {name}')
        if name != 'model_current_when_scheduled' and indexed.keys() != labels.keys():
            raise ValueError(f'Missing scored frame in {name}')
        if any(r['positive'] != labels[key] for key, r in indexed.items()):
            raise ValueError(f'Label does not match {name}')
        paired[name] = indexed

    categories = {(True, True): 'both', (True, False): 'traditional_only',
                  (False, True): 'model_only', (False, False): 'neither'}
    result = {}
    for clip, held_out in sorted(images.items()):
        training = [sample for other, rows in images.items() if other != clip for sample in rows]
        color = {}
        for name in SCALES:
            threshold = fit_threshold(training, name)
            hits = false_positives = 0
            for sample in held_out:
                if sample['scores'][name] >= threshold:
                    if sample['positive']:
                        hits += 1
                    else:
                        false_positives += 1
            times = [s['ms'][name] for s in held_out]
            color[name] = dict(hits=hits, false_positives=false_positives,
                               median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))

        # The existing center scores use the frozen frame-specific tolerance.
        # Report missing model invocations separately from valid negative results.
        overlap = Counter()
        final_in_group = Counter()
        for key, positive in labels.items():
            if key[0] != clip:
                continue
            model = paired['model_current_when_scheduled'].get(key)
            traditional = paired['traditional_current'][key]
            final = paired['final_gate'][key]
            if model is None:
                category = 'model_unscheduled'
            else:
                indicator = 'hit' if positive else 'valid'
                category = categories[traditional[indicator], model[indicator]]
            group = ('positive_' if positive else 'negative_') + category
            overlap[group] += 1
            final_in_group[group] += final['hit'] if positive else final['valid']
        result[clip] = dict(positive=sum(s['positive'] for s in held_out),
                            negative=sum(not s['positive'] for s in held_out),
                            frame_presence=color, center_groups=dict(overlap),
                            final_hits_or_false_positives_in_group=dict(final_in_group))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=BATCH)
    args = parser.parse_args()
    batch = args.batch
    manifest = json.loads((batch / 'FILES_SHA256.json').read_bytes())
    for name in ('INPUTS.json', 'HUMAN_LABELS.json', 'REVIEWED_STREAMS.json'):
        verify(batch / name, manifest[name]['sha256'])
    inputs = json.loads((batch / 'INPUTS.json').read_bytes())
    reviews = json.loads((batch / 'HUMAN_LABELS.json').read_bytes())
    labels = {(r['clip'], r['frame']): bool(r['targets']) for r in reviews}
    if len(labels) != len(reviews) or any(r['origin'] != 'human_browser_ui' or
                                          r['status'] != 'approved' for r in reviews):
        raise ValueError('Expected unique human-approved source frames')
    clips = sorted({clip for clip, _ in labels})
    with ProcessPoolExecutor(max_workers=min(3, len(clips))) as pool:
        jobs = {clip: pool.submit(measure_clip, clip, inputs[f'inputs/clip{clip}.mp4'],
                                  {i: pos for (c, i), pos in labels.items() if c == clip}) for clip in clips}
        images = {clip: job.result() for clip, job in jobs.items()}
    streams = json.loads((batch / 'REVIEWED_STREAMS.json').read_bytes())
    reports = compare(images, labels, streams)
    for clip in clips:
        reports[clip]['exposure_us'] = inputs[f'inputs/clip{clip}.mp4']['exposure_us']
    print(json.dumps({'reviewed_frames': len(labels), 'opencv': cv2.__version__,
                      'protocol': 'Hold out an entire clip for image-level presence. Timings are elapsed '
                                  'milliseconds on decoded BGR, including resize and color scoring. Each '
                                  'clip uses a separate worker. Center groups use frozen board scores.',
                      'clips': reports}, indent=2))


if __name__ == '__main__':
    main()
