"""Audit recorded recognition outputs, crop coverage and continuity on fixed masked clips."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / 'artifacts/masked_replay_20261118'
WINDOWS = ROOT / 'artifacts/masked_continuity_20261118/summary.json'
sys.path.insert(0, str(ROOT))
from tools.full180_v6.analyze import sample


def read(path):
    return json.loads(path.read_bytes())


def entries(archive, name):
    with archive.open(name) as stream:
        yield from map(json.loads, stream)


def longest(flags):
    return max((sum(1 for _ in group) for value, group in groupby(flags) if value), default=0)


def audit(batch):
    lock = read(batch / 'REPLAY_PROTOCOL_LOCK.json')
    baseline = read(BASELINE / 'REPLAY_PROTOCOL_LOCK.json')
    for clip in ('31', '32', '33'):
        name = f'inputs/clip{clip}.mp4'
        if lock['source_sha256'][name]['sha256'] != baseline['source_sha256'][name]['sha256']:
            raise ValueError(f'Masked source video differs: {name}')
    label_file = batch / 'HUMAN_LABELS.json'
    if sha256(label_file.read_bytes()).hexdigest() != baseline['selected_labels_sha256']:
        raise ValueError('Human reference labels differ')
    reviews = read(label_file)
    labels = {(r['clip'], r['frame']): r for r in reviews}
    if len(labels) != len(reviews) or any(r['origin'] != 'human_browser_ui' or
                                         r['status'] != 'approved' for r in reviews):
        raise ValueError('Expected unique human-approved samples')

    archive_path = batch / 'RAW_RESULTS.zip'
    digest = sha256(archive_path.read_bytes()).hexdigest()
    if digest != read(batch / 'REPRODUCTION.json')['archive_sha256']:
        raise ValueError('Raw archive does not match its manifest')
    review = read(WINDOWS)
    inspected = read(ROOT / 'artifacts/clip31_32_36_inspection_20261118/INSPECTION.json')
    audited_baseline = digest == inspected['raw_archive_sha256']
    failures = defaultdict(Counter)
    reuse = {}
    windows = []
    decisions = defaultdict(dict)
    with ZipFile(archive_path) as archive:
        for clip in (31, 32, 33):
            source = f'results/full_clip{clip}/'
            models = {}
            for model in entries(archive, source + 'models.jsonl'):
                seq = model['source_sequence']
                if seq in models:
                    raise ValueError('Duplicate model source sequence')
                models[seq] = model
            counters = Counter()
            final_states = []
            shared_crops = []
            for index, row in enumerate(entries(archive, source + 'measurements.jsonl')):
                seq = index + 1
                target = row['target']
                if row['sequence'] != seq or target['source_sequence'] != seq or target['source_pts_raw'] != index * 500:
                    raise ValueError(f'Source frame mismatch at {clip}/{index}')
                model = models.pop(seq, None)
                if row['model_submitted'] != (model is not None):
                    raise ValueError('Expected synchronous replay with one result per submitted frame')
                if model is not None:
                    if model['source_us'] != row['source_us'] or model['source_pts_raw'] != target['source_pts_raw']:
                        raise ValueError('Model source mismatch')
                    same = row['roi'] == model['roi']
                    counters['submitted'] += 1
                    counters['identical_regions'] += same
                    counters['identical_reused'] += same and row['model_crop_reused']
                    counters['reused_with_different_regions'] += not same and row['model_crop_reused']
                final_states.append(bool(target['valid']))
                shared_crops.append(bool(model is not None and row['model_crop_reused']))
                label = labels.get((clip, index))
                if label is None:
                    continue
                green = target['green']
                result = sample(label, dict(valid=target['valid'], x=green['center_x'], y=green['center_y']))
                decisions[clip][index] = result
                group = failures[label['exposure_us']]
                if not result['positive']:
                    group['human_negative'] += 1
                    group['negative_final_output'] += result['valid']
                    continue
                group['human_positive'] += 1
                if result['hit']:
                    group['final_hit'] += 1
                elif model is None:
                    group['no_current_model'] += 1
                else:
                    x, y, w, h = model['roi']
                    inside = any(x <= t['center'][0] < x + w and y <= t['center'][1] < y + h
                                 for t in label['targets'])
                    if not inside:
                        group['miss_crop_excludes_centers'] += 1
                    elif sample(label, model)['hit']:
                        group['miss_after_correct_model'] += 1
                    else:
                        group['miss_center_inside_model_unsuccessful'] += 1
            if models or len(final_states) != lock['frames'][str(clip)]:
                raise ValueError('Incomplete synchronous source')
            reuse[clip] = dict(counters)
            for window in review['windows']:
                if window['clip'] != clip:
                    continue
                start = window['start_s'] * 180
                stop = start + review['window_frames']
                states = final_states[start:stop]
                if len(states) != review['window_frames']:
                    raise ValueError('Incomplete fixed window')
                # Unknown visibility is deliberately neither a hit nor a miss.
                misses = []
                off_reference = []
                reviewed_wrong_object = 0
                for i in range(start, stop):
                    result = decisions[clip].get(i)
                    misses.append(None if result is None else result['positive'] and not result['hit'])
                    if not states[i-start]:
                        off_reference.append(False)
                    else:
                        off_reference.append(None if result is None else not result['hit'])
                    if result:
                        reviewed_wrong_object += result['positive'] and result['valid'] and not result['hit']
                lower = longest(v is True for v in misses)
                upper = longest(v is not False for v in misses)
                item = dict(clip=clip, start_s=window['start_s'], kind=window['kind'],
                            frames=len(states), approved_frames=sum(v is not None for v in misses),
                            shared_crop_frames=sum(shared_crops[start:stop]),
                            output_frames=sum(states), longest_no_output_frames=longest(not v for v in states),
                            longest_visible_without_correct_human_bounds_frames=[lower, upper],
                            longest_emitted_off_reference_human_bounds_frames=[
                                longest(v is True for v in off_reference),
                                longest(v is not False for v in off_reference)],
                            approved_positive_wrong_location_frames=reviewed_wrong_object)
                # A visual verdict about an old output must never score a new output.
                if window['kind'] == 'reported' and audited_baseline:
                    visual = review['difficult_visual_check']
                    if not (visual['target_visibly_present_across_interval'] and
                            visual['source_frames_inspected'] == len(states) and
                            visual['final_output_frames_inspected'] == sum(states) and
                            visual['visually_correct_lamp_outputs'] == 0):
                        raise ValueError('Visual evidence and source do not match')
                    item['visual_review_only'] = dict(longest_visible_without_correct_frames=len(states),
                        wrong_object_frames=sum(states), longest_wrong_object_frames=longest(states),
                        wrong_object_runs=sum(value for value, _ in groupby(states)))
                windows.append(item)
    if sum(map(len, decisions.values())) != len(labels):
        raise ValueError('Some approved frames were missing')
    return dict(source_archive_sha256=digest, fps=180, reviewed_frames=len(labels),
                formal_outcomes_by_exposure=dict(failures), rgb_crop_reuse=reuse, windows=windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=BASELINE)
    print(json.dumps(audit(parser.parse_args().batch), indent=2))
