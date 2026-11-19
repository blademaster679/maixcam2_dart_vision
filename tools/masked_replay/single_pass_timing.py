"""Score one-pass board trials using the actual feed clock and frozen human labels."""
import argparse
from bisect import bisect_left
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.full180_v6.analyze import q, sample


def distribution(values):
    return {'n': len(values), 'p50_ms': q(values, .5), 'p95_ms': q(values, .95)}


def trial(archive, job, labels):
    name = job['name']
    def data(filename):
        return archive.read(f'{name}/{filename}')
    def csv_rows(filename):
        return list(csv.DictReader(io.StringIO(data(filename).decode())))

    replay = json.loads(data('replay.json'))
    business = json.loads(data('business.json'))
    feed = [{k: int(v) for k, v in row.items()} for row in csv_rows('feed.csv')]
    vision = csv_rows('vision.csv')
    targets = list(map(json.loads, data('targets.jsonl').splitlines()))
    first = job['start'] * 180
    if (replay['failed'] or business['failed'] or not replay['npu_included'] or
        replay['feed_hz'] != 180 or replay['cache_frames'] != 90 or replay['requested_seconds'] != .5 or
        replay['source_first_frame'] != first or replay['source_last_frame'] != first + 89 or
        replay['planned_ticks'] != 90 or replay['source_loops'] != 1 or
        len(feed) != replay['submitted_frames'] or len(vision) != business['vision_frames']):
        raise ValueError(f'Incomplete or incompatible trial: {name}')
    by_sequence = {f['sequence']: f for f in feed}
    if (len(by_sequence) != len(feed) or any(f['source_loop'] or f['source_frame'] != first + f['sequence'] - 1
                                              or f['source_pts_raw'] != f['source_frame'] * 500 for f in feed)):
        raise ValueError(f'Unexpected source mapping: {name}')
    if any(b['received_us'] <= a['received_us'] or b['sequence'] <= a['sequence'] for a,b in zip(feed, feed[1:])):
        raise ValueError(f'Non-monotonic feed: {name}')

    vision_age = []
    for row in vision:
        received = by_sequence[int(row['sequence'])]['received_us']
        finished = int(row['finished_us'])
        if not received == int(row['received_us']) <= int(row['started_us']) <= finished:
            raise ValueError(f'Invalid vision timestamps: {name}')
        vision_age.append((finished - received) / 1000)

    start = replay['feed_started_us']
    stop = start + round(replay['requested_seconds'] * 1_000_000)
    targets = [t for t in targets if start <= t['timestamp_us'] < stop]
    clocks = [t['timestamp_us'] for t in targets]
    if clocks != sorted(clocks):
        raise ValueError(f'Non-monotonic output clock: {name}')
    first_status = {}
    first_valid_measurement = {}
    for t in targets:
        if not t['source_metadata_valid']:
            continue
        seq = t['source_sequence']
        received = by_sequence[seq]['received_us']
        if t['source_received_us'] != received or t['timestamp_us'] < received:
            raise ValueError(f'Invalid output timestamps: {name}')
        first_status.setdefault(seq, (t['timestamp_us'] - received) / 1000)
        if t['valid']:
            mseq = t['position_source_sequence']
            measured = by_sequence[mseq]['received_us']
            if measured != t['position_source_received_us'] or measured > t['timestamp_us']:
                raise ValueError(f'Invalid observation origin: {name}')
            first_valid_measurement.setdefault(mseq, (t['timestamp_us'] - measured) / 1000)

    samples = []
    for i, f in enumerate(feed):
        frame = f['source_frame']
        label = labels.get((job['clip'], frame))
        if label is None:
            continue
        # Compare the last published status while this input was the latest
        # on the feed. A frame without a status remains a no-output interval.
        end = feed[i+1]['received_us'] if i+1 < len(feed) else stop
        lo, hi = bisect_left(clocks, f['received_us']), bisect_left(clocks, end)
        t = targets[hi-1] if hi > lo else None
        green = t['green'] if t else {}
        samples.append(sample(label, dict(valid=bool(t and t['valid']),
                                          x=green.get('center_x',0), y=green.get('center_y',0))))
    return dict(clip=job['clip'], start_s=job['start'], submitted=len(feed), processed=len(vision),
                reviewed_positive=sum(s['positive'] for s in samples), reviewed_hits=sum(s['hit'] for s in samples),
                reviewed_frames=[s['id'] for s in samples],
                skipped_at_feed=90-len(feed), first_status_ms=distribution(list(first_status.values())),
                first_valid_observation_ms=distribution(list(first_valid_measurement.values())),
                vision_finished_ms=distribution(vision_age))


def analyze(path):
    batch = ROOT / 'artifacts/masked_replay_20261118'
    raw_labels = (batch/'HUMAN_LABELS.json').read_bytes()
    lock = json.loads((batch/'REPLAY_PROTOCOL_LOCK.json').read_bytes())
    if hashlib.sha256(raw_labels).hexdigest() != lock['selected_labels_sha256']:
        raise ValueError('Unexpected human labels')
    labels = {(r['clip'],r['frame']): r for r in json.loads(raw_labels)}
    inputs = json.loads((batch/'INPUTS.json').read_bytes())
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        for name in ('optimized_replay', 'inputs/clip31.mp4', 'inputs/clip33.mp4',
                     'models/dart_target_pose.mud', 'models/dart_target_pose_vnpu.axmodel'):
            if manifest['hashes'][name] != inputs[name]['sha256']:
                raise ValueError('Unexpected benchmark input: ' + name)
        if manifest['hashes']['optimized.conf'] != hashlib.sha256((batch/'optimized.conf').read_bytes()).hexdigest():
            raise ValueError('Unexpected recognition configuration')
        jobs = {j['name']: trial(archive, j, labels) for j in manifest['jobs']}
        if not jobs or len(jobs) != len(manifest['jobs']):
            raise ValueError('Missing trials or duplicate names')
    return dict(host=manifest['host'], jobs=jobs, warmup_frames=0, window_seconds=.5,
                latency_origin='frame submitted to the in-memory feed',
                latency_endpoint='first logged output timestamp during timed feed; status includes invalid',
                service_snapshots_equal=manifest['services_before']==manifest['services_after'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(json.dumps(analyze(parser.parse_args().archive), indent=2))
