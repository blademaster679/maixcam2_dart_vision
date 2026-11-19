"""Apply audited moving masks directly to decoded YUV; verify every encoded frame.

No RGB conversion or temporal resampling. Decoded samples outside the explicit
even-aligned mask rectangles must be byte-identical to the source samples.
"""
from pathlib import Path
import argparse
import hashlib
import json
import signal
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/competition_mask_sim_20261117'
WIDTH, HEIGHT = 1344, 760
SIZE = WIDTH * HEIGHT * 3 // 2


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def probe(path, frames=False):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0']
    if frames:
        cmd += ['-count_frames']
    cmd += ['-show_entries', 'stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,time_base,nb_frames,nb_read_frames,color_range,color_space',
            '-of', 'json', str(path)]
    return json.loads(subprocess.check_output(cmd))['streams'][0]


def decode_command(path):
    return ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '2', '-i', str(path),
            '-map', '0:v:0', '-an', '-vsync', '0', '-pix_fmt', 'yuvj420p',
            '-f', 'rawvideo', 'pipe:1']


def read_frame(pipe):
    data = bytearray(SIZE)
    view = memoryview(data)
    read = 0
    while read < SIZE:
        n = pipe.readinto(view[read:])
        if not n:
            if not read:
                return None
            raise RuntimeError(f'Truncated raw frame: {read}/{SIZE}')
        read += n
    return data


def apply_masks(data, regions):
    plane = np.frombuffer(data, np.uint8)
    pixels = WIDTH * HEIGHT
    y = plane[:pixels].reshape(HEIGHT, WIDTH)
    u = plane[pixels:pixels * 5 // 4].reshape(HEIGHT // 2, WIDTH // 2)
    v = plane[pixels * 5 // 4:].reshape(HEIGHT // 2, WIDTH // 2)
    for region in regions:
        x0, y0, x1, y1 = region['box']
        assert all(p % 2 == 0 for p in (x0, y0, x1, y1))
        assert 0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT
        y[y0:y1, x0:x1] = 0  # Full-range black, as in the source stream.
        u[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = 128
        v[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = 128


def main(clip):
    def interrupted(signum, frame):
        raise InterruptedError(f'Export interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    started = time.time()
    source = ROOT / f'artifacts/full180_v6_20261117/inputs/clip{clip}.mp4'
    destination = OUT / f'clip{clip}_competition_masked.mp4'
    if destination.exists():
        raise RuntimeError(f'Refusing to overwrite {destination}')
    mask_path = OUT / f'masks_clip{clip}.jsonl'
    audit_path = OUT / f'MASK_AUDIT_clip{clip}.json'
    audit = json.loads(audit_path.read_text())
    mask_hash, audit_hash = sha(mask_path), sha(audit_path)
    assert audit['approved_target_overlap_count'] == 0
    assert not audit['visual_anchor_not_covered']
    masks = [json.loads(line) for line in mask_path.open()]
    source_hash = sha(source)
    assert source_hash == json.loads((OUT / 'MASK_PROTOCOL.json').read_text())['source_assets'][f'inputs/clip{clip}.mp4']['sha256']
    source_info = probe(source)
    assert source_info['pix_fmt'] == 'yuvj420p' and source_info['color_range'] == 'pc'
    assert source_info['avg_frame_rate'] == '180/1'
    assert int(source_info['nb_frames']) == len(masks) == audit['frames']
    encode_cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo',
                  '-pixel_format', 'yuvj420p', '-video_size', f'{WIDTH}x{HEIGHT}',
                  '-framerate', '180', '-i', 'pipe:0', '-an', '-map_metadata', '-1',
                  '-c:v', 'libx264', '-preset', 'veryfast', '-qp', '0', '-threads', '4',
                  '-pix_fmt', 'yuvj420p', '-color_range', 'pc', '-colorspace', 'bt470bg',
                  '-vsync', '0', '-video_track_timescale', '90000',
                  '-movflags', '+faststart', str(destination)]
    expected_hashes = []
    with (OUT / f'clip{clip}_decode.log').open('w') as dl, (OUT / f'clip{clip}_encode.log').open('w') as el:
        decoder = subprocess.Popen(decode_command(source), stdout=subprocess.PIPE, stderr=dl)
        encoder = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=el)
        try:
            for index, row in enumerate(masks):
                assert row['frame'] == index
                frame = read_frame(decoder.stdout)
                assert frame is not None, index
                apply_masks(frame, row['regions'])
                expected_hashes.append(hashlib.sha256(frame).hexdigest())
                encoder.stdin.write(frame)
                if (index + 1) % 1800 == 0:
                    print(f'clip{clip}: encoded {index + 1}/{len(masks)}', flush=True)
            assert read_frame(decoder.stdout) is None, 'Source has unexpected extra frames'
            encoder.stdin.close()
            assert decoder.wait(timeout=60) == 0
            assert encoder.wait(timeout=300) == 0
        except BaseException:
            decoder.kill()
            encoder.kill()
            decoder.wait()
            encoder.wait()
            raise
    expected_path = OUT / f'clip{clip}_expected_yuv_sha256.json'
    expected_path.write_text(json.dumps(expected_hashes, separators=(',', ':')) + '\n')
    with (OUT / f'clip{clip}_verify_decode.log').open('w') as log:
        decoder = subprocess.Popen(decode_command(destination), stdout=subprocess.PIPE, stderr=log)
        try:
            for index, expected in enumerate(expected_hashes):
                frame = read_frame(decoder.stdout)
                assert frame is not None and hashlib.sha256(frame).hexdigest() == expected, index
                if (index + 1) % 3600 == 0:
                    print(f'clip{clip}: byte-verified {index + 1}/{len(masks)}', flush=True)
            assert read_frame(decoder.stdout) is None
            assert decoder.wait(timeout=60) == 0
        except BaseException:
            decoder.kill()
            decoder.wait()
            raise
    output_info = probe(destination)
    for key in ('width', 'height', 'pix_fmt', 'r_frame_rate', 'avg_frame_rate',
                'time_base', 'nb_frames', 'color_range', 'color_space'):
        assert output_info[key] == source_info[key], (key, source_info[key], output_info[key])
    # Source file and mask coordinates are frozen for the complete operation.
    assert sha(source) == source_hash
    assert sha(mask_path) == mask_hash and sha(audit_path) == audit_hash
    record = {'clip': clip, 'source': str(source.relative_to(ROOT)), 'source_sha256': source_hash,
              'output': destination.name, 'output_sha256': sha(destination),
              'output_bytes': destination.stat().st_size, 'mask_sha256': sha(mask_path),
              'audit_sha256': sha(audit_path), 'expected_frame_hashes_sha256': sha(expected_path),
              'source_metadata': source_info, 'output_metadata': output_info,
              'frames_encoded_and_byte_verified': len(masks),
              'all_decoded_yuv_samples_equal_expected_mask_edit': True,
              'all_yuv_samples_outside_masks_unchanged': True,
              'all_mask_samples_are_full_range_black': True,
              'original_source_sha256_unchanged': True,
              'encode_command': encode_cmd, 'decode_command': decode_command(source),
              'ffmpeg_version': subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0],
              'elapsed_seconds': round(time.time() - started, 3),
              'scope': 'Synthetic video edit; not real competition footage, not new target labels; no detector code changed.'}
    (OUT / f'VIDEO_VALIDATION_clip{clip}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'PASS clip{clip}: {len(masks)} frames, {destination.stat().st_size} bytes, outside-mask YUV unchanged.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('clip', type=int, choices=(31, 32, 33))
    main(parser.parse_args().clip)
