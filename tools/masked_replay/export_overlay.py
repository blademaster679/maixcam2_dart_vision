"""Export exact-source overlays from frozen board logs; never run new inference."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TOP, BOTTOM = 112, 100
FONT = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
COLORS = {'final': (75, 250, 90), 'predicted': (240, 100, 245),
          'traditional': (20, 190, 255), 'model': (255, 255, 0),
          'roi': (255, 135, 40), 'prior': (170, 170, 170),
          'human': (255, 255, 255), 'bad': (75, 75, 255)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4194304), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def point(x, y):
    assert math.isfinite(x) and math.isfinite(y)
    return round(x), round(y)


def marker(frame, x, y, color, size=12):
    cv2.drawMarker(frame, point(x, y), color, cv2.MARKER_CROSS, size, 1, cv2.LINE_AA)


def dashed_box(frame, x1, y1, x2, y2, color):
    for x in range(x1, x2, 10):
        for y in (y1, y2):
            cv2.line(frame, (x, y), (min(x + 6, x2), y), color, 2, cv2.LINE_AA)
    for y in range(y1, y2, 10):
        for x in (x1, x2):
            cv2.line(frame, (x, y), (x, min(y + 6, y2)), color, 2, cv2.LINE_AA)


def footer(width):
    canvas = Image.new('RGB', (width, BOTTOM), '#131820')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(FONT), 20)
    def legend(x, y, color, text):
        rgb = tuple(reversed(COLORS[color]))
        draw.rectangle((x, y + 3, x + 16, y + 19), outline=rgb, width=2)
        draw.text((x + 24, y), text, font=font, fill=rgb)
    legend(14, 6, 'final', '最终有效定位框（固定四十像素显示标记）')
    legend(600, 6, 'predicted', '预测输出（紫色虚线）')
    legend(14, 36, 'traditional', '当前传统测量')
    legend(255, 36, 'model', '当前模型中心')
    legend(500, 36, 'roi', '模型输入区域')
    legend(750, 36, 'prior', '跟踪先验预测')
    legend(1000, 36, 'human', '人工审核框')
    draw.text((14, 70), '人工框仅显示在原审核帧；审核结果栏标明被审核的源帧，未插值标签。蓝框不是模型目标边界框。',
              font=ImageFont.truetype(str(FONT), 18), fill='#d0d4dc')
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def review_status(score):
    if not score['positive']:
        return ('FP', COLORS['bad']) if score['valid'] else ('TN', (220, 220, 220))
    if not score['hit']:
        return ('FN', COLORS['bad'])
    if not score['strict']:
        return (f"HIT, error={score['error']:.2f}px (>4px)", (30, 200, 255))
    return (f"HIT, error={score['error']:.2f}px", COLORS['final'])


def draw(frame, row, model, human, score, last_review, clip, exposure, index, count, fps, legend):
    marks = Counter()
    h, w = frame.shape[:2]
    if model:
        x, y, rw, rh = model['roi']
        cv2.rectangle(frame, (x, y), (x + rw - 1, y + rh - 1), COLORS['roi'], 1, cv2.LINE_AA)
        if model['valid']:
            marker(frame, model['x'], model['y'], COLORS['model'], 18)
            cv2.circle(frame, point(model['x'], model['y']), 6, COLORS['model'], 1, cv2.LINE_AA)
            marks['current_model'] += 1
    p = row['prior_prediction']
    if p['valid']:
        marker(frame, p['center_x'], p['center_y'], COLORS['prior'], 8)
        marks['prior_prediction'] += 1
    traditional = row['traditional']
    if traditional['valid']:
        marker(frame, traditional['x'], traditional['y'], COLORS['traditional'], 10)
        cv2.circle(frame, point(traditional['x'], traditional['y']), 4, COLORS['traditional'], 1, cv2.LINE_AA)
        marks['current_traditional'] += 1
    target = row['target']; green = target['green']
    if human:
        marks['human_reviewed_frame'] += 1
        for t in human['targets']:
            x1, y1, x2, y2 = [round(v) for v in t['bbox']]
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS['human'], 1, cv2.LINE_AA)
            marker(frame, *t['center'], COLORS['human'], 22)
    if target['valid']:
        x, y = point(green['center_x'], green['center_y'])
        x1, y1, x2, y2 = max(0, x - 20), max(0, y - 20), min(w - 1, x + 20), min(h - 1, y + 20)
        if green['predicted']:
            dashed_box(frame, x1, y1, x2, y2, COLORS['predicted'])
            color = COLORS['predicted']; marks['valid_final_prediction'] += 1
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS['final'], 2, cv2.LINE_AA)
            color = COLORS['final']; marks['valid_final_measured'] += 1
        marker(frame, x, y, color, 26)
    else:
        marks['final_invalid'] += 1
    output = np.full((h + TOP + BOTTOM, w, 3), (26, 23, 19), np.uint8)
    output[TOP:TOP + h] = frame
    output[TOP + h:] = legend
    def text(value, y, color=(235, 235, 235), scale=.55):
        cv2.putText(output, value, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    text(f'CLIP {clip} | {exposure}us LCG 1x | source frame {index:06d}/{count-1:06d} | t={index/180:.3f}s', 23)
    text(f'SYNC full-frame board replay (not realtime accuracy) | source180fps -> viewing{fps}fps, normal speed', 48)
    mode = 'PREDICTED' if green['predicted'] else 'MEASURED'
    final_color = COLORS['predicted'] if target['valid'] and green['predicted'] else COLORS['final'] if target['valid'] else COLORS['bad']
    source = 'NONE' if not target['position_source_sequence'] else 'MODEL+CLS' if target['position_measurement_fused'] else 'MODEL' if target['position_measurement_from_model'] else 'CLS'
    text(f"FINAL valid={'YES' if target['valid'] else 'NO'}  {green['state']}  {mode} | last position={source} f{target['position_source_sequence']-1} | age={green['measurement_age_us']/1000:.2f}ms", 74, final_color)
    npu = 'not run' if model is None else f"{'hit' if model['valid'] else 'negative'} conf={model['confidence']:.3f} accepted={int(model['accepted'])}"
    text(f"CLS now={int(traditional['valid'])} | NPU now: {npu} | search={int(row['search_ran'])}", 100, scale=.48)
    if last_review is not None:
        status, color = review_status(last_review)
        name = f"Last review f{last_review['frame']:06d} @{last_review['frame']/180:.3f}s: {status}"
        cv2.putText(output, name, (680, 100), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    return output, marks


def render_clip(root_s, out_s, clip, fps, resume, tool_digest):
    cv2.setNumThreads(1)
    batch, out = Path(root_s), Path(out_s)
    inputs = read(batch/'INPUTS.json'); info = inputs[f'inputs/clip{clip}.mp4']
    source = ROOT/info['local']; assert sha(source) == info['sha256'], 'Source video hash changed'
    stem = f"clip{clip}_{info['exposure_us']}us_recognition"
    dest = out/(stem+'.mp4'); audit_path = out/(stem+'.json')
    if dest.exists():
        assert resume and audit_path.exists(), 'Refusing to overwrite existing export'
        audit = read(audit_path)
        assert audit['source_sha256'] == info['sha256'] and audit['output_fps'] == fps and audit['output_sha256'] == sha(dest)
        assert audit['export_tool_sha256'] == tool_digest, 'Existing export uses another renderer version'
        return audit
    partial = out/(stem+'.partial.mp4')
    if partial.exists():
        assert resume, 'Partial export exists; explicitly use --resume'
        partial.unlink()
    labels = {x['frame']: x for x in read(batch/'HUMAN_LABELS.json') if x['clip'] == clip}
    scores = {x['frame']: x for x in read(batch/'REVIEWED_STREAMS.json')['final_gate'] if x['clip'] == clip}
    step = 180//fps; assert all(i % step == 0 for i in labels), 'Requested FPS would omit reviewed frames'
    archive = zipfile.ZipFile(batch/'RAW_RESULTS.zip')
    with archive.open(f'results/full_clip{clip}/models.jsonl') as f:
        models = {x['source_sequence']: x for x in map(json.loads, f)}
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
    assert cap.isOpened()
    width, height = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    assert (width, height) == (1344, 760) and abs(cap.get(cv2.CAP_PROP_FPS)-180) < .001
    count = info['frames']; assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == count
    legend = footer(width)
    command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{width}x{height+TOP+BOTTOM}',
               '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4',
               '-preset', 'veryfast', '-crf', '18', '-profile:v', 'high', '-level:v', '4.2' if fps == 60 else '5.2',
               '-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p',
               '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
               '-movflags', '+faststart', '-metadata', 'comment=Frozen synchronous board results; display boxes are center markers, blue ROI is model input.', str(partial)]
    log = out/(stem+'.encode.log')
    total = 0; rendered = 0; counts = Counter(); last_review = None; tick = time.monotonic()
    started = tick
    try:
        with log.open('w') as errors:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                with archive.open(f'results/full_clip{clip}/measurements.jsonl') as trace:
                    for line in trace:
                        row = json.loads(line); index = row['sequence']-1
                        assert index == total and row['target']['source_pts_raw'] == index*500
                        assert cap.grab(), f'Source ended before frame {index}'
                        total += 1
                        if index % step:
                            continue
                        assert abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-total) < .01
                        ok, frame = cap.retrieve(); assert ok
                        model = models.get(row['sequence'])
                        if model:
                            assert model['source_us'] == row['source_us'] and model['source_sequence'] == row['sequence']
                        score = scores.get(index)
                        if score is not None:
                            last_review = score
                        image, marks = draw(frame, row, model, labels.get(index), score, last_review,
                                            clip, info['exposure_us'], index, count, fps, legend)
                        encoder.stdin.write(image.tobytes()); rendered += 1; counts.update(marks)
                        if time.monotonic()-tick >= 15:
                            print(f'clip{clip}: source {total}/{count} ({total/count:.1%}); encoded {rendered}', flush=True)
                            tick = time.monotonic()
                assert total == count and not cap.grab(), 'Trace/video frame counts differ'
                encoder.stdin.close(); code = encoder.wait(timeout=120)
                assert code == 0, f'Encoder failed; see {log.name}'
            finally:
                if encoder.poll() is None:
                    encoder.terminate(); encoder.wait(timeout=15)
        assert rendered == (count+step-1)//step and counts['human_reviewed_frame'] == len(labels)
    finally:
        cap.release(); archive.close()
    probe_command = ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                     '-show_entries', 'stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,nb_read_frames,duration',
                     '-of', 'json', str(partial)]
    probe = subprocess.run(probe_command, check=True, capture_output=True, text=True, timeout=240)
    assert not probe.stderr.strip(), probe.stderr
    stream = json.loads(probe.stdout)['streams'][0]
    assert int(stream['nb_read_frames']) == rendered == int(stream['nb_frames'])
    assert stream['r_frame_rate'] == f'{fps}/1' and stream['pix_fmt'] == 'yuv420p' and stream['codec_name'] == 'h264'
    assert (stream['width'], stream['height']) == (width, height+TOP+BOTTOM)
    assert abs(float(stream['duration'])-count/180) <= 1/fps+.0001
    partial.rename(dest)
    if log.stat().st_size == 0:
        log.unlink()
    audit = {'clip': clip, 'exposure_us': info['exposure_us'], 'file': dest.name,
             'export_tool_sha256': tool_digest,
             'scope': 'Exact-frame frozen synchronous replay overlay; not real-time inference or YOLO bbox output.',
             'source': str(source.relative_to(ROOT)), 'source_sha256': info['sha256'], 'source_frames': total,
             'source_fps': 180, 'output_fps': fps, 'source_sampling_step': step, 'rendered_frames': rendered,
             'normal_speed': True, 'no_interpolated_frames_or_labels': True, 'all_human_reviewed_frames_preserved': True,
             'human_reviewed_frames': len(labels), 'fixed_final_marker_size_px': 40, 'model_roi_is_not_detection_bbox': True,
             'mark_counts': dict(counts), 'full_export_decode_validation': stream, 'wall_seconds': time.monotonic()-started,
             'output_bytes': dest.stat().st_size, 'output_sha256': sha(dest), 'encoder_command': command}
    save(audit_path, audit)
    print(f'clip{clip}: COMPLETE {rendered} frames; {dest.stat().st_size/1e6:.1f}MB; full decode validation passed', flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'artifacts/masked_replay_20261118')
    parser.add_argument('--out', type=Path, default=ROOT/'recordings/maixcam2/recognition_overlay_20261118')
    parser.add_argument('--fps', type=int, choices=(60, 180), default=60)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); batch = args.root.resolve(); out = args.out.resolve()
    old_hash_manifest = sha(batch/'FILES_SHA256.json'); tool_digest = sha(Path(__file__))
    manifest = read(batch/'REPRODUCTION.json')
    assert sha(batch/'RAW_RESULTS.zip') == manifest['archive_sha256']
    for name in ('HUMAN_LABELS.json', 'REVIEWED_STREAMS.json', 'INPUTS.json'):
        assert sha(batch/name) == read(batch/'FILES_SHA256.json')[name]['sha256']
    out.mkdir(parents=True, exist_ok=args.resume)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(render_clip, str(batch), str(out), c, args.fps, args.resume, tool_digest) for c in (31, 32, 33)]
        for job in as_completed(jobs):
            results.append(job.result())
    results.sort(key=lambda x: x['clip'])
    with (out/'review_failure_times.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream); writer.writerow(['clip', 'source_frame', 'time_seconds', 'review_status', 'center_error_px'])
        for score in read(batch/'REVIEWED_STREAMS.json')['final_gate']:
            if (score['positive'] and (not score['hit'] or not score['strict'])) or (not score['positive'] and score['valid']):
                writer.writerow([score['clip'], score['frame'], f"{score['frame']/180:.3f}", review_status(score)[0], score['error']])
    preview = []
    for clip, frame in ((31, 3690), (32, 5310), (33, 6570)):
        data = next(x for x in results if x['clip'] == clip)
        cap = cv2.VideoCapture(str(out/data['file'])); cap.set(cv2.CAP_PROP_POS_FRAMES, frame//data['source_sampling_step'])
        ok, image = cap.read(); cap.release(); assert ok
        preview.append(cv2.resize(image, (672, 486)))
    cv2.imwrite(str(out/'preview.jpg'), np.concatenate(preview, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 92])
    links = '\n'.join(f"- [{x['file']}]({x['file']})：{x['source_frames']/180:.2f}秒，{x['output_bytes']/1e6:.1f}MB。" for x in results)
    (out/'README_zh.md').write_text(f'''# 31–33号识别结果观看视频

{links}

输出为H.264 MP4、{args.fps}fps、正常速度。解码后的每个显示帧与原板端日志的同一源帧对应，
没有重新推理、跨帧搬运检测结果或插值标签。原始视频为180fps；60fps观看版每3帧取1帧，
全部463个人工审核帧保留。视频附加上下信息栏，原1344×760画面没有缩放或被信息栏遮盖。

- 绿色实线小框与准星：最终有效中心，经过融合和门控。框固定40px，仅为定位显示标记，不代表灯的边界或尺寸。
- 紫色虚线小框：最终输出为预测，不能当成当前帧测量。
- 黄色中心：当前帧传统视觉测量；青色中心：当前源帧模型测量，是否被接受见顶部accepted。
- 蓝色大框：模型输入ROI，绝非YOLO输出的目标边界框。原日志没有保存YOLO目标bbox。
- 灰色十字：跟踪先验预测；白色框/中心：仅当前审核帧的人工真值，不跨帧延续。
- FINAL valid=NO：没有有效最终输出，不绘制有效定位框。NPU hit并不等于最终门控已通过。
- Last review标明最近审核源帧及时间，HIT/FN/FP/TN只指那个人工审核帧；其他帧没有新增标签。

这是完整同步回放的结果可视化，不能当成180Hz实时检测表现；观看帧率不是算法处理帧率。
失败及大于4px偏差的审核时刻见 [review_failure_times.csv](review_failure_times.csv)。
原始报告位于 ../../../artifacts/masked_replay_20261118/REPORT_zh.md；原证据包保持不变。
''')
    assert sha(batch/'FILES_SHA256.json') == old_hash_manifest
    assert sha(Path(__file__)) == tool_digest, 'Renderer source changed during export'
    export = {'complete': True, 'source_batch': str(batch.relative_to(ROOT)),
              'source_raw_archive_sha256': manifest['archive_sha256'], 'frozen_batch_unchanged': True,
              'export_tool_sha256': tool_digest, 'legend_font_sha256': sha(FONT), 'clips': results,
              'human_frames_preserved': sum(x['human_reviewed_frames'] for x in results),
              'total_output_bytes': sum(x['output_bytes'] for x in results)}
    save(out/'EXPORT_MANIFEST.json', export)
    files = {str(p.relative_to(out)): {'sha256': sha(p), 'bytes': p.stat().st_size}
             for p in sorted(out.iterdir()) if p.is_file() and p.name != 'FILES_SHA256.json'}
    save(out/'FILES_SHA256.json', files)
    print(json.dumps({'complete': True, 'directory': str(out), 'videos': [x['file'] for x in results],
                      'human_frames_preserved': export['human_frames_preserved'], 'bytes': export['total_output_bytes']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
