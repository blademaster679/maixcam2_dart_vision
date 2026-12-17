#!/usr/bin/env python3
"""Portable clip31--37 preparation, human review, training and image evaluation."""
from __future__ import annotations
import argparse,collections,contextlib,datetime,hashlib,http.server,importlib.metadata,json,math,os
from pathlib import Path
import random,re,secrets,shutil,subprocess,sys,tempfile,threading,time,urllib.parse,webbrowser

BASE=Path(__file__).resolve().parent
ROLES={31:'train',32:'train',33:'val',34:'train',35:'test',36:'train',37:'test'}
EXPECTED_MODEL_SHA='36b88031132473fdb8131be5a342aa449369d1a558fed645079f948f55295a25'
class KitError(Exception):pass
class HumanRequired(KitError):pass
def require(value,message):
    if not value:raise KitError(message)
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix(p.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temporary.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''):h.update(block)
    return h.hexdigest()
def versions():
    result={'python':sys.version,'platform':sys.platform}
    for name in ['numpy','opencv-python','PyYAML','torch','torchvision','ultralytics','onnx','onnxruntime']:
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result
def project(work):
    work=Path(work).resolve();require((work/'project.json').is_file(),'先运行 init。')
    return work,load(work/'project.json')
def reviews(work):return load(work/'reviews.json') if (work/'reviews.json').exists() else {}
def tasks(work):return load(work/'tasks.json')
def frame_path(work,task):return work/task['image']
def round_up(x):return math.floor(x+.5)

def discover(root):
    found=collections.defaultdict(list)
    for p in Path(root).rglob('*'):
        if not p.is_file() or p.suffix.lower() not in ['.mp4','.mkv','.avi']:continue
        matches=re.findall(r'clip[_-]?0*(3[1-7])(?=\D|$)',p.as_posix(),re.I)
        if not matches and re.fullmatch(r'0*3[1-7]',p.stem):matches=[str(int(p.stem))]
        if matches:found[int(matches[-1])].append(p.resolve())
    return found
def probe(p):
    require(shutil.which('ffprobe'),'找不到 ffprobe；请先安装 FFmpeg 并加入 PATH。')
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',str(p)])
    streams=json.loads(raw)['streams'];require(bool(streams),'视频没有可解码流：'+str(p))
    s=streams[0];numerator,denominator=map(float,s['avg_frame_rate'].split('/'))
    return dict(width=int(s['width']),height=int(s['height']),fps=numerator/denominator,frames=int(s['nb_frames']))

def init(args):
    work=Path(args.work).resolve();require(not work.exists(),'输出目录已存在；请使用原目录继续，或换一个 --work。')
    catalog=load(BASE/'metadata/catalog.json');schedule=load(BASE/'metadata/frame_schedule.json')
    mapping=load(args.mapping) if args.mapping else None;found=discover(args.videos) if args.videos else {}
    selected=[]
    for item in catalog:
        n=item['clip'];paths=[Path(mapping[str(n)]).expanduser().resolve()] if mapping else found[n]
        require(bool(paths),f'未找到{n}号原视频；使用 --videos 或 --mapping videos.json 指定。')
        candidates=[]
        for p in paths:
            require(p.is_file(),'文件不存在：'+str(p));digest=sha(p)
            candidates.append((p,digest))
        matching=[v for v in candidates if v[1]==item['source_sha256']]
        if matching:p,digest=matching[0]
        else:
            require(args.allow_reencoded and len(candidates)==1,f'{n}号SHA-256与已知原片不符。请确认不是识别结果视频；有意转码时可显式加 --allow-reencoded。')
            p,digest=candidates[0]
        info=probe(p)
        require(info['frames']==item['frames'] and (info['width'],info['height'])==(1344,760) and abs(info['fps']-180)<.01,
                f'{n}号尺寸/帧数/FPS改变，不能复用原始帧号清单，请先核对原片。')
        selected.append(dict(item,path=str(p),sha256=digest,original_hash_match=digest==item['source_sha256'],**info))
    weight=Path(args.weights).expanduser().resolve() if args.weights else BASE/'models/V4_best.pt'
    require(weight.is_file() and weight.suffix.lower()=='.pt','必须提供可训练的 .pt；.axmodel/.mud/.onnx不能继续微调。')
    entries=[]
    for source in selected:
        n=source['clip'];frames=schedule[str(n)]
        if args.limit_per_clip and len(frames)>args.limit_per_clip:
            indexes=sorted({round(i*(len(frames)-1)/max(1,args.limit_per_clip-1)) for i in range(args.limit_per_clip)})
            frames=[frames[i] for i in indexes]
        for row in frames:
            ident=f'clip{n}_f{row["frame"]:06d}'
            entries.append(dict(id=ident,clip=n,frame=row['frame'],time_s=row['frame']/source['fps'],
                split=ROLES[n],exposure_us=source['exposure_us'],reported_shutter_us=source['reported_shutter_us'],
                width=source['width'],height=source['height'],reasons=row['reasons'],image=f'frames/clip{n}/{ident}.png'))
    work.mkdir(parents=True)
    save(work/'project.json',dict(schema=1,created=time.time(),videos=selected,weights=str(weight),weights_sha256=sha(weight),
        baseline_is_bundled_v4=sha(weight)==EXPECTED_MODEL_SHA,roles={str(k):v for k,v in ROLES.items()},
        input_size=320,processing_size=[480,360],deployment_exposure_us=2500,
        test_scope='35/37 are 1000us regression videos, not independent 2500us acceptance.',versions=versions()))
    save(work/'tasks.json',entries);save(work/'reviews.json',{});save(work/'frame_hashes.json',{})
    print(json.dumps(status_data(work),ensure_ascii=False,indent=2))

def extract(args):
    work,p=project(args.work);require(shutil.which('ffmpeg'),'找不到 ffmpeg。')
    all_tasks=tasks(work);hashes=load(work/'frame_hashes.json')
    for source in p['videos']:
        require(sha(source['path'])==source['sha256'],'原视频发生变化。')
        rows=[r for r in all_tasks if r['clip']==source['clip']]
        if all(frame_path(work,r).exists() and hashes.get(r['id'])==sha(frame_path(work,r)) for r in rows):continue
        terms=[f'eq(n\\,{r["frame"]})' for r in rows]
        while len(terms)>1:
            terms=[f'({terms[i]}+{terms[i+1]})' if i+1<len(terms) else terms[i] for i in range(0,len(terms),2)]
        expression='select='+terms[0]
        with tempfile.TemporaryDirectory(prefix='extract_',dir=work) as directory:
            dest=Path(directory)
            command=['ffmpeg','-nostdin','-hide_banner','-v','error','-threads','2','-i',source['path'],
                '-vf',expression,'-fps_mode','passthrough','-frames:v',str(len(rows)),'-map_metadata','-1','-threads','2',str(dest/'%06d.png')]
            subprocess.run(command,check=True);files=sorted(dest.glob('*.png'))
            require(len(files)==len(rows),'抽帧数量不匹配，停止以避免帧号错配。')
            for image,row in zip(files,rows):
                target=frame_path(work,row);target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():require(sha(target)==sha(image),'已有图像与原片重新抽取结果不同，请核查。')
                else:shutil.move(str(image),target)
                hashes[row['id']]=sha(target)
            save(work/'frame_hashes.json',hashes)
        print(f'clip{source["clip"]}: {len(rows)} frames',flush=True)
    print(json.dumps(status_data(work),ensure_ascii=False,indent=2))

def validate_review(row,task):
    require(row.get('status') in ['approved','excluded'],'审核状态不合法。')
    require(isinstance(row.get('reviewer'),str) and bool(row['reviewer'].strip()),'请填写人工标注人。')
    require(row.get('origin') in ['human_browser_ui','human_web_annotation_import'],'需要人工标注记录。')
    if row['status']=='excluded':
        require(bool(str(row.get('reason','')).strip()),'排除样本需要填写原因。');return
    require(isinstance(row.get('targets'),list) and isinstance(row.get('distractors',[]),list),'标注列表不合法。')
    require(row.get('kind') in ['positive','negative'],'需要明确选择正例或无目标。')
    require(bool(row['targets'])==(row['kind']=='positive'),'正负例与目标数量矛盾。')
    w,h=task['width'],task['height']
    def finite_number(value):
        return type(value) in (int,float) and (type(value) is int or math.isfinite(value))
    def box_valid(box):
        return isinstance(box,list) and len(box)==4 and all(finite_number(v) for v in box) and 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
    for target in row['targets']:
        box=target.get('bbox');point=target.get('center');require(box_valid(box),'目标框无效。')
        require(isinstance(point,list) and len(point)==2 and all(finite_number(v) for v in point),'请手动点选每个目标的中心。')
        require(box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3] and point[0]<w and point[1]<h,'中心必须位于框内和图像内。')
    for box in row.get('distractors',[]):require(box_valid(box),'干扰物框无效。')

WEB_EVENT_REQUIRED_FIELDS={'event_id','task_id','annotator','ts_utc','status','targets','distractors',
    'exclude_reason','flag_unsure','note','revoked'}
WEB_EVENT_OPTIONAL_FIELDS={'revokes_event_id','site_source','client_event_id'}
WEB_TASK_ID=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}')
WEB_TS_UTC=re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]+)?(?:Z|[+]00:00)')

def _duplicate_json_key(pairs):
    value={}
    for key,item in pairs:
        if key in value:raise ValueError('重复 JSON 字段：'+key)
        value[key]=item
    return value

def _reject_json_constant(value):
    raise ValueError('非有限 JSON 数值：'+value)

def _is_web_number(value):
    return type(value) in (int,float) and (type(value) is int or math.isfinite(value))

def _web_task_index(work):
    result={};internal={}
    for task in tasks(work):
        require(isinstance(task,dict),'tasks.json 中存在无效任务。')
        clip=task.get('clip');frame=task.get('frame');ident=task.get('id')
        require(type(clip) is int and clip>0 and type(frame) is int and frame>=0,'tasks.json 中的 clip/frame 无效。')
        require(isinstance(ident,str) and bool(ident),'tasks.json 中的任务id无效。')
        expected_internal=f'clip{clip}_f{frame:06d}'
        if 'web_task_id' in task:
            web_id=task['web_task_id']
            require(isinstance(web_id,str) and WEB_TASK_ID.fullmatch(web_id) is not None,
                'tasks.json 中的 web_task_id 格式无效：'+ident)
        else:
            require(ident==expected_internal,'tasks.json 中的任务id与clip/frame不一致：'+str(ident))
            web_id=f'c{clip}_f{frame:06d}'
        require(type(task.get('width')) is int and task['width']>0 and type(task.get('height')) is int and task['height']>0,
            'tasks.json 中的图像尺寸无效：'+ident)
        require(web_id not in result and ident not in internal,'tasks.json 中存在重复任务：'+web_id)
        result[web_id]=task;internal[ident]=task
    return result,internal

def _line_error(errors,line,message):
    errors.setdefault(line,[]).append(message)

def _validate_web_box(box,width,height,label,error):
    if not isinstance(box,list) or len(box)!=4:
        error(label+'必须是含4个坐标的数组。');return False
    if not all(_is_web_number(value) for value in box):
        error(label+'坐标必须是有限数值。');return False
    if not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
        error(label+'必须在图像内且具有正面积。');return False
    return True

def _parse_web_annotations(raw,task_index):
    errors={};events=[];event_id_lines={}
    line_bytes=raw.split(bytes((10,)))
    if raw.endswith(bytes((10,))):line_bytes.pop()
    if not line_bytes:line_bytes=[b'']
    lines=[]
    for line_number,value in enumerate(line_bytes,1):
        try:lines.append(value.decode('utf-8'))
        except UnicodeDecodeError:
            lines.append(None);_line_error(errors,line_number,'文件不是有效UTF-8。')
    allowed=WEB_EVENT_REQUIRED_FIELDS|WEB_EVENT_OPTIONAL_FIELDS
    for line_number,line in enumerate(lines,1):
        if line is None:continue
        line_errors=[]
        def error(message):line_errors.append(message)
        if not line.strip():
            error('空行不是有效JSON事件。')
            _line_error(errors,line_number,'；'.join(line_errors));continue
        try:
            row=json.loads(line,object_pairs_hook=_duplicate_json_key,parse_constant=_reject_json_constant)
        except (json.JSONDecodeError,ValueError,RecursionError) as exc:
            _line_error(errors,line_number,'JSON无效：'+str(exc));continue
        if not isinstance(row,dict):
            _line_error(errors,line_number,'事件必须是JSON对象。');continue
        try:json.dumps(row,ensure_ascii=False).encode('utf-8')
        except UnicodeEncodeError:
            _line_error(errors,line_number,'事件字符串包含不能编码为UTF-8的孤立代理项。');continue
        missing=sorted(WEB_EVENT_REQUIRED_FIELDS-row.keys())
        unknown=sorted(row.keys()-allowed)
        if missing:error('缺少必需字段：'+', '.join(missing))
        if unknown:error('未知字段：'+', '.join(unknown))
        event_id=row.get('event_id')
        if not isinstance(event_id,str) or not event_id.strip() or event_id!=event_id.strip() or any(ord(ch)<32 for ch in event_id):
            error('event_id 必须是非空且不含首尾空白/控制字符的字符串。')
            event_id=None
        elif event_id in event_id_lines:
            previous=event_id_lines[event_id]
            error('event_id 重复：'+event_id)
            _line_error(errors,previous,'event_id 重复：'+event_id)
        else:event_id_lines[event_id]=line_number
        task_id=row.get('task_id');task=None
        match=WEB_TASK_ID.fullmatch(task_id) if isinstance(task_id,str) else None
        if not match:
            error('task_id 格式必须符合网页任务ID约定。')
        else:
            task=task_index.get(task_id)
            if task is None:error('未知 task_id：'+task_id)
        annotator=row.get('annotator')
        if not isinstance(annotator,str) or not annotator.strip():error('annotator 必须是非空字符串。')
        timestamp=row.get('ts_utc')
        if not isinstance(timestamp,str) or not WEB_TS_UTC.fullmatch(timestamp):
            error('ts_utc 必须是UTC ISO-8601时间戳。')
        else:
            try:
                parsed=datetime.datetime.fromisoformat(timestamp[:-1]+'+00:00' if timestamp.endswith('Z') else timestamp)
                if parsed.utcoffset()!=datetime.timedelta(0):error('ts_utc 必须使用UTC时区。')
            except ValueError:error('ts_utc 不是有效时间。')
        status=row.get('status')
        if status not in ('target','no_target','excluded'):error('status 必须为 target、no_target 或 excluded。')
        targets=row.get('targets')
        if not isinstance(targets,list):error('targets 必须是数组。')
        else:
            width=task['width'] if task else math.inf;height=task['height'] if task else math.inf
            for target_index,target in enumerate(targets):
                label=f'targets[{target_index}]'
                if not isinstance(target,dict):
                    error(label+' 必须是对象。');continue
                target_unknown=sorted(target.keys()-{'box','center'})
                target_missing=sorted({'box','center'}-target.keys())
                if target_unknown:error(label+' 含未知字段：'+', '.join(target_unknown))
                if target_missing:error(label+' 缺少字段：'+', '.join(target_missing))
                box=target.get('box');center=target.get('center')
                box_ok=_validate_web_box(box,width,height,label+'.box',error)
                center_ok=False
                if not isinstance(center,list) or len(center)!=2:
                    error(label+'.center 必须是含2个坐标的数组。')
                elif not all(_is_web_number(value) for value in center):
                    error(label+'.center 坐标必须是有限数值。')
                else:
                    center_ok=True
                    if task and not (0<=center[0]<task['width'] and 0<=center[1]<task['height']):
                        error(label+'.center 必须位于图像内。');center_ok=False
                    if box_ok and not (box[0]<=center[0]<=box[2] and box[1]<=center[1]<=box[3]):
                        error(label+'.center 必须位于 box 内。');center_ok=False
        distractors=row.get('distractors')
        if not isinstance(distractors,list):error('distractors 必须是数组。')
        else:
            width=task['width'] if task else math.inf;height=task['height'] if task else math.inf
            for distractor_index,box in enumerate(distractors):
                _validate_web_box(box,width,height,f'distractors[{distractor_index}]',error)
        exclude_reason=row.get('exclude_reason')
        if not isinstance(exclude_reason,str):error('exclude_reason 必须是字符串。')
        elif status=='excluded' and not exclude_reason.strip():error('excluded 事件必须填写 exclude_reason。')
        elif status in ('target','no_target') and exclude_reason.strip():error('非 excluded 事件的 exclude_reason 必须为空。')
        if status=='target' and isinstance(targets,list) and not targets:error('status=target 时 targets 至少包含一项。')
        if status in ('no_target','excluded') and isinstance(targets,list) and targets:
            error(f'status={status} 时 targets 必须为空。')
        if type(row.get('flag_unsure')) is not bool:error('flag_unsure 必须是布尔值。')
        revoked=row.get('revoked')
        if type(revoked) is not bool:error('revoked 必须是布尔值。')
        elif revoked!=('revokes_event_id' in row):
            error('撤销事件必须同时满足 revoked=true 且包含 revokes_event_id；普通事件必须 revoked=false 且不含该字段。')
        if not isinstance(row.get('note'),str):error('note 必须是字符串。')
        if 'site_source' in row and (not isinstance(row['site_source'],str) or not row['site_source'].strip()):
            error('site_source 必须是非空字符串。')
        if 'client_event_id' in row:
            client_event_id=row['client_event_id']
            if (not isinstance(client_event_id,str) or not client_event_id or len(client_event_id)>128 or
                    any(ord(ch)<32 or 127<=ord(ch)<=159 for ch in client_event_id)):
                error('client_event_id 必须是非空、无控制字符且最长128字符的字符串。')
        if 'revokes_event_id' in row:
            reference=row['revokes_event_id']
            if not isinstance(reference,str) or not reference.strip() or reference!=reference.strip():
                error('revokes_event_id 必须是非空 event_id 字符串。')
        if line_errors:_line_error(errors,line_number,'；'.join(line_errors))
        events.append(dict(line=line_number,row=row,event_id=event_id,task_id=task_id,
            is_revocation=row.get('revoked') is True))
    prior_events={};revoked_ids=set()
    for event in events:
        row=event['row']
        if event['is_revocation']:
            reference=row.get('revokes_event_id')
            target=prior_events.get(reference) if isinstance(reference,str) else None
            if target is None:
                _line_error(errors,event['line'],'revokes_event_id 必须引用更早的事件。')
            elif target['is_revocation']:
                _line_error(errors,event['line'],'revokes_event_id 不能引用另一条撤销事件。')
            elif target['task_id']!=event['task_id']:
                _line_error(errors,event['line'],'撤销引用必须属于同一 task_id。')
            elif target['row'].get('revoked') is not False:
                _line_error(errors,event['line'],'撤销引用必须指向自身 revoked=false 的事件。')
            elif reference in revoked_ids:
                _line_error(errors,event['line'],'event_id 已被撤销：'+reference)
            else:revoked_ids.add(reference)
        elif event['event_id'] and event['event_id'] not in prior_events:
            prior_events[event['event_id']]=event
    if errors:
        details=chr(10).join(f'第{line}行：{message}' for line,messages in sorted(errors.items()) for message in messages)
        raise KitError('annotations.jsonl 校验失败：'+chr(10)+details)
    return events,revoked_ids

def _web_import_stats(events,revoked_ids,final_events,imported_reviews,include_unsure):
    final_rows=[event['row'] for event in final_events.values()]
    imported_statuses=collections.Counter(review['status'] for review in imported_reviews.values())
    return dict(include_unsure=bool(include_unsure),event_count=len(events),
        revocation_event_count=sum(event['is_revocation'] for event in events),revoked_event_count=len(revoked_ids),
        final_event_count=len(final_rows),final_target_count=sum(row['status']=='target' for row in final_rows),
        final_no_target_count=sum(row['status']=='no_target' for row in final_rows),
        final_excluded_count=sum(row['status']=='excluded' for row in final_rows),
        final_unsure_count=sum(row['flag_unsure'] for row in final_rows),
        imported_approved_count=imported_statuses.get('approved',0),
        imported_excluded_count=imported_statuses.get('excluded',0),
        unsure_default_excluded_count=sum(row['flag_unsure'] and row['status'] in ('target','no_target')
            for row in final_rows) if not include_unsure else 0,
        unsure_included_count=sum(row['flag_unsure'] and row['status'] in ('target','no_target')
            for row in final_rows) if include_unsure else 0)

def _atomic_write_bytes(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(content);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

@contextlib.contextmanager
def _review_write_lock(work):
    path=Path(work)/'.reviews.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0,os.SEEK_END)
        if stream.tell()==0:stream.write(bytes((0,)));stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
            try:yield
            finally:
                stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def _read_import_history(path):
    if not path.exists():return b'',set()
    content=path.read_bytes();seen=set()
    try:text=content.decode('utf-8')
    except UnicodeDecodeError:return content,seen
    for line in text.splitlines():
        try:row=json.loads(line)
        except (json.JSONDecodeError,ValueError):continue
        if isinstance(row,dict) and isinstance(row.get('import_key'),str) and isinstance(row.get('event_id'),str):
            seen.add((row['import_key'],row['event_id']))
    return content,seen

def _archive_web_annotations(work,raw,digest,stats):
    root=work/'web_imports';directory=root/digest
    metadata_file=directory/'metadata.json'
    common=dict(schema_version=1,annotations_sha256=digest,event_count=stats['event_count'],
        revocation_event_count=stats['revocation_event_count'],revoked_event_count=stats['revoked_event_count'])
    variant=stats
    root.mkdir(parents=True,exist_ok=True)
    if directory.is_symlink():raise KitError('导入归档目录不能是符号链接。')
    if directory.exists():
        require(directory.is_dir(),'已有导入归档不是目录。')
        source=directory/'annotations.jsonl'
        require(source.is_file() and not source.is_symlink(),'已有导入归档缺少安全的 annotations.jsonl。')
        require(source.read_bytes()==raw and sha(source)==digest,'已有同SHA归档内容不一致，拒绝覆盖。')
        if metadata_file.exists():
            require(metadata_file.is_file() and not metadata_file.is_symlink(),'已有导入元数据无效。')
            metadata=load(metadata_file)
            require(isinstance(metadata,dict) and all(metadata.get(key)==value for key,value in common.items()),
                '已有导入元数据与当前事件文件不匹配。')
            imports=metadata.get('imports')
            require(isinstance(imports,list),'已有导入元数据缺少imports列表。')
            require(all(isinstance(item,dict) and set(item)==set(stats) and type(item.get('include_unsure')) is bool
                for item in imports),'已有导入元数据的选项记录无效。')
            require(len({item['include_unsure'] for item in imports})==len(imports),'已有导入元数据存在重复选项。')
        else:
            imports=[]
        matching=[item for item in imports if isinstance(item,dict) and item.get('include_unsure') is variant['include_unsure']]
        if matching:
            require(len(matching)==1 and matching[0]==variant,'已有同选项导入统计不一致，拒绝覆盖。')
            return f'web_imports/{digest}/annotations.jsonl',False
        updated=dict(common,imports=sorted(imports+[variant],key=lambda item:bool(item.get('include_unsure',False))))
        save(metadata_file,updated)
        return f'web_imports/{digest}/annotations.jsonl',True
    with tempfile.TemporaryDirectory(prefix=f'.{digest}.',dir=root) as temporary:
        stage=Path(temporary);(stage/'annotations.jsonl').write_bytes(raw)
        save(stage/'metadata.json',dict(common,imports=[variant]))
        stage.rename(directory)
    return f'web_imports/{digest}/annotations.jsonl',True

def import_web(args):
    work,_=project(args.work);annotation_path=Path(args.annotations).expanduser()
    raw=annotation_path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    task_index,internal_tasks=_web_task_index(work)
    events,revoked_ids=_parse_web_annotations(raw,task_index)
    final_events={}
    for event in events:
        if event['is_revocation'] or event['row']['revoked'] or event['event_id'] in revoked_ids:continue
        final_events[event['task_id']]=event
    frame_hashes=load(work/'frame_hashes.json')
    require(isinstance(frame_hashes,dict),'frame_hashes.json格式不正确。')
    image_hashes={}
    for task_id,event in final_events.items():
        task=task_index[task_id];image=frame_path(work,task)
        require(image.is_file(),'标注任务图像缺失：'+task_id)
        actual=sha(image)
        require(frame_hashes.get(task['id'])==actual,'标注任务图像哈希不匹配：'+task_id)
        image_hashes[task_id]=actual
    task_by_id={task['id']:task for task in internal_tasks.values()}
    include_unsure=bool(args.include_unsure);import_key=f'{digest}:{str(include_unsure).lower()}'
    imported_reviews={}
    for task_id,event in final_events.items():
        row=event['row'];task=task_index[task_id];web_status=row['status']
        unsure_override=row['flag_unsure'] and not include_unsure and web_status in ('target','no_target')
        status='excluded' if web_status=='excluded' or unsure_override else 'approved'
        reason=row['exclude_reason'] if web_status=='excluded' else ''
        if unsure_override:
            reason=f'网页“拿不准”标记（原事件状态：{web_status}）'
        targets=[dict(bbox=target['box'],center=target['center']) for target in row['targets']]
        source=task.get('source')
        if source is not None:
            require(isinstance(source,dict),'tasks.json 中的 source 格式不正确：'+task['id'])
            source=dict(source)
        review=dict(id=task['id'],status=status,kind='positive' if web_status=='target' else
            'negative' if web_status=='no_target' else None,origin='human_web_annotation_import',
            reviewer=row['annotator'],reviewed_at=row['ts_utc'],targets=targets,
            distractors=row['distractors'],reason=reason,image_sha256=image_hashes[task_id],
            event_id=row['event_id'],client_event_id=row.get('client_event_id'),
            web_task_id=row['task_id'],web_status=web_status,
            web_exclude_reason=row['exclude_reason'],annotations_sha256=digest,import_key=import_key,
            site_source=row.get('site_source'),source=source,exposure_us=task.get('exposure_us'),
            exposure_source=task.get('exposure_source'),flag_unsure=row['flag_unsure'],
            include_unsure=include_unsure,note=row['note'],revoked=row['revoked'])
        validate_review(review,task);imported_reviews[task['id']]=review
    stats=_web_import_stats(events,revoked_ids,final_events,imported_reviews,include_unsure)
    archive_path,archive_changed=_archive_web_annotations(work,raw,digest,stats)
    involved_internal_ids={task_index[event['task_id']]['id'] for event in events}
    history_path=work/'review_history.jsonl'
    with _review_write_lock(work):
        current=reviews(work);require(isinstance(current,dict),'reviews.json格式不正确。')
        for task_id,review in current.items():
            require(isinstance(review,dict),'reviews.json中存在无效审核记录：'+str(task_id))
            if task_id in task_by_id:
                validate_review(review,task_by_id[task_id])
                require(review.get('image_sha256')==frame_hashes.get(task_id),'图像已改变，旧审核无效：'+task_id)
        updated=dict(current)
        for task_id in involved_internal_ids:
            review=updated.get(task_id)
            if isinstance(review,dict) and review.get('origin')=='human_web_annotation_import':updated.pop(task_id)
        preserved_local_reviews={task_id for task_id,review in current.items()
            if isinstance(review,dict) and review.get('origin')=='human_browser_ui'}
        updated.update({task_id:review for task_id,review in imported_reviews.items() if task_id not in preserved_local_reviews})
        history_content,history_seen=_read_import_history(history_path)
        new_history=[review for review in imported_reviews.values()
            if (import_key,review['event_id']) not in history_seen]
        if new_history:
            suffix=b'' if not history_content or history_content.endswith(bytes((10,))) else bytes((10,))
            records=''.join(json.dumps(review,ensure_ascii=False,separators=(',',':'))+chr(10) for review in new_history).encode('utf-8')
            _atomic_write_bytes(history_path,history_content+suffix+records)
        if updated!=current:save(work/'reviews.json',updated)
    state=status_data(work)
    report=dict(status='imported',annotations_sha256=digest,archive=archive_path,
        include_unsure=include_unsure,import_key=import_key,archive_metadata_updated=archive_changed,
        idempotent=updated==current and not new_history and not archive_changed,event_count=stats['event_count'],
        revocation_event_count=stats['revocation_event_count'],revoked_event_count=stats['revoked_event_count'],
        final_event_count=stats['final_event_count'],target_count=stats['final_target_count'],
        no_target_count=stats['final_no_target_count'],source_excluded_count=stats['final_excluded_count'],
        imported_approved_count=stats['imported_approved_count'],imported_excluded_count=stats['imported_excluded_count'],
        web_unsure_count=stats['final_unsure_count'],web_unsure_default_excluded=stats['unsure_default_excluded_count'],
        web_unsure_included=stats['unsure_included_count'],
        preserved_local_review_count=len(preserved_local_reviews),
        pending=state['pending'],approved=state['approved'],excluded=state['excluded'])
    print(json.dumps(report,ensure_ascii=False,indent=2))

def status_data(work):
    rows=tasks(work);done=reviews(work);hashes=load(work/'frame_hashes.json');pending=[];excluded=0;approved=0;missing=0
    web_unsure_count=0;web_unsure_default_excluded=0;web_unsure_included=0
    for task in rows:
        if not frame_path(work,task).exists():missing+=1
        r=done.get(task['id'])
        if not r:pending.append(task['id']);continue
        validate_review(r,task)
        require(r.get('image_sha256')==hashes.get(task['id']),'图像已改变，旧审核无效：'+task['id'])
        if r['status']=='excluded':excluded+=1
        else:approved+=1
        if r.get('origin')=='human_web_annotation_import' and r.get('flag_unsure') is True:
            web_unsure_count+=1
            if r.get('web_status') in ['target','no_target']:
                if r.get('include_unsure') is True:web_unsure_included+=1
                elif r['status']=='excluded':web_unsure_default_excluded+=1
    state='NEEDS_FRAME_EXTRACTION' if missing else 'WAITING_FOR_HUMAN_ANNOTATION' if pending else 'ANNOTATIONS_REVIEWED'
    result=dict(state=state,total=len(rows),approved=approved,excluded=excluded,pending=len(pending),missing_images=missing,
        web_unsure_count=web_unsure_count,web_unsure_default_excluded=web_unsure_default_excluded,web_unsure_included=web_unsure_included,
        training_allowed=False,next_action='先抽帧，再由用户亲自在浏览器标注；不得自动填写/确认。' if pending or missing else '运行 build 校验并生成数据集。',
        annotation_url=load(work/'annotation_server.json')['url'] if (work/'annotation_server.json').exists() else 'http://127.0.0.1:8765/',pending_examples=pending[:10])
    if not pending and not missing and (work/'DATASET_READY.json').is_file():
        ready=load(work/'DATASET_READY.json')
        if ready.get('ready') and ready.get('review_file_sha256')==sha(work/'reviews.json') and ready.get('project_sha256')==sha(work/'project.json') and ready.get('source_tasks_sha256')==sha(work/'tasks.json'):
            result.update(state='READY_FOR_TRAINING',training_allowed=True,next_action='数据集已构建；train还会再次检查所有数据哈希。')
    save(work/'HUMAN_ACTION_REQUIRED.json',result);return result
def status(args):print(json.dumps(status_data(project(args.work)[0]),ensure_ascii=False,indent=2))

def make_server(work,port):
    work,_=project(work);rows=tasks(work);by_id={r['id']:r for r in rows};lock=threading.RLock();token=secrets.token_hex(24)
    hashes=load(work/'frame_hashes.json')
    require(all(frame_path(work,r).exists() and hashes.get(r['id'])==sha(frame_path(work,r)) for r in rows),'图像缺失或哈希改变，请核查/完成 extract。')
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,data,kind='application/json; charset=utf-8',code=200):
            if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False).encode('utf-8')
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            parsed=urllib.parse.urlparse(self.path)
            if parsed.path=='/':self.send((BASE/'annotation.html').read_bytes(),'text/html; charset=utf-8')
            elif parsed.path=='/api/state':
                with lock:self.send(dict(tasks=rows,reviews=reviews(work),summary=status_data(work),token=token))
            elif parsed.path.startswith('/frame/'):
                ident=urllib.parse.unquote(parsed.path[7:]);row=by_id.get(ident)
                if row:self.send(frame_path(work,row).read_bytes(),'image/png')
                else:self.send({'error':'unknown frame'},code=404)
            else:self.send({'error':'not found'},code=404)
        def do_POST(self):
            try:
                require(self.path=='/api/review','未知接口。')
                origin=self.headers.get('Origin','');require(origin==f'http://127.0.0.1:{self.server.server_port}','只接受本机标注页面请求。')
                size=int(self.headers.get('Content-Length','0'));require(0<size<200000,'请求大小不合法。')
                value=json.loads(self.rfile.read(size));require(value.pop('token',None)==token,'标注会话无效，请刷新页面。')
                ident=value.get('id');require(ident in by_id,'未知帧号。');task=by_id[ident]
                validate_review(value,task);value['image_sha256']=hashes[ident];value['reviewed_at']=time.time()
                with lock:
                    with _review_write_lock(work):
                        data=reviews(work);data[ident]=value
                        with (work/'review_history.jsonl').open('a',encoding='utf-8') as f:
                            f.write(json.dumps(value,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
                        save(work/'reviews.json',data)
                    self.send(status_data(work))
            except (KitError,ValueError,KeyError,TypeError) as error:self.send({'error':str(error)},code=400)
    server=http.server.ThreadingHTTPServer(('127.0.0.1',port),Handler)
    save(work/'annotation_server.json',dict(url=f'http://127.0.0.1:{server.server_port}/',started=time.time()))
    return server
def serve(args):
    work,_=project(args.work);server=make_server(work,args.port);url=f'http://127.0.0.1:{server.server_port}/'
    print('HUMAN ACTION REQUIRED: 请用户亲自标注。页面：'+url,flush=True)
    if args.open:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

def read_image(path):
    import cv2,numpy as np
    image=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    require(image is not None,'不能读取图像：'+str(path));return image
def write_image(path,image):
    import cv2
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);ok,encoded=cv2.imencode('.png',image)
    require(ok,'图像编码失败。');encoded.tofile(str(path))
def crop_box(cx,cy,diameter,factor=8):
    side=max(64,min(384,round_up(max(1,diameter)*factor)));w=min(side,480);h=min(side,360)
    x=max(0,min(480-w,round_up(cx-w/2)));y=max(0,min(360-h,round_up(cy-h/2)))
    return [x,y,w,h]
def crop_labels(roi,targets,sx,sy):
    x,y,w,h=roi;labels=[];truth=[]
    for target in targets:
        a,b,c,d=target['bbox'];a*=sx;c*=sx;b*=sy;d*=sy
        if min(c,x+w)<=max(a,x) or min(d,y+h)<=max(b,y):continue
        cx=target['center'][0]*sx;cy=target['center'][1]*sy
        if not (x<=cx<x+w and y<=cy<y+h):return None,None
        a=max(a,x)-x;c=min(c,x+w)-x;b=max(b,y)-y;d=min(d,y+h)-y
        if c-a<.2 or d-b<.2:return None,None
        fields=[0,(a+c)/2/w,(b+d)/2/h,(c-a)/w,(d-b)/h,(cx-x)/w,(cy-y)/h,2]+[0]*12
        labels.append(' '.join(f'{v:.9f}' for v in fields))
        truth.append(dict(center=target['center'],diameter=max(target['bbox'][2]-target['bbox'][0],target['bbox'][3]-target['bbox'][1])))
    return labels,truth

def build(args):
    work,p=project(args.work);state=status_data(work)
    if state['pending'] or state['missing_images']:raise HumanRequired('HUMAN_ACTION_REQUIRED：还有待人工标注或缺失图像；请打开 serve，不得自动确认。')
    final_destination=work/'dataset';require(not final_destination.exists(),'dataset已存在。保留旧目录，使用新 --work 或手动归档后重建。')
    with tempfile.TemporaryDirectory(prefix='dataset_build_',dir=work) as directory:
        return build_staged(args,work,p,Path(directory),final_destination)

def build_staged(args,work,p,destination,final_destination):
    import cv2,yaml
    require(0<args.primary_ratio<=1,'primary-ratio需要在(0,1]。')
    annotations=reviews(work);hashes=load(work/'frame_hashes.json');rng=random.Random(args.seed)
    rows=[];pixel_owners={};records=tasks(work)
    for task in records:
        record=annotations[task['id']];validate_review(record,task)
        require(sha(frame_path(work,task))==record['image_sha256']==hashes[task['id']],'人工审核之后图像被更改。')
        if record['status']=='excluded':continue
        native=read_image(frame_path(work,task));require(native.shape[:2]==(task['height'],task['width']),'源图像尺寸不匹配。')
        image=cv2.resize(native,(480,360),interpolation=cv2.INTER_LINEAR);sx=480/task['width'];sy=360/task['height']
        targets=record['targets'];proposals=[]
        for target in targets:
            a,b,c,d=target['bbox'];cx,cy=target['center'];diameter=max((c-a)*sx,(d-b)*sy)
            proposals.append(crop_box(cx*sx,cy*sy,diameter))
            proposals.append(crop_box(cx*sx+.12*max(64,8*diameter),cy*sy-.10*max(64,8*diameter),diameter,9))
        for a,b,c,d in record.get('distractors',[]):proposals.append(crop_box((a+c)/2*sx,(b+d)/2*sy,max((c-a)*sx,(d-b)*sy)))
        for cx,cy in [(240,180),(rng.randint(40,440),rng.randint(40,320))]:
            roi=crop_box(cx,cy,8);labels,_=crop_labels(roi,targets,sx,sy)
            if labels==[]:proposals.append(roi)
        for index,roi in enumerate(dict.fromkeys(tuple(r) for r in proposals)):
            labels,truth=crop_labels(roi,targets,sx,sy)
            if labels is None:continue
            x,y,w,h=roi;crop=image[y:y+h,x:x+w];pixel_hash=hashlib.sha256(crop.tobytes()).hexdigest()
            if pixel_hash in pixel_owners:
                require(pixel_owners[pixel_hash]==task['split'],'跨分组出现完全相同的ROI，请排查原片/分组，不能泄漏。');continue
            pixel_owners[pixel_hash]=task['split'];ident=task['id']+f'_r{index:02d}'
            image_rel=f'images/{task["split"]}/{ident}.png';label_rel=f'labels/{task["split"]}/{ident}.txt'
            write_image(destination/image_rel,crop);label=destination/label_rel;label.parent.mkdir(parents=True,exist_ok=True)
            label.write_text('\n'.join(labels)+ ('\n' if labels else ''),encoding='utf-8')
            rows.append(dict(id=ident,frame_id=task['id'],clip=task['clip'],frame=task['frame'],split=task['split'],
                exposure_us=task['exposure_us'],image=image_rel,label=label_rel,image_sha256=sha(destination/image_rel),
                label_sha256=sha(label),roi=list(roi),source_scale=[sx,sy],ground_truth=truth,
                human_review_sha256=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()))
    require(bool(rows),'审核后没有可用ROI，请补充标注。')
    train=[r for r in rows if r['split']=='train'];primary=[r for r in train if r['exposure_us']==2500]
    auxiliary=[r for r in train if r['exposure_us']!=2500];require(bool(primary),'训练集缺少2500us样本。')
    rng.shuffle(auxiliary);limit=round(len(primary)*(1-args.primary_ratio)/args.primary_ratio)
    selected=primary+auxiliary[:limit];rng.shuffle(selected);used={r['id'] for r in selected}
    for split in ['train','val','test']:
        active=selected if split=='train' else [r for r in rows if r['split']==split]
        require(sum(bool(r['ground_truth']) for r in active)>=5,f'{split}有效正例ROI少于5，请补标，不能开始训练。')
        require(sum(not r['ground_truth'] for r in active)>=3,f'{split}确认负例ROI少于3，请补充背景/干扰物标注。')
        for r in active:used.add(r['id'])
        (destination/f'{split}.txt').write_text(''.join((final_destination/r['image']).resolve().as_posix()+'\n' for r in active),encoding='utf-8')
    for row in rows:row['selected']=row['id'] in used
    data=dict(path=str(final_destination.resolve()),train='train.txt',val='val.txt',test='test.txt',names=['dart_target'],kpt_shape=[5,3],flip_idx=[0,3,4,1,2])
    (destination/'data.yaml').write_text(yaml.safe_dump(data,allow_unicode=True,sort_keys=False),encoding='utf-8')
    save(destination/'manifest.json',rows)
    fingerprint={str(f.relative_to(destination)):sha(f) for f in destination.rglob('*') if f.is_file()}
    ready=dict(ready=True,review_file_sha256=sha(work/'reviews.json'),project_sha256=sha(work/'project.json'),
        source_tasks_sha256=sha(work/'tasks.json'),dataset_files=fingerprint,
        original_frames_by_split=dict(collections.Counter(r['split'] for r in records if annotations[r['id']]['status']=='approved')),
        selected_training_exposures=dict(collections.Counter(str(r['exposure_us']) for r in selected)),
        dataset_roi_counts=dict(collections.Counter(r['split'] for r in rows if r['selected'])),
        primary_ratio_requested=args.primary_ratio,test_target_exposure_available=False,seed=args.seed)
    destination.rename(final_destination)
    save(work/'DATASET_READY.json',ready);status_data(work)
    print(json.dumps(ready|{'dataset_files':f'{len(fingerprint)} files'},ensure_ascii=False,indent=2))

def ready_dataset(work):
    work,p=project(work);state=status_data(work)
    if state['pending'] or state['missing_images']:raise HumanRequired('HUMAN_ACTION_REQUIRED：必须由用户完成所有人工审核/排除，禁止自动填充负例。')
    require((work/'DATASET_READY.json').is_file(),'请先运行 build。');ready=load(work/'DATASET_READY.json')
    require(ready['ready'] and ready['review_file_sha256']==sha(work/'reviews.json') and ready['project_sha256']==sha(work/'project.json') and ready['source_tasks_sha256']==sha(work/'tasks.json'),'审核/配置已变更，需重新检查和构建数据集。')
    for name,digest in ready['dataset_files'].items():require(sha(work/'dataset'/name)==digest,'数据集文件发生变化：'+name)
    require(sha(p['weights'])==p['weights_sha256'],'初始模型权重已改变。')
    return work,p,ready
def load_model(path):
    from ultralytics import YOLO
    model=YOLO(str(path));require(model.task=='pose' and model.names=={0:'dart_target'},'模型必须为单类 dart_target 的Pose。')
    require(list(model.model.model[-1].kpt_shape)==[5,3],'模型必须保留[5,3]关键点结构。');return model

def train(args):
    work,p,ready=ready_dataset(args.work);require(re.fullmatch(r'[A-Za-z0-9_-]+',args.name) is not None,'name仅允许英文、数字、下划线、连字符。')
    source=Path(p['weights']) if args.stage==1 else work/f'runs/{args.name}_stage1/weights/best.pt'
    require(source.is_file(),'缺少本阶段初始化权重：'+str(source));run_name=f'{args.name}_stage{args.stage}'
    require(not (work/'runs'/run_name).exists(),'该训练输出已存在，请换name，保留已有实验。')
    stage=load(BASE/f'configs/stage{args.stage}.json');config=load(BASE/'configs/common.json')|stage
    config.update(model=str(source),data=str(work/'dataset/data.yaml'),project=str(work/'runs'),name=run_name,
        device=args.device,batch=args.batch,workers=args.workers,seed=args.seed,amp=args.device not in ['cpu','mps'])
    if args.dry_run:print(json.dumps(dict(training_started=False,config=config,ready=True),ensure_ascii=False,indent=2));return
    os.environ['YOLO_CONFIG_DIR']=str(work/'ultralytics_settings');os.environ['WANDB_MODE']='disabled';os.environ['MPLCONFIGDIR']=str(work/'matplotlib')
    import torch
    if args.device not in ['cpu','mps']:require(torch.cuda.is_available(),'CUDA不可用；请安装匹配GPU的PyTorch，不能自动转CPU长时间训练。')
    from ultralytics import settings
    settings.update({k:False for k in ['sync','wandb','mlflow','clearml','comet','dvc','neptune'] if k in settings})
    model=load_model(source);initial_hash=sha(source)
    report=dict(status='training',configuration=config,initial_sha256=initial_hash,versions=versions(),dataset_ready_sha256=sha(work/'DATASET_READY.json'))
    save(work/f'{run_name}_report.json',report);kwargs=dict(config);kwargs.pop('model')
    model.train(**kwargs)
    require(sha(source)==initial_hash,'初始权重发生意外变化。')
    report.update(status='complete',best=str(model.trainer.best),last=str(model.trainer.last),epochs_completed=model.trainer.epoch+1,
        note='best.pt按Ultralytics fitness产生；需再看2500us验证集的中心误差与背景错误。')
    save(work/f'{run_name}_report.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))

def evaluate(args):
    import statistics
    work,p,ready=ready_dataset(args.work);output=Path(args.output).resolve();require(not output.exists(),'评估输出已存在。')
    os.environ.setdefault('YOLO_CONFIG_DIR',str(work/'ultralytics_settings'));model=load_model(args.weights)
    rows=[r for r in load(work/'dataset/manifest.json') if r['selected'] and r['split']==args.split]
    predictions=model.predict([str(work/'dataset'/r['image']) for r in rows],imgsz=320,conf=args.threshold,
        iou=.45,device=args.device,batch=8,stream=True,verbose=False,rect=False)
    samples=[]
    for row,result in zip(rows,predictions):
        point=None;score=None
        if len(result.boxes):
            best=int(result.boxes.conf.argmax());score=float(result.boxes.conf[best])
            if float(result.keypoints.conf[best,0])>=.35:point=result.keypoints.xy[best,0].cpu().tolist()
        truth=row['ground_truth'];error=None;diameter=None
        if point is not None:
            x,y,w,h=row['roi'];sx,sy=row['source_scale'];native=[(point[0]+x)/sx,(point[1]+y)/sy]
            if truth:
                nearest=min(truth,key=lambda t:math.dist(native,t['center']));error=math.dist(native,nearest['center']);diameter=nearest['diameter']
        if diameter is None and truth:diameter=truth[0]['diameter']
        samples.append(dict(id=row['id'],clip=row['clip'],frame_id=row['frame_id'],exposure_us=row['exposure_us'],positive=bool(truth),
            output=point is not None,score=score,error_native_px=error,diameter_native_px=diameter,
            hit=error is not None and error<=max(4,diameter/2),strict4px=error is not None and error<=4))
    require(len(samples)==len(rows),'预测数量不匹配。')
    def metrics(items):
        positives=[r for r in items if r['positive']];negative=[r for r in items if not r['positive']]
        errors=sorted(r['error_native_px'] for r in positives if r['hit'])
        return dict(rois=len(items),unique_source_frames=len({r['frame_id'] for r in items}),positive_rois=len(positives),
            lamp_tolerance_hits=sum(r['hit'] for r in positives),strict4px_hits=sum(r['strict4px'] for r in positives),
            background_rois=len(negative),background_positive=sum(r['output'] for r in negative),
            matched_error_p50=statistics.median(errors) if errors else None,matched_error_p95=errors[min(len(errors)-1,math.ceil(.95*len(errors))-1)] if errors else None)
    report=dict(weights=str(Path(args.weights).resolve()),weights_sha256=sha(args.weights),split=args.split,threshold=args.threshold,
        scope='人工ROI图像级诊断；同帧多个裁剪并非独立样本，不是完整视频识别率。val为2500us；test为1000us回归，缺少2500us独立测试。',
        overall=metrics(samples),by_exposure={str(e):metrics([r for r in samples if r['exposure_us']==e]) for e in sorted({r['exposure_us'] for r in samples})},
        by_size={name:metrics([r for r in samples if r['positive'] and lo<r['diameter_native_px']<=hi]) for name,lo,hi in [('le5',0,5),('6to8',5,8),('9to32',8,32),('33to128',32,128),('gt128',128,1e9)]},samples=samples)
    save(output,report);print(json.dumps(report['overall'],ensure_ascii=False,indent=2))

def calibration(args):
    import cv2,numpy as np
    work,p,ready=ready_dataset(args.work);require(20<=args.count<=100,'配套Pulsar2准备脚本支持20--100张校准图。')
    dest=Path(args.output).resolve();require(not dest.exists(),'校准输出已存在。')
    rows=[r for r in load(work/'dataset/manifest.json') if r['selected'] and r['split']=='train'];rng=random.Random(20261111);rng.shuffle(rows)
    # Round-robin by target exposure / presence / tiny size to cover different inputs.
    groups=collections.defaultdict(list)
    for r in rows:
        tiny=bool(r['ground_truth']) and min(t['diameter'] for t in r['ground_truth'])<=8
        groups[(r['exposure_us']==2500,bool(r['ground_truth']),tiny)].append(r)
    selected=[]
    primary=[r for r in rows if r['exposure_us']==2500];other=[r for r in rows if r['exposure_us']!=2500]
    for pool,quota in [(primary,round(.8*args.count)),(other,args.count-round(.8*args.count))]:
        strata=collections.defaultdict(list)
        for r in pool:strata[(bool(r['ground_truth']),bool(r['ground_truth']) and min(t['diameter'] for t in r['ground_truth'])<=8)].append(r)
        while len(pool) and quota>0:
            progressed=False
            for key in strata:
                if strata[key] and quota>0:selected.append(strata[key].pop());quota-=1;progressed=True
            if not progressed:break
    used={r['id'] for r in selected}
    selected.extend(r for r in rows if r['id'] not in used and len(selected)<args.count)
    require(len(selected)==args.count,'训练ROI不足以生成所需校准图。');dest.mkdir(parents=True)
    for i,r in enumerate(selected):
        image=read_image(work/'dataset'/r['image']);h,w=image.shape[:2];gain=min(320/w,320/h);rw=round(w*gain);rh=round(h*gain)
        left=round((320-rw)/2-.1);top=round((320-rh)/2-.1);prepared=np.full((320,320,3),114,dtype=np.uint8)
        prepared[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR);write_image(dest/f'{i:03d}_{r["id"]}.png',prepared)
    save(dest/'manifest.json',dict(split='train',letterbox=114,images=[r['id'] for r in selected],count=len(selected),
        exposure_counts=dict(collections.Counter(str(r['exposure_us']) for r in selected))))
    print('校准图已准备：'+str(dest))

def export(args):
    work,p,ready=ready_dataset(args.work);destination=Path(args.output).resolve();require(not destination.exists(),'导出目录已存在。')
    destination.mkdir(parents=True);source=Path(args.weights).resolve();copied=destination/'model.pt';shutil.copy2(source,copied)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(work/'ultralytics_settings'));model=load_model(copied)
    onnx=model.export(format='onnx',imgsz=320,dynamic=False,simplify=True,opset=17,nms=False)
    save(destination/'export_manifest.json',dict(source_weights_sha256=sha(source),onnx=str(onnx),onnx_sha256=sha(onnx),
        versions=versions(),contract=dict(task='pose',classes=['dart_target'],kpt_shape=[5,3],center_only=True,input=320)))

def export_web(args):
    work,_=project(args.work)
    destination=Path(args.output).expanduser().resolve()
    require(not destination.exists() and not destination.is_symlink(),'导出目录已存在。')
    _,internal_tasks=_web_task_index(work)
    done=reviews(work);hashes=load(work/'frame_hashes.json')
    require(isinstance(done,dict),'reviews.json格式不正确。')
    require(isinstance(hashes,dict),'frame_hashes.json格式不正确。')
    pending=[]
    for task in internal_tasks.values():
        ident=task['id'];clip=task['clip'];frame=task['frame']
        web_id=task.get('web_task_id',f'c{clip}_f{frame:06d}')
        if done.get(ident):continue
        image=task.get('image')
        require(isinstance(image,str) and image.lower().endswith('.png'),'待审核任务必须引用serve使用的PNG：'+ident)
        source=frame_path(work,task)
        require(source.is_file(),'待审核图片缺失：'+ident)
        require(hashes.get(ident)==sha(source),'待审核图片哈希不匹配：'+ident)
        width=task['width'];height=task['height'];exposure_us=task.get('exposure_us')
        require(type(exposure_us) is int and exposure_us>=0,'任务图像尺寸或曝光值无效：'+ident)
        reasons=task.get('reasons')
        require(isinstance(reasons,list) and all(isinstance(reason,str) for reason in reasons),'任务原因格式不正确：'+ident)
        public_metadata={}
        if 'source' in task:
            source_metadata=task['source']
            require(isinstance(source_metadata,dict),'任务source格式不正确：'+ident)
            source_fields={'source_date':'date','aircraft':'aircraft','flight_index':'flight_index',
                'run_alias':'run_alias','source_ns':'source_ns','time_s':'time_s'}
            for public_field,source_field in source_fields.items():
                if source_field in source_metadata:public_metadata[public_field]=source_metadata[source_field]
        if 'exposure_source' in task:
            exposure_source=task['exposure_source']
            require(isinstance(exposure_source,str) and bool(exposure_source),'任务exposure_source格式不正确：'+ident)
            public_metadata['exposure_source']=exposure_source
        pending.append(dict(task_id=web_id,clip=clip,frame_index=frame,image=source,width=width,height=height,
            exposure_us=exposure_us,reason='; '.join(reasons),public_metadata=public_metadata))
    ffmpeg=shutil.which('ffmpeg') if pending else None
    require(not pending or ffmpeg,'找不到 ffmpeg；请先安装 FFmpeg 并加入 PATH。')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{destination.name}.',dir=destination.parent) as temporary:
        stage=Path(temporary);images=stage/'images';images.mkdir()
        manifest_tasks=[]
        for task in pending:
            relative=f"images/{task['task_id']}.jpg";target=stage/relative
            command=[ffmpeg,'-nostdin','-hide_banner','-v','error','-threads','2','-i',str(task['image']),
                '-frames:v','1','-map_metadata','-1','-c:v','mjpeg','-q:v','2','-threads','2',str(target)]
            subprocess.run(command,check=True)
            require(target.is_file() and target.stat().st_size>=3,'FFmpeg未生成JPEG：'+task['task_id'])
            with target.open('rb') as image_file:require(image_file.read(3)==b'\xff\xd8\xff','FFmpeg输出不是JPEG：'+task['task_id'])
            manifest_task=dict(task_id=task['task_id'],clip=task['clip'],frame_index=task['frame_index'],
                image=relative,width=task['width'],height=task['height'],exposure_us=task['exposure_us'],reason=task['reason'])
            manifest_task.update(task['public_metadata'])
            manifest_tasks.append(manifest_task)
        save(stage/'manifest.json',dict(version=1,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),tasks=manifest_tasks))
        stage.rename(destination)
    print('网页标注任务已导出：'+str(destination))
def doctor(args):
    report=versions();report['ffmpeg']=shutil.which('ffmpeg');report['ffprobe']=shutil.which('ffprobe')
    if args.check_model:
        import torch
        report['cuda_available']=torch.cuda.is_available();report['cuda_version']=torch.version.cuda
        report['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        report['model_contract_valid']=load_model(args.check_model) is not None
    print(json.dumps(report,ensure_ascii=False,indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('doctor');a.add_argument('--check-model')
    a=sub.add_parser('init');a.add_argument('--work',default='work');g=a.add_mutually_exclusive_group(required=True);g.add_argument('--videos');g.add_argument('--mapping')
    a.add_argument('--weights');a.add_argument('--allow-reencoded',action='store_true');a.add_argument('--limit-per-clip',type=int,default=0)
    for command in ['extract','status','serve','build','train','evaluate','calibration','export','export-web','import-web']:
        a=sub.add_parser(command);a.add_argument('--work',default='work')
        if command=='serve':a.add_argument('--port',type=int,default=8765);a.add_argument('--open',action='store_true')
        if command=='import-web':
            a.add_argument('--annotations',required=True);a.add_argument('--include-unsure',action='store_true')
        if command=='build':a.add_argument('--primary-ratio',type=float,default=.8);a.add_argument('--seed',type=int,default=20261111)
        if command=='train':
            a.add_argument('--stage',type=int,required=True,choices=[1,2]);a.add_argument('--name',default='green_v6');a.add_argument('--device',default='0');a.add_argument('--batch',type=int,default=16);a.add_argument('--workers',type=int,default=0);a.add_argument('--seed',type=int,default=20261111);a.add_argument('--dry-run',action='store_true')
        if command=='evaluate':a.add_argument('--weights',required=True);a.add_argument('--split',choices=['val','test'],default='val');a.add_argument('--output',required=True);a.add_argument('--threshold',type=float,default=.3);a.add_argument('--device',default='0')
        if command=='calibration':a.add_argument('--count',type=int,default=100);a.add_argument('--output',required=True)
        if command=='export':a.add_argument('--weights',required=True);a.add_argument('--output',required=True)
        if command=='export-web':a.add_argument('--output',required=True)
    args=p.parse_args()
    handlers={'doctor':doctor,'init':init,'extract':extract,'status':status,'serve':serve,'build':build,
        'train':train,'evaluate':evaluate,'calibration':calibration,'export':export,'export-web':export_web,'import-web':import_web}
    try:handlers[args.command](args)
    except HumanRequired as e:print(str(e),file=sys.stderr);return 3
    except (KitError,FileNotFoundError,subprocess.CalledProcessError,json.JSONDecodeError) as e:print('ERROR: '+str(e),file=sys.stderr);return 2
    return 0
if __name__=='__main__':sys.exit(main())
