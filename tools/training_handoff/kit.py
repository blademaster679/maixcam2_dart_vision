#!/usr/bin/env python3
"""Portable clip31--37 preparation, human review, training and image evaluation."""
from __future__ import annotations
import argparse,collections,contextlib,hashlib,http.server,importlib.metadata,json,math,os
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
        expression="select='"+'+'.join(f'eq(n,{r["frame"]})' for r in rows)+"'"
        with tempfile.TemporaryDirectory(prefix='extract_',dir=work) as directory:
            dest=Path(directory)
            command=['ffmpeg','-nostdin','-hide_banner','-v','error','-threads','2','-i',source['path'],
                '-vf',expression,'-vsync','0','-frames:v',str(len(rows)),'-map_metadata','-1','-threads','2',str(dest/'%06d.png')]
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
    require(row.get('origin')=='human_browser_ui','需要人工浏览器标注记录。')
    if row['status']=='excluded':
        require(bool(str(row.get('reason','')).strip()),'排除样本需要填写原因。');return
    require(isinstance(row.get('targets'),list) and isinstance(row.get('distractors',[]),list),'标注列表不合法。')
    require(row.get('kind') in ['positive','negative'],'需要明确选择正例或无目标。')
    require(bool(row['targets'])==(row['kind']=='positive'),'正负例与目标数量矛盾。')
    w,h=task['width'],task['height']
    def box_valid(box):
        return isinstance(box,list) and len(box)==4 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in box) and 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
    for target in row['targets']:
        box=target.get('bbox');point=target.get('center');require(box_valid(box),'目标框无效。')
        require(isinstance(point,list) and len(point)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in point),'请手动点选每个目标的中心。')
        require(box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3] and point[0]<w and point[1]<h,'中心必须位于框内和图像内。')
    for box in row.get('distractors',[]):require(box_valid(box),'干扰物框无效。')

def status_data(work):
    rows=tasks(work);done=reviews(work);hashes=load(work/'frame_hashes.json');pending=[];excluded=0;approved=0;missing=0
    for task in rows:
        if not frame_path(work,task).exists():missing+=1
        r=done.get(task['id'])
        if not r:pending.append(task['id']);continue
        validate_review(r,task)
        require(r.get('image_sha256')==hashes.get(task['id']),'图像已改变，旧审核无效：'+task['id'])
        if r['status']=='excluded':excluded+=1
        else:approved+=1
    state='NEEDS_FRAME_EXTRACTION' if missing else 'WAITING_FOR_HUMAN_ANNOTATION' if pending else 'ANNOTATIONS_REVIEWED'
    result=dict(state=state,total=len(rows),approved=approved,excluded=excluded,pending=len(pending),missing_images=missing,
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
                    data=reviews(work);data[ident]=value;save(work/'reviews.json',data)
                    with (work/'review_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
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
    for command in ['extract','status','serve','build','train','evaluate','calibration','export']:
        a=sub.add_parser(command);a.add_argument('--work',default='work')
        if command=='serve':a.add_argument('--port',type=int,default=8765);a.add_argument('--open',action='store_true')
        if command=='build':a.add_argument('--primary-ratio',type=float,default=.8);a.add_argument('--seed',type=int,default=20261111)
        if command=='train':
            a.add_argument('--stage',type=int,required=True,choices=[1,2]);a.add_argument('--name',default='green_v6');a.add_argument('--device',default='0');a.add_argument('--batch',type=int,default=16);a.add_argument('--workers',type=int,default=0);a.add_argument('--seed',type=int,default=20261111);a.add_argument('--dry-run',action='store_true')
        if command=='evaluate':a.add_argument('--weights',required=True);a.add_argument('--split',choices=['val','test'],default='val');a.add_argument('--output',required=True);a.add_argument('--threshold',type=float,default=.3);a.add_argument('--device',default='0')
        if command=='calibration':a.add_argument('--count',type=int,default=100);a.add_argument('--output',required=True)
        if command=='export':a.add_argument('--weights',required=True);a.add_argument('--output',required=True)
    args=p.parse_args()
    try:globals()[args.command](args)
    except HumanRequired as e:print(str(e),file=sys.stderr);return 3
    except (KitError,FileNotFoundError,subprocess.CalledProcessError,json.JSONDecodeError) as e:print('ERROR: '+str(e),file=sys.stderr);return 2
    return 0
if __name__=='__main__':sys.exit(main())
