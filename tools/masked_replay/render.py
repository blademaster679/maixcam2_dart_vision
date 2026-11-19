"""Render a bounded set of failure images with explicit measurement provenance."""
from pathlib import Path
import argparse,collections,csv,hashlib,json,math
import cv2
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]


def read(p):return json.loads(p.read_text())
def extract(path,index):
    cap=cv2.VideoCapture(str(path));cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,frame=cap.read();position=cap.get(cv2.CAP_PROP_POS_FRAMES);cap.release()
    assert ok and abs(position-index-1)<.01,(path,index,position)
    return Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))


def render_performance(out):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    dest=out/'evidence';dest.mkdir(exist_ok=True);manifest=[]
    for clip in (32,33):
        folder=out/f'results/async_before_clip{clip}'
        if not (folder/'feed.csv').exists():continue
        with (folder/'feed.csv').open() as f:feed={int(x['sequence']):x for x in csv.DictReader(f)}
        masks=[json.loads(line)['regions'] for line in (ROOT/f'artifacts/competition_mask_sim_20261117/masks_clip{clip}.jsonl').open()]
        chosen=None
        for line in (folder/'measurements.jsonl').open():
            row=json.loads(line);i=int(feed[row['sequence']]['source_frame']);g=row['target']['green']
            if row['target']['valid'] and int(feed[row['sequence']]['source_loop'])>=2 and any(
                r['box'][0]<=g['center_x']<r['box'][2] and r['box'][1]<=g['center_y']<r['box'][3] for r in masks[i]):
                chosen=(row,i);break
        if chosen is None:continue
        row,index=chosen;g=row['target']['green'];original=extract(ROOT/f'recordings/maixcam2/replay_sources_20261117/clip{clip}.mp4',index)
        masked=extract(ROOT/f'recordings/maixcam2/competition_masked_20261117/clip{clip}_competition_masked.mp4',index)
        draw=ImageDraw.Draw(original)
        for r in masks[index]:draw.rectangle(tuple(r['box']),outline='orange',width=2)
        x,y=g['center_x'],g['center_y'];draw.ellipse((x-16,y-16,x+16,y+16),outline='magenta',width=3)
        canvas=Image.new('RGB',(1600,610),'#161616');caption=ImageDraw.Draw(canvas)
        caption.text((12,10),f'clip{clip} frame{index} | original high-rate tracking in background edit region',font=font,fill='white')
        caption.text((12,38),'Magenta: actual valid tracked center | orange: moving background masks',font=font,fill='white')
        caption.text((12,65),'Unreviewed timing-window frame: geometric diagnostic only, no new ground truth',font=font,fill='white')
        canvas.paste(original.resize((672,380)),(0,110));canvas.paste(masked.resize((672,380)),(672,110))
        left=max(0,min(1280,int(x)-32));top=max(0,min(696,int(y)-32))
        canvas.paste(original.crop((left,top,left+64,top+64)).resize((256,256)),(1344,110))
        path=dest/f'performance_background_clip{clip}.jpg';canvas.save(path,quality=94)
        manifest.append({'clip':clip,'frame':index,'unmasked_measurement':row,'path':str(path.relative_to(out)),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'scope':'Background overlap diagnostic, not an accuracy label.'})
    (dest/'PERFORMANCE_BACKGROUND_IMAGES.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Rendered',len(manifest),'performance-background diagnostics')
    observation=out/'NEARFIELD_ROI_OBSERVATION.json'
    if observation.exists():
        data=read(observation);frame=extract(ROOT/'recordings/maixcam2/competition_masked_20261117/clip32_competition_masked.mp4',data['source_frame'])
        a=data['cold_start_same_source_instances'][0]['roi'];b=data['continuous']['model']['roi']
        canvas=Image.new('RGB',(1450,560),'#161616');caption=ImageDraw.Draw(canvas)
        caption.text((12,10),'clip32 frame3607 | same masked frame, different acquisition history',font=font,fill='white')
        caption.text((12,38),'Orange: cold search96px -> no model center | cyan: continuous track384px -> model center',font=font,fill='white')
        caption.text((12,66),'No human label for this frame; this is crop-response evidence, not an accuracy score',font=font,fill='white')
        full=frame.copy();draw=ImageDraw.Draw(full)
        for box,color in [(a,'orange'),(b,'cyan')]:
            x,y,w,h=box;draw.rectangle((x,y,x+w-1,y+h-1),outline=color,width=3)
        m=data['continuous']['model'];x,y=m['x'],m['y'];draw.ellipse((x-10,y-10,x+10,y+10),outline='cyan',width=3)
        canvas.paste(full.resize((672,380)),(0,120))
        for box,left,label in [(a,680,'Cold search:96px'),(b,1068,'Continuous:384px')]:
            x,y,w,h=box;canvas.paste(frame.crop((x,y,x+w,y+h)).resize((380,380)),(left,120))
            caption.text((left,96),label,font=font,fill='white')
        caption.text((12,514),'Both crops use the same V6 model, fixed320 input and unchanged thresholds',font=font,fill='white')
        canvas.save(dest/'nearfield_roi_comparison.jpg',quality=94)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'artifacts/masked_replay_20261118')
    p.add_argument('--performance-only',action='store_true')
    a=p.parse_args();out=a.root.resolve()
    render_performance(out)
    if a.performance_only:return
    diagnosis=read(out/'FAILURE_DIAGNOSIS.json')
    labels={x['id']:x for x in read(out/'HUMAN_LABELS.json')}
    selected={}
    for e in (2500,3000):
        groups=collections.defaultdict(list)
        for d in diagnosis['failures']:
            if d['exposure_us']==e:groups[d['category']].append(d)
        for category,values in sorted(groups.items()):
            # Earliest and median occurrence; bounded evidence, not cherry-picked scores.
            for d in (values[0],values[len(values)//2]):selected[d['id']]=d
    paired=read(out/'COMPARISON.json')['paired_changes']
    streams=read(out/'REVIEWED_STREAMS.json')
    reviewed={x['id']:x for x in streams['final_gate']}
    before={x['id']:x for x in read(out/'BASELINE_REVIEWED_STREAMS.json')['final_gate']}
    models={x['id']:x for x in streams['model_current_when_scheduled']}
    for changes in paired.values():
        for category in ('recovered_positive','lost_positive','removed_false_positive','new_false_positive'):
            if changes.get(category):
                name=changes[category][0]
                selected.setdefault(name,{'id':name,'clip':labels[name]['clip'],'frame':labels[name]['frame'],
                    'category':category,'score':reviewed[name],'human_targets':labels[name]['targets']})
    if 'clip31_f003690' in reviewed:
        name='clip31_f003690';label=labels[name]
        selected.setdefault(name,{'id':name,'clip':31,'frame':3690,'category':'edge_model_only_recovery',
                                  'score':reviewed[name],'human_targets':label['targets']})
    for name,kind in [('clip31_f003600','edge_negative_review'),('clip31_f003645','edge_negative_review'),
                      ('clip33_f005400','continuous_cache_comparison')]:
        if name in reviewed:
            label=labels[name];selected.setdefault(name,{'id':name,'clip':label['clip'],'frame':label['frame'],
                'category':kind,'score':reviewed[name],'human_targets':label['targets']})
    for exposure in (2500,3000):
        candidates=[n for n,s in reviewed.items() if labels[n]['exposure_us']==exposure and s['positive'] and
                    s['valid'] and not s['strict'] and n in models and models[n]['strict']]
        for name in sorted(candidates)[:2]:
            label=labels[name];selected.setdefault(name,{'id':name,'clip':label['clip'],'frame':label['frame'],
                'category':'strict4px_filter_regression','score':reviewed[name],'human_targets':label['targets']})
    for name,score in reviewed.items():
        if score['positive'] and score['valid'] and not score['strict']:
            label=labels[name];selected.setdefault(name,{'id':name,'clip':label['clip'],'frame':label['frame'],
                'category':'strict4px_center_error','score':score,'human_targets':label['targets']})
    frames=collections.defaultdict(set)
    for d in selected.values():frames[d['clip']].add(d['frame'])
    traces={};events={}
    for clip,wanted in frames.items():
        folder=out/f'results/full_clip{clip}'
        for line in (folder/'measurements.jsonl').open():
            row=json.loads(line);index=row['sequence']-1
            if index in wanted:traces[(clip,index)]=row
        for line in (folder/'models.jsonl').open():
            row=json.loads(line);index=row['source_sequence']-1
            if index in wanted:events[(clip,index)]=row
    folder=out/'evidence';folder.mkdir(exist_ok=True);manifest=[]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    for name,d in sorted(selected.items()):
        clip,index=d['clip'],d['frame'];row=traces[(clip,index)];m=events.get((clip,index));g=row['target']['green']
        masked=extract(ROOT/f'recordings/maixcam2/competition_masked_20261117/clip{clip}_competition_masked.mp4',index)
        original=extract(ROOT/f'recordings/maixcam2/replay_sources_20261117/clip{clip}.mp4',index)
        prior_draw=ImageDraw.Draw(original)
        for target in d['human_targets']:prior_draw.rectangle(tuple(target['bbox']),outline='white',width=2)
        old=before[name]
        if old['valid']:
            x,y=old['x'],old['y'];prior_draw.ellipse((x-16,y-16,x+16,y+16),outline='magenta',width=3)
        annotation=masked.copy();draw=ImageDraw.Draw(annotation)
        def mark(x,y,color,radius=10):
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
            draw.line((x-radius,y,x+radius,y),fill=color,width=2)
            draw.line((x,y-radius,x,y+radius),fill=color,width=2)
        for target in d['human_targets']:
            draw.rectangle(tuple(target['bbox']),outline='white',width=2);mark(*target['center'],'white',14)
        x,y,w,h=row['roi'];draw.rectangle((x,y,x+w-1,y+h-1),outline='#ffbb55',width=2)
        if m:
            x,y,w,h=m['roi'];draw.rectangle((x,y,x+w-1,y+h-1),outline='#00aaff',width=2)
            if m['valid']:mark(m['x'],m['y'],'#00ffff',10)
        if row['traditional']['valid']:mark(row['traditional']['x'],row['traditional']['y'],'orange',6)
        if row['target']['valid']:mark(g['center_x'],g['center_y'],'magenta',18)
        canvas=Image.new('RGB',(2016,565),'#161616');caption=ImageDraw.Draw(canvas)
        caption.text((12,8),name+' | '+d['category'],font=font,fill='white')
        caption.text((12,35),'White: human | orange: current traditional | cyan: current model | magenta: valid final',font=font,fill='white')
        caption.text((12,62),f"Human positive={bool(d['human_targets'])} | final valid={row['target']['valid']} | predicted={g['predicted']} | state={g['state']}",font=font,fill='white')
        canvas.paste(original.resize((672,380)),(0,120));canvas.paste(annotation.resize((672,380)),(672,120))
        caption.text((12,96),'Original input + unmasked final',font=font,fill='white');caption.text((684,96),'Masked input with actual outputs',font=font,fill='white')
        cx,cy=(m['x'],m['y']) if m and m['valid'] else (g['center_x'],g['center_y'])
        if not (0<=cx<1344 and 0<=cy<760):cx,cy=672,380
        left=max(0,min(1184,int(cx)-80));top=max(0,min(600,int(cy)-80))
        zoom=annotation.crop((left,top,left+160,top+160)).resize((380,380))
        canvas.paste(zoom,(1344,120));caption.text((1356,96),'Output region (160px crop)',font=font,fill='white')
        if d['human_targets']:
            tx,ty=d['human_targets'][0]['center'];lx=max(0,min(1280,int(tx)-32));ly=max(0,min(696,int(ty)-32))
            canvas.paste(masked.crop((lx,ly,lx+64,ly+64)).resize((256,256)),(1750,120))
            caption.text((1750,386),'Human region 64px',font=font,fill='white')
        path=folder/(name+'.jpg');canvas.save(path,quality=93)
        manifest.append({'id':name,'category':d['category'],'path':str(path.relative_to(out)),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_index_verified':True,
            'human_label_origin':labels[name]['origin'],'scope':'Synchronous reference diagnostic; no invented truth.'})
    (folder/'IMAGES.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Rendered',len(manifest),'failure/change images')


if __name__=='__main__':main()
