"""Choose one placement per known physical sign, interpolate editing masks, audit truth protection."""
from pathlib import Path
import argparse,collections,json,math
import cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/competition_mask_sim_20261117'
def identity(clip,seed):
 c=seed['category']
 if 'rear' in c:return 'rear_door_marker'
 if 'stair' in c:return 'stair_door_marker'
 if 'other_doorway' in c:return 'other_door_marker'
 if clip==31 and seed['frame']<3300 and seed['x']<600:return 'left_wall_egress'
 return 'right_wall_egress'
def overlap(a,b):return max(a[0],b[0])<min(a[2],b[2]) and max(a[1],b[1])<min(a[3],b[3])
def main(clip):
 d=json.loads((OUT/f'point_masks_clip{clip}.json').read_text());step=d['step'];samples={}
 for key,groups in d['samples'].items():
  frame=int(key);options=collections.defaultdict(list)
  for group in groups:
   objects={identity(clip,d['seeds'][sid]) for sid in group['seeds']}
   for obj in objects:
    age=min(abs(d['seeds'][sid]['frame']-frame) for sid in group['seeds'] if identity(clip,d['seeds'][sid])==obj)
    options[obj].append((age,group))
  samples[frame]={obj:min(values,key=lambda x:x[0])[1] for obj,values in options.items()}
 masks=[]
 for frame in range(d['frames']):
  lo=frame//step*step;hi=lo+step;a=samples.get(lo,{});b=samples.get(hi,{})
  row=[]
  for obj in set(a)|set(b):
   if obj in a and obj in b:
    p,q=a[obj],b[obj];weight=(frame-lo)/step
    if math.hypot(p['x']-q['x'],p['y']-q['y'])>100:
     chosen=p if weight<.5 else q;x,y=chosen['x'],chosen['y'];radius=chosen['radius']
    else:x=p['x']*(1-weight)+q['x']*weight;y=p['y']*(1-weight)+q['y']*weight;radius=max(p['radius'],q['radius'])+3
   else:
    p=a.get(obj,b.get(obj))
    if obj in a and frame-lo>step/2 and hi<d['frames']:continue
    if obj in b and hi-frame>step/2:continue
    x,y,radius=p['x'],p['y'],p['radius']+3
   box=[max(0,math.floor((x-radius)/2)*2),max(0,math.floor((y-radius)/2)*2),
        min(1344,math.ceil((x+radius)/2)*2),min(760,math.ceil((y+radius)/2)*2)]
   if box[2]>box[0] and box[3]>box[1]:row.append({'object':obj,'box':box})
  masks.append({'frame':frame,'regions':sorted(row,key=lambda x:x['object'])})
 labels=[s for s in json.loads((ROOT/'artifacts/competition_opt_20261117/HUMAN_LABELS.json').read_text()) if s['clip']==clip]
 collisions=[]
 for label in labels:
  for mask in masks[label['frame']]['regions']:
   for target in label['targets']:
    if overlap(mask['box'],target['bbox']):collisions.append({'id':label['id'],'mask':mask,'target':target})
 missing=[]
 for seed in d['seeds']:
  if not any(m['box'][0]<=seed['x']<m['box'][2] and m['box'][1]<=seed['y']<m['box'][3] for m in masks[seed['frame']]['regions']):missing.append(seed)
 audit={'clip':clip,'frames':d['frames'],'masked_frames':sum(bool(x['regions']) for x in masks),
  'approved_positive_frames_checked':sum(bool(x['targets']) for x in labels),'approved_target_overlap_count':len(collisions),
  'overlaps':collisions,'visual_anchor_not_covered':missing,'visual_anchor_count':len(d['seeds']),
  'max_mask_area_fraction':max(sum((m['box'][2]-m['box'][0])*(m['box'][3]-m['box'][1]) for m in row['regions'])/(1344*760) for row in masks),
  'truth_policy':'Original approved labels unchanged. Projected/interpolated positions place video-edit masks only; they are not target truth.',
  'coverage_limit':'Automatic placement with visual-anchor/sampled-frame review; no claim that every unreviewed frame has independent human verification.'}
 (OUT/f'MASK_AUDIT_clip{clip}.json').write_text(json.dumps(audit,indent=2)+'\n')
 with (OUT/f'masks_clip{clip}.jsonl').open('w') as f:
  for row in masks:f.write(json.dumps(row,separators=(',',':'))+'\n')
 cap=cv2.VideoCapture(str(ROOT/d['source']));frames=list(range(0,d['frames'],900));font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
 for page,start in enumerate(range(0,len(frames),6)):
  canvas=Image.new('RGB',(1344,1230),'#222')
  for i,frame in enumerate(frames[start:start+6]):
   cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,bgr=cap.read();assert ok;im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(im)
   for region in masks[frame]['regions']:draw.rectangle(region['box'],outline='#ff3333',width=4)
   x=i%2*672;y=i//2*410;canvas.paste(im.resize((672,380)),(x,y+30));ImageDraw.Draw(canvas).text((x+5,y+5),f'clip{clip} frame{frame} proposed masks (red)',font=font,fill='white')
  canvas.save(OUT/'survey'/f'clip{clip}_final_masks_{page}.jpg',quality=95)
 cap.release();print(json.dumps({k:v for k,v in audit.items() if k not in ('overlaps','visual_anchor_not_covered')},indent=2))
 if collisions:raise SystemExit('Mask overlaps an approved target; inspect before encoding.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('clip',type=int,choices=(31,32,33));a=p.parse_args();main(a.clip)
