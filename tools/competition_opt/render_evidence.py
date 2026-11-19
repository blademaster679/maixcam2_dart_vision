"""Render exact-source evidence; white marks always come from approved human labels."""
from pathlib import Path
import collections,hashlib,json,zipfile
import cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/competition_opt_20261117'
OLD=ROOT/'artifacts/model_position_unthrottled_20261117'
VIDEOS=ROOT/'artifacts/full180_v6_20261117/inputs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def rows(root,relative):
 path=root/relative
 if path.is_file():
  with path.open() as stream:
   for line in stream:yield json.loads(line)
 else:
  # Baseline raw traces are retained once, in the verified complete bundle.
  archive=ROOT/'artifacts/archive'/(root.name+'.zip')
  with zipfile.ZipFile(archive) as bundle:
   with bundle.open(root.name+'/'+relative) as stream:
    for line in stream:yield json.loads(line)
c=read(OUT/'COMPARISON.json');labels={x['id']:x for x in read(OUT/'HUMAN_LABELS.json')}
selected={}
for changes in c['paired_changes'].values():
 for kind,ids in changes.items():
  for clip in (31,32,33):
   matches=sorted((x for x in ids if labels[x]['clip']==clip),key=lambda x:labels[x]['frame'])
   if matches:selected[matches[0]]=kind
for name,kind in [('clip31_f005400','near_field_performance_window'),('clip33_f005400','async_review_window'),
                  ('clip31_f007875','historical_crop_context_case')]:selected.setdefault(name,kind)
frames=collections.defaultdict(set)
for name in selected:frames[labels[name]['clip']].add(labels[name]['frame'])
traces={};events={}
for clip,wanted in frames.items():
 for mode,root in [('before',OLD),('after',OUT)]:
  for row in rows(root,f'results/full_clip{clip}/measurements.jsonl'):
   index=row['sequence']-1
   if index in wanted:traces[(clip,index,mode)]=row
  for row in rows(root,f'results/full_clip{clip}/models.jsonl'):
   index=row['source_sequence']-1
   if index in wanted:events[(clip,index,mode)]=row
 assert sha(VIDEOS/f'clip{clip}.mp4')==read(OUT/'BOARD_INPUTS.json')[f'inputs/clip{clip}.mp4']['sha256']
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
folder=OUT/'evidence';folder.mkdir(exist_ok=True);manifest=[]
for name,kind in sorted(selected.items()):
 label=labels[name];clip=label['clip'];index=label['frame']
 cap=cv2.VideoCapture(str(VIDEOS/f'clip{clip}.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,index)
 ok,bgr=cap.read();position=cap.get(cv2.CAP_PROP_POS_FRAMES);cap.release()
 assert ok and abs(position-index-1)<.01
 base=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));canvas=Image.new('RGB',(2688,850),'#171717')
 for offset,mode in [(0,'before'),(1344,'after')]:
  image=base.copy();draw=ImageDraw.Draw(image);row=traces[(clip,index,mode)];t=row['target'];g=t['green'];model=events.get((clip,index,mode))
  def mark(x,y,color,radius):
   draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
   draw.line((x-radius,y,x+radius,y),fill=color,width=2);draw.line((x,y-radius,x,y+radius),fill=color,width=2)
  for target in label['targets']:
   draw.rectangle(tuple(target['bbox']),outline='white',width=2);mark(*target['center'],'white',12)
  a,b,w,h=row['roi'];draw.rectangle((a,b,a+w-1,b+h-1),outline='#c4a45a',width=2)
  if row['traditional']['valid']:mark(row['traditional']['x'],row['traditional']['y'],'#ff8c00',6)
  if model and model['valid']:mark(model['x'],model['y'],'#00ddff',9)
  if t['valid']:mark(g['center_x'],g['center_y'],'#ff44dd',16)
  canvas.paste(image,(offset,90));caption=ImageDraw.Draw(canvas)
  caption.text((offset+12,8),f'{name} | {mode} | {kind}',font=font,fill='white')
  caption.text((offset+12,34),f"Human positive={bool(label['targets'])}; final={t['valid']}; predicted={g['predicted']}",font=font,fill='white')
  caption.text((offset+12,59),'White: human   Orange: traditional   Cyan: model   Magenta: final   Gold: ROI',font=font,fill='white')
 path=folder/(name+'_'+kind+'.jpg');canvas.save(path,quality=93)
 manifest.append({'id':name,'kind':kind,'path':str(path.relative_to(OUT)),
  'exact_source_frame_verified':True,'human_label_unchanged':True,'scope':'synchronous reference comparison'})
(folder/'COMPARISON_IMAGES.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Rendered',len(manifest),'exact-frame comparison figures')
