"""Same-frame measured-center diagnostics on frozen human labels; no predictions as truth."""
from pathlib import Path
import argparse,collections,importlib.util,json,math
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('reference',ROOT/'tools/full180_v6/analyze.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
def analyze(root):
 labels={(x['clip'],x['frame']):x for x in read(root/'HUMAN_LABELS.json')}
 groups=collections.defaultdict(lambda:collections.defaultdict(list));entries=[]
 for clip in (31,32,33):
  folder=root/'results'/f'full_clip{clip}'
  models={m['source_sequence']:m for m in rows(folder/'models.jsonl')}
  for f in rows(folder/'measurements.jsonl'):
   label=labels.get((clip,f['sequence']-1));m=models.get(f['sequence']);t=f['traditional']
   if not label or not m or not m['valid'] or not t['valid']:continue
   distance=math.dist([m['x'],m['y']],[t['x'],t['y']])
   if distance>4:continue
   measured={'traditional':t,'model':m,'same_frame_average':{
    'valid':True,'x':(t['x']+m['x'])/2,'y':(t['y']+m['y'])/2}}
   samples={k:ref.sample(label,p) for k,p in measured.items()}
   for k,s in samples.items():groups[str(label['exposure_us'])][k].append(s)
   entries.append({'id':label['id'],'distance_px':distance,'samples':samples})
 old={x['id']:x for x in read(root/'BASELINE_REVIEWED_STREAMS.json')['final_gate']}
 new=read(root/'REVIEWED_STREAMS.json')['final_gate'];paired={}
 for exposure in (2500,3000):
  selected=[n for n in new if labels[(n['clip'],n['frame'])]['exposure_us']==exposure and n['hit'] and old[n['id']]['hit']]
  paired[str(exposure)]={'same_both_hit_frame_count':len(selected),
   'before_error':ref.distribution([old[n['id']]['error'] for n in selected]),
   'after_error':ref.distribution([n['error'] for n in selected]),
   'after_minus_before_error':ref.distribution([n['error']-old[n['id']]['error'] for n in selected])}
 result={'limits':['Raw centers on identical source frames; only frames with two valid centers within 4px.',
  'Selected subset, not whole-video recall; averaging here is measured position, not a new human label.',
  'Paired final errors use only frames hit by both complete replay versions.'],
  'same_frame_subset':{e:{k:ref.counts(v) for k,v in g.items()} for e,g in groups.items()},
  'same_frame_samples':entries,'paired_final_errors':paired}
 (root/'FUSION_DIAGNOSTICS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'artifacts/competition_opt_20261117');a=p.parse_args()
 d=analyze(a.root);print(json.dumps(d['paired_final_errors'],indent=2))
