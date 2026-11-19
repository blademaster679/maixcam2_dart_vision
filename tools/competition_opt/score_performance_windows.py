"""Additional human-label diagnostic in the preselected timing windows, no new truth."""
from pathlib import Path
import argparse,bisect,collections,csv,importlib.util,json
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('async_reference',ROOT/'tools/model_position/async_accuracy.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
def analyze(root):
 labels={(x['clip'],x['frame']):x for x in read(root/'HUMAN_LABELS.json')}
 jobs={};groups=collections.defaultdict(list)
 for folder in sorted((root/'results').glob('async*clip*')):
  if not (folder/'feed.csv').exists():continue
  command=read(root/(folder.name+'_COMMAND.json'));variant=command['variant'];clip=int(folder.name.split('clip')[-1])
  config=ref.config_values(root/(variant+'.conf'))
  with (folder/'feed.csv').open() as f:feed=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
  targets=list(rows(folder/'targets.jsonl'));times=[t['timestamp_us'] for t in targets]
  assert all(b>a for a,b in zip(times,times[1:]));samples=[]
  for i,frame in enumerate(feed):
   label=labels.get((clip,frame['source_frame']))
   if label is None:continue
   start=frame['received_us'];end=feed[i+1]['received_us'] if i+1<len(feed) else start+5556
   lo=bisect.bisect_left(times,start);hi=bisect.bisect_left(times,end);t=targets[hi-1] if hi>lo else None
   p={'valid':bool(t and t['valid']),'x':t['green']['center_x'] if t else 0,'y':t['green']['center_y'] if t else 0}
   s=ref.reference.sample(label,p);s.update(source_loop=frame['source_loop'],instance_sequence=frame['sequence'],
    invalid_causes=ref.invalid_causes(t,config));samples.append(s);groups[(clip,variant)].append(s)
  jobs[folder.name]={'counts_repeated_instances':ref.reference.counts(samples),
   'distinct_human_frames':sorted({s['id'] for s in samples}),'samples':samples}
 summary={str(c):{v:{'counts_repeated_instances':ref.reference.counts(groups[(c,v)]),
  'distinct_human_frames':sorted({s['id'] for s in groups[(c,v)]})} for v in ('baseline','optimized')} for c in (31,32,33)}
 result={'limits':['Secondary diagnostic on preselected performance windows, not an independent accuracy test.',
  'Existing exact human labels only. No model, tracker or interpolation used as truth.',
  'Repeated loops/trials do not increase independent sample count. Clip32 timing window has no approved frame labels.',
  'Uses latest available input frame, with residual within-frame timing mismatch.'],
  'jobs':jobs,'summary':summary}
 (root/'PERFORMANCE_WINDOW_ACCURACY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'artifacts/competition_opt_20261117');a=p.parse_args()
 result=analyze(a.root);print(json.dumps(result['summary'],indent=2))
