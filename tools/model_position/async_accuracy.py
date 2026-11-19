#!/usr/bin/env python3
"""Evaluate causal output against exact labeled INPUT frames, without interpolation."""
from pathlib import Path
import argparse,bisect,collections,csv,importlib.util,json
spec=importlib.util.spec_from_file_location('reference_metrics',Path(__file__).resolve().parents[1]/'full180_v6/analyze.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
def config_values(p):
 return dict(line.split('=',1) for raw in p.read_text().splitlines()
  if (line:=raw.strip()) and not line.startswith('#') and '=' in line)
def invalid_causes(t,config):
 if t is None:return ['no_output_in_frame_interval']
 g=t['green'];causes=[]
 if not g['valid']:causes.append('position_unconfirmed_or_expired')
 if not t['model_confirmed']:causes.append('model_identity_not_fresh')
 if g['predicted']:
  if g['measurement_age_us']>int(config['control.prediction_max_age_ms'])*1000:
   causes.append('prediction_age_exceeded')
  if g['missed_frames']>int(config['control.prediction_max_frames']):
   causes.append('prediction_miss_budget_exceeded')
 assert bool(t['valid'])==(not causes), 'output gate differs from recorded configuration'
 return causes
def analyze(root):
 protocol=read(root/'ASYNC_REVIEW_PROTOCOL.json')
 labels={(x['clip'],x['frame']):x for x in read(root/'HUMAN_LABELS.json')}
 groups=collections.defaultdict(list);jobs={}
 for index,window in enumerate(protocol['windows']):
  for kind in ('before','after'):
   name=f'async_review_{index}_{kind}';folder=root/'results'/name
   config_names=protocol.get('configs',['identity_33ms','position_unlimited'])
   config=config_values(root/(config_names[0 if kind=='before' else 1]+'.conf'))
   assert (folder/'exit_code').read_text().strip()=='0'
   replay=read(folder/'replay.json');assert not replay['failed']
   assert replay['source_first_frame']==window['start_frame'] and replay['source_last_frame']==window['start_frame']+89
   with (folder/'feed.csv').open() as f:feed=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
   targets=list(rows(folder/'targets.jsonl'));times=[x['timestamp_us'] for x in targets]
   assert all(b>a for a,b in zip(times,times[1:]))
   samples=[];missing=0
   for i,f in enumerate(feed):
    label=labels.get((window['clip'],f['source_frame']))
    if label is None:continue
    start=f['received_us'];end=feed[i+1]['received_us'] if i+1<len(feed) else start+5556
    # Latest output strictly inside the period where this exact source image
    # is the newest available input. Never use a subsequent-frame output.
    lo=bisect.bisect_left(times,start);hi=bisect.bisect_left(times,end)
    t=targets[hi-1] if hi>lo else None
    if t is None:missing+=1
    if t and t.get('source_metadata_valid'):
     assert t['source_received_us']<=t['timestamp_us']
     assert t.get('position_source_received_us',0)<=t['timestamp_us']
    p={'valid':bool(t and t['valid']),'x':t['green']['center_x'] if t else 0,'y':t['green']['center_y'] if t else 0}
    s=reference.sample(label,p);s.update(instance_sequence=f['sequence'],source_loop=f['source_loop'],
      output_timestamp_us=t['timestamp_us'] if t else None,input_timestamp_us=start,
      measurement_source_sequence=t.get('position_source_sequence',t.get('source_sequence',0)) if t else None,
      invalid_causes=invalid_causes(t,config),
      position_state=t['green']['state'] if t else None,
      measurement_age_us=t['green']['measurement_age_us'] if t else None,
      missed_observation_frames=t['green']['missed_frames'] if t else None)
    samples.append(s);groups[(str(label['exposure_us']),kind)].append(s)
   jobs[name]={'window':window,'counts_repeated_instances':reference.counts(samples),
      'distinct_human_frames':sorted({x['id'] for x in samples}),'no_output_intervals':missing,'samples':samples}
 result={'protocol':protocol,'limits':['Selected historical failure/transition cases, not independent or representative of all video.',
     'Repeated cache loops include discontinuities; repeated instances are not additional human labels.',
     'No truth interpolation. Output is compared to current input frame, not its older model/measurement source.',
     'Latest-input-image reference, not continuous ground truth at the output timestamp; within-frame timing offset remains.'],
    'jobs':jobs,'exposures':{}}
 for e in ('2500','3000'):
  result['exposures'][e]={kind:{'counts_repeated_instances':reference.counts(groups[(e,kind)]),
   'distinct_human_frames':sorted({x['id'] for x in groups[(e,kind)]}),
   'positive_invalid_gate_counts_nonexclusive':dict(collections.Counter(cause for s in groups[(e,kind)]
       if s['positive'] and not s['valid'] for cause in s['invalid_causes']))} for kind in ('before','after')}
 (root/'ASYNC_REVIEW_METRICS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]/'artifacts/model_position_unthrottled_20261117');a=p.parse_args()
 d=analyze(a.root);print(json.dumps(d['exposures'],indent=2))
