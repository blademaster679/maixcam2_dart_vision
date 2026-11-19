"""Audit every asynchronous output's provenance and accounting, independently of labels."""
from pathlib import Path
import argparse,csv,importlib.util,json,math
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('async_reference',ROOT/'tools/model_position/async_accuracy.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
def analyze(root):
 manifest=read(root/'STAGED_SHA256.json');jobs={}
 for folder in sorted((root/'results').glob('async*')):
  if not (folder/'feed.csv').exists():continue
  command=read(root/(folder.name+'_COMMAND.json'));variant=command['variant']
  assert command['binary_sha256']==manifest[variant+'_replay']
  assert command['config_sha256']==manifest[variant+'.conf']
  config=ref.config_values(root/(variant+'.conf'))
  b=read(folder/'business.json');r=read(folder/'replay.json')
  assert not b['failed'] and not r['failed'] and (folder/'exit_code').read_text().strip()=='0'
  assert b['received']==r['submitted_frames']==b['slot_replaced']+b['slot_taken']+b['shutdown_discarded']
  assert b['slot_taken']==b['vision_frames']+b['scheduled_skipped']
  with (folder/'feed.csv').open() as f:feed={int(x['sequence']):x for x in csv.DictReader(f)}
  frames={x['sequence']:x for x in rows(folder/'measurements.jsonl')}
  models={x['source_sequence']:x for x in rows(folder/'models.jsonl')}
  assert len(feed)==r['submitted_frames'] and len(frames)==b['vision_frames'] and len(models)==b['model_completions']
  assert set(frames)<=set(feed) and set(models)<=set(frames)
  for seq,frame in frames.items():assert frame['source_us']==int(feed[seq]['received_us'])
  for seq,model in models.items():assert model['source_us']==frames[seq]['source_us']
  count=fused=valid=0
  for t in rows(folder/'targets.jsonl'):
   count+=1;valid+=t['valid'];ref.invalid_causes(t,config)
   if not t['source_metadata_valid']:continue
   assert t['source_sequence'] in frames and t['source_received_us']<=t['timestamp_us']
   source=t.get('position_source_received_us',0)
   if source:
    assert t['green']['measurement_age_us']==t['timestamp_us']-source
    assert source==frames[t['position_source_sequence']]['source_us']
   if t.get('position_measurement_fused',False):
    seq=t['position_source_sequence'];m=models[seq];traditional=frames[seq]['traditional']
    assert m['position_applied'] and m['valid'] and traditional['valid']
    assert math.dist([m['x'],m['y']],[traditional['x'],traditional['y']])<=4.00001
    fused+=1
   if t['model_confirmed']:assert 0<=t['timestamp_us']-t['model_source_received_us']<=100000
   if t['valid'] and t['green']['predicted']:
    assert t['green']['measurement_age_us']<=35000 and t['green']['missed_frames']<=2
  assert count==b['control_outputs']
  jobs[folder.name]={'outputs':count,'valid_outputs_not_accuracy':valid,'outputs_with_last_measurement_fused':fused,
   'source_provenance_and_gate_checks_passed':True,'frame_accounting_passed':True}
 result={'passed':len(jobs)==24,'expected_jobs':24,'jobs':jobs,
  'scope':'all performance and six-window review runs; checks source binding, raw fusion inputs, expiration and exact frame accounting'}
 (root/'ASYNC_PROTOCOL_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'artifacts/competition_opt_20261117');a=p.parse_args()
 d=analyze(a.root);print('Async protocol checks:',d['passed'],'jobs:',len(d['jobs']))
