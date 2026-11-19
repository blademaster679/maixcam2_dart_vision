#!/usr/bin/env python3
"""Recompute frozen-label accuracy and paired old/new results (stdlib only)."""
from pathlib import Path
import argparse,collections,importlib.util,json,math
spec=importlib.util.spec_from_file_location('reference_metrics',Path(__file__).resolve().parents[1]/'full180_v6/analyze.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
def analyze(root,partial=False):
 metrics=reference.analyze(root,partial)
 baseline=read(root/'BASELINE_METRICS.json')
 old={x['id']:x for x in read(root/'BASELINE_REVIEWED_STREAMS.json')['final_gate']}
 new=read(root/'REVIEWED_STREAMS.json')['final_gate']
 labels={x['id']:x for x in read(root/'HUMAN_LABELS.json')}
 paired=collections.defaultdict(lambda:collections.defaultdict(list))
 for n in new:
  o=old[n['id']];e=str(labels[n['id']]['exposure_us'])
  assert n['positive']==o['positive']
  if n['positive']:
   if n['hit'] and not o['hit']:paired[e]['recovered_positive'].append(n['id'])
   if o['hit'] and not n['hit']:paired[e]['lost_positive'].append(n['id'])
  else:
   if n['valid'] and not o['valid']:paired[e]['new_false_positive'].append(n['id'])
   if o['valid'] and not n['valid']:paired[e]['removed_false_positive'].append(n['id'])
 checks={};model_only={};async_ablation={}
 for c in metrics['clips']:
  folder=root/'results'/('full_clip'+c)
  events={x['source_sequence']:x for x in rows(folder/'models.jsonl')}
  count=0;positives=0;unknown=0;current_model=0;predictions=0
  by_frame={x['frame']:x for x in labels.values() if x['clip']==int(c)}
  reviewed=[]
  for f in rows(folder/'measurements.jsonl'):
   t=f['target'];g=t['green'];assert t['position_only_tracking']
   assert t['position_source_received_us']<=f['source_us']
   if t['position_source_received_us']:
    assert g['measurement_age_us']==f['source_us']-t['position_source_received_us']
    assert g['predicted']==(g['measurement_age_us']>0)
   if t['valid'] and not f['traditional']['valid']:
    count+=1
    if not g['size_valid']:unknown+=1
    if g['predicted']:predictions+=1
    else:
     assert t['position_measurement_from_model'] and t['position_source_sequence']==f['sequence']
     current_model+=1
     label=by_frame.get(f['sequence']-1)
     if label:reviewed.append(reference.sample(label,dict(valid=True,x=g['center_x'],y=g['center_y'])))
   event=events.get(f['sequence'])
   if event and event['position_applied']:
    assert event['accepted'] and event['valid'];positives+=1
  checks[c]={'position_source_and_prediction_consistent':True,'positive_model_positions_applied':positives}
  model_only[c]={'all_source_output_frames_without_traditional':count,'unknown_size_outputs':unknown,
    'current_model_measurement_outputs_without_traditional':current_model,'predicted_outputs_without_current_traditional':predictions,
    'human_reviewed_current_model_subset':reference.counts(reviewed),'reviewed_samples':reviewed}
 for folder in sorted((root/'results').glob('async_*')):
  if not (folder/'replay.json').exists():continue
  replay=read(folder/'replay.json');business=read(folder/'business.json')
  assert (folder/'exit_code').read_text().strip()=='0' and not replay['failed'] and not business['failed']
  seconds=replay['feed_wall_ms']/1000
  commands=read(root/(folder.name+'_COMMAND.json'))
  events=list(rows(folder/'models.jsonl'))
  async_ablation[folder.name]={'config_sha256':commands['config_sha256'],'seconds':seconds,
   'source_first_frame':replay['source_first_frame'],'source_last_frame':replay['source_last_frame'],
   'submitted_hz':replay['submitted_frames']/seconds,'processed_hz':business['vision_frames']/seconds,
   'model_results_hz':business['model_completions']/seconds,'model_submissions':business['model_submissions'],
   'model_rejected':business['model_rejected_stale_or_generation'],
   'model_accepted_hz':sum(x['accepted'] for x in events)/seconds,
   'model_position_applied_hz':sum(x.get('position_applied',False) for x in events)/seconds,
   'output_hz':business['control_outputs']/seconds}
 causes=collections.defaultdict(collections.Counter)
 for f in read(root/'FAILURES.json'):
  label=labels[f['id']];model=f.get('model');e=str(label['exposure_us'])
  if not f['positive']:cause='negative_false_positive'
  elif model is None:cause='no_current_model_invocation'
  else:
   x,y,w,h=model['roi'];covered=any(x<=t['center'][0]<x+w and y<=t['center'][1]<y+h for t in label['targets'])
   good_model=any(math.dist(t['center'],[model['x'],model['y']])<=max(4,max(t['bbox'][2]-t['bbox'][0],t['bbox'][3]-t['bbox'][1])/2) for t in label['targets'])
   if not covered:cause='model_roi_missed_target'
   elif not model['valid']:cause='model_rejected_inside_roi'
   elif not good_model:cause='model_selected_wrong_position'
   elif not f['valid']:cause='model_correct_but_final_gate_invalid'
   else:cause='model_correct_but_final_position_error'
  causes[e][cause]+=1
 result={'complete':metrics['complete'],'exposures':{},'paired_changes':paired,'source_time_checks':checks,'model_only_contribution':model_only,'failure_causes':causes,'async_comparison':async_ablation}
 for e in metrics['exposures']:
  result['exposures'][e]={'before':baseline['exposures'][e]['final_gate'],'after':metrics['exposures'][e]['final_gate']}
 (root/'COMPARISON.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]/'artifacts/model_position_unthrottled_20261117');p.add_argument('--partial',action='store_true');a=p.parse_args()
 d=analyze(a.root,a.partial);print(json.dumps({'complete':d['complete'],'exposures':d['exposures']},indent=2))
