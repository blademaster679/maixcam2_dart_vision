#!/usr/bin/env python3
"""Offline asynchronous timing and observation accounting, not accuracy labels."""
from pathlib import Path
import argparse,collections,csv,importlib.util,json,statistics
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('metrics_reference',ROOT/'tools/full180_v6/analyze.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
def analyze(root):
 jobs={};groups=collections.defaultdict(list)
 for folder in sorted((root/'results').glob('async*clip*')):
  if not (folder/'feed.csv').exists():continue
  assert (folder/'exit_code').read_text().strip()=='0'
  b=read(folder/'business.json');replay=read(folder/'replay.json');command=read(root/(folder.name+'_COMMAND.json'))
  assert not b['failed'] and not replay['failed']
  seconds=replay['feed_wall_ms']/1000;vision=list(rows(folder/'measurements.jsonl'));models=list(rows(folder/'models.jsonl'))
  assert len(vision)==b['vision_frames'] and len(models)==b['model_completions']
  with (folder/'vision.csv').open() as f:timing=list(csv.DictReader(f))
  assert len(timing)==len(vision)
  work_ms=[(int(x['finished_us'])-int(x['started_us']))/1000 for x in timing]
  finish_age_ms=[(int(x['finished_us'])-int(x['received_us']))/1000 for x in timing]
  assert all(age>=work>=0 for age,work in zip(finish_age_ms,work_ms))
  ages=[];valid_ages=[];valid=0;source_ages=[]
  for t in rows(folder/'targets.jsonl'):
   if t['source_metadata_valid']:
    assert t['source_received_us']<=t['timestamp_us']
    source_ages.append((t['timestamp_us']-t['source_received_us'])/1000)
   if t.get('position_source_received_us',0):
    assert t['green']['measurement_age_us']==t['timestamp_us']-t['position_source_received_us']
    ages.append(t['green']['measurement_age_us']/1000)
    if t['valid']:valid_ages.append(ages[-1])
   valid+=bool(t['valid'])
  d={'variant':command['variant'],'seconds':seconds,'feed_hz':replay['submitted_frames']/seconds,
     'processed_hz':len(vision)/seconds,'model_result_hz':len(models)/seconds,
     'model_position_applied_hz':sum(x.get('position_applied',False) for x in models)/seconds,
     'model_rejected':b['model_rejected_stale_or_generation'],
     'model_misses_identity_retained':sum(x.get('identity_retained',False) for x in models),
     'full_search_calls':sum(x['search_ran'] for x in vision),
     'crop_reuse_calls':sum(x.get('model_crop_reused',False) for x in vision),
     'current_position_observation_hz':sum(x['target'].get('position_source_received_us',0)==x['source_us'] for x in vision)/seconds,
     'output_hz':b['control_outputs']/seconds,'valid_outputs_not_accuracy':valid,
     'vision_work_ms':reference.distribution(work_ms),
     'image_to_vision_done_ms':reference.distribution(finish_age_ms),
     'output_processed_frame_age_ms':reference.distribution(source_ages),
     'output_measurement_age_ms':reference.distribution(ages),
     'valid_output_measurement_age_ms':reference.distribution(valid_ages),
     'stage_ms':{k:reference.distribution([x[k] for x in vision]) for k in ('search_ms','convert_ms','detection_ms')},
     'model_inference_ms':reference.distribution([x['inference_ms'] for x in models]),
     'source_window':[replay['source_first_frame'],replay['source_last_frame']],
     'peak_rss_kib':replay['peak_rss_kib'],'drop_accounting':b}
  jobs[folder.name]=d;clip=folder.name.split('clip')[-1];groups[(clip,d['variant'])].append(d)
 summary={}
 for clip in ('31','32','33'):
  summary[clip]={}
  for variant in ('baseline','optimized'):
   values=groups[(clip,variant)]
   if not values:continue
   summary[clip][variant]={'trials':len(values)}
   for field in ('processed_hz','model_result_hz','model_position_applied_hz','current_position_observation_hz'):
    summary[clip][variant][field]={'mean':statistics.mean(x[field] for x in values),'trials':[x[field] for x in values]}
 result={'complete':len(jobs)==12,'limits':['Cached input: capture and decode excluded from timed feed.',
   'Valid output and measurement counts are NOT recognition accuracy.','Repeated windows are engineering performance trials.'],
   'jobs':jobs,'summary':summary}
 (root/'ASYNC_AB.json').write_text(json.dumps(result,indent=2)+'\n')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'artifacts/competition_opt_20261117');a=p.parse_args()
 result=analyze(a.root);print(json.dumps({'complete':result['complete'],'summary':result['summary']},indent=2))
