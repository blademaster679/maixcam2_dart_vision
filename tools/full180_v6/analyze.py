#!/usr/bin/env python3
"""Standard-library recomputation against frozen, exact human frame labels."""
from pathlib import Path
import argparse,collections,csv,hashlib,json,math,statistics
OUT=Path(__file__).resolve().parents[2]/'artifacts/full180_v6_20261117'

def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:
        for line in f:yield json.loads(line)
def q(values,p):
    if not values:return None
    v=sorted(values);i=(len(v)-1)*p;a=int(i);b=min(a+1,len(v)-1)
    return v[a]+(v[b]-v[a])*(i-a)
def distribution(v):
    return dict(n=len(v),mean=statistics.mean(v) if v else None,p50=q(v,.5),p95=q(v,.95),max=max(v) if v else None)
def point(g):return {'valid':g['valid'],'x':g['center_x'],'y':g['center_y']}
def sample(label,p):
    positive=bool(label['targets']);valid=p['valid'];error=tolerance=None
    if positive and valid:
        t=min(label['targets'],key=lambda t:math.hypot(t['center'][0]-p['x'],t['center'][1]-p['y']))
        error=math.dist(t['center'],[p['x'],p['y']]);b=t['bbox'];tolerance=max(4,(max(b[2]-b[0],b[3]-b[1]))/2)
    return dict(id=label['id'],clip=label['clip'],frame=label['frame'],positive=positive,valid=valid,
                x=p['x'],y=p['y'],error=error,tolerance=tolerance,hit=error is not None and error<=tolerance,
                strict=error is not None and error<=4)
def counts(samples):
    pos=[s for s in samples if s['positive']];neg=[s for s in samples if not s['positive']]
    hits=sum(s['hit'] for s in pos);strict=sum(s['strict'] for s in pos);fp=sum(s['valid'] for s in neg)
    return dict(reviewed=len(samples),positive=len(pos),negative=len(neg),hits=hits,misses=len(pos)-hits,
                recall=hits/len(pos) if pos else None,strict4px_hits=strict,strict4px_recall=strict/len(pos) if pos else None,
                negative_false_positives=fp,negative_false_positive_rate=fp/len(neg) if neg else None,
                no_output_misses=sum(not s['valid'] for s in pos),wrong_location_misses=sum(s['valid'] and not s['hit'] for s in pos),
                matched_error_p50=q([s['error'] for s in pos if s['hit']],.5),matched_error_p95=q([s['error'] for s in pos if s['hit']],.95))

def analyze(root,partial=False):
    lock=read(root/'REPLAY_PROTOCOL_LOCK.json');labels=read(root/'HUMAN_LABELS.json')
    assert hashlib.sha256((root/'HUMAN_LABELS.json').read_bytes()).hexdigest()==lock['selected_labels_sha256']
    assert len(labels)==463 and all(x['origin']=='human_browser_ui' and x['status']=='approved' for x in labels)
    assert len({(x['clip'],x['frame']) for x in labels})==463
    output={'protocol':lock,'clips':{},'exposures':{},'async':{},'complete':True}
    samples=collections.defaultdict(list);failures=[]
    for c in (31,32,33):
        folder=root/'results'/f'full_clip{c}'
        if not (folder/'summary.json').exists():
            if not partial:raise RuntimeError('Missing completed clip '+str(c))
            output['complete']=False;continue
        summary=read(folder/'summary.json');assert (folder/'exit_code').read_text().strip()=='0'
        assert summary['frames']==lock['frames'][str(c)] and summary['stride']==1
        assert 'dart_target_pose_vnpu.axmodel' in (folder/'process.log').read_text()
        human={x['frame']:x for x in labels if x['clip']==c};groups=collections.defaultdict(list)
        models={e['source_sequence']-1:e for e in rows(folder/'models.jsonl')}
        assert len(models)==summary['model_completions']
        seen=set();previous=None;jumps=[];coverage=0;rawvalid=0;modelconfirmed=0
        for index,row in enumerate(rows(folder/'measurements.jsonl')):
            assert row['sequence']==index+1
            assert row['source_us']==1000000+round(index*1000000/180)
            if index in models:assert models[index]['source_us']==row['source_us']
            t=row['target'];g=t['green'];assert not t['safe_for_control'] and not t['angles_valid']
            rawvalid+=row['traditional']['valid'];modelconfirmed+=t['model_confirmed']
            final=dict(valid=t['valid'],x=g['center_x'],y=g['center_y'])
            if previous and previous['valid'] and final['valid']:
                distance=math.dist([final['x'],final['y']],[previous['x'],previous['y']])
                if distance>20:jumps.append({'frame':index,'distance':distance,'reviewed':index in human})
            previous=final
            if index not in human:continue
            seen.add(index);label=human[index]
            roi=row['roi'];coverage+=bool(label['targets']) and any(roi[0]<=t['center'][0]<roi[0]+roi[2] and roi[1]<=t['center'][1]<roi[1]+roi[3] for t in label['targets'])
            streams={'traditional_current':row['traditional'],'tracker_prior_prediction':point(row['prior_prediction']),
                     'green_posterior':point(g),'final_gate':final}
            if index in models:
                m=models[index];streams['model_current_when_scheduled']=dict(valid=m['valid'],x=m['x'],y=m['y'])
            for name,p in streams.items():
                s=sample(label,p);groups[name].append(s);samples[name].append(s)
                if name=='final_gate' and ((s['positive'] and not s['hit']) or (not s['positive'] and s['valid'])):
                    failures.append(dict(**s,roi=roi,traditional=row['traditional'],model=models.get(index),green=g))
        assert index+1==summary['frames'] and seen==set(human)
        output['clips'][str(c)]={'exposure_us':lock['exposures_us'][str(c)],'summary':summary,
            'metrics':{k:counts(v) for k,v in groups.items()},'reviewed_positive_roi_covered':coverage,
            'traditional_current_valid_all_unreviewed_included':rawvalid,'model_confirmed_all_unreviewed_included':modelconfirmed,
            'unreviewed_jumps_not_ground_truth':{'over20px_count':len(jumps),'largest':sorted(jumps,key=lambda x:-x['distance'])[:12]}}
    for exposure,clips in ((2500,(31,33)),(3000,(32,))):
        output['exposures'][str(exposure)]={name:counts([s for s in values if s['clip'] in clips]) for name,values in samples.items()}
    for c in (31,32,33):
        folder=root/'results'/f'async_clip{c}'
        if not (folder/'replay.json').exists():continue
        replay=read(folder/'replay.json');business=read(folder/'business.json')
        assert not replay['failed'] and not business['failed'] and replay['npu_included']
        assert (folder/'exit_code').read_text().strip()=='0'
        seconds=replay['feed_wall_ms']/1000
        frames=list(rows(folder/'measurements.jsonl'));models=list(rows(folder/'models.jsonl'))
        metadata={x['sequence']:x for x in frames}
        assert len(frames)==business['vision_frames'] and len(models)==business['model_completions']
        assert all(e['source_sequence'] in metadata for e in models)
        timings={name:distribution([x[name] for x in frames]) for name in ('search_ms','convert_ms','detection_ms')}
        model_ages=[];source_ages=[];valid_outputs=0
        for t in rows(folder/'targets.jsonl'):
            if t.get('source_metadata_valid'):
                source_ages.append((t['timestamp_us']-t['source_received_us'])/1000)
                if t.get('model_source_received_us'):model_ages.append((t['timestamp_us']-t['model_source_received_us'])/1000)
            valid_outputs+=t['valid']
        output['async'][str(c)]={'source_window':[replay['source_first_frame'],replay['source_last_frame']],
            'repeat_loops':replay['source_loops'],'duration_seconds':seconds,'feed_fps':replay['submitted_frames']/seconds,
            'processed_fps':business['vision_frames']/seconds,'model_completed_hz':len(models)/seconds,
            'output_hz':business['control_outputs']/seconds,'valid_outputs_not_accuracy':valid_outputs,
            'drop_accounting':business,'stage_ms':timings,'model_ms':distribution([e['inference_ms'] for e in models]),
            'output_source_age_ms':distribution(source_ages),'output_model_source_age_ms':distribution(model_ages),
            'roi_width_counts':dict(collections.Counter(x['roi'][2] for x in frames)),
            'peak_rss_kib':replay['peak_rss_kib'],'hardware_capture_included':False,'decode_in_timed_feed':False}
    (root/'METRICS.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    (root/'REVIEWED_STREAMS.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2)+'\n')
    (root/'FAILURES.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2)+'\n')
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=OUT);p.add_argument('--partial',action='store_true');a=p.parse_args()
    report=analyze(a.root,a.partial)
    print(json.dumps({'complete':report['complete'],'exposures':report['exposures'],'async':{k:{a:v[a] for a in ('processed_fps','model_completed_hz','output_hz')} for k,v in report['async'].items()}},ensure_ascii=False,indent=2))
