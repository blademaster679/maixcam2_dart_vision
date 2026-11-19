"""Recompute masked/unmasked comparisons; all accuracy truth remains human labels."""
from pathlib import Path
import argparse,collections,csv,hashlib,importlib.util,json,math

ROOT=Path(__file__).resolve().parents[2]


def load_tool(relative):
    spec=importlib.util.spec_from_file_location('masked_'+Path(relative).stem,ROOT/'tools'/relative)
    tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool);return tool


ref=load_tool('full180_v6/analyze.py')
position=load_tool('model_position/analyze.py')
async_ref=load_tool('model_position/async_accuracy.py')


def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as stream:
        for line in stream:yield json.loads(line)
def save(root,name,value):(root/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def covered(roi,p):return roi[0]<=p[0]<roi[0]+roi[2] and roi[1]<=p[1]<roi[1]+roi[3]
def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def performance_scene_diagnostics(root):
    masks={c:[json.loads(line)['regions'] for line in (ROOT/'artifacts/competition_mask_sim_20261117'/f'masks_clip{c}.jsonl').open()]
           for c in (31,32,33)}
    jobs={}
    for folder in sorted((root/'results').glob('async*clip*')):
        if not (folder/'feed.csv').is_file():continue
        clip=int(folder.name.split('clip')[-1]);state=collections.Counter();valid=in_mask=search=total=0;sizes=[]
        with (folder/'feed.csv').open() as f:feed={int(x['sequence']):int(x['source_frame']) for x in csv.DictReader(f)}
        for row in rows(folder/'measurements.jsonl'):
            t=row['target'];g=t['green'];regions=masks[clip][feed[row['sequence']]]
            state[g['state']]+=1;total+=1;valid+=bool(t['valid']);search+=row['search_ran'];sizes.append(row['roi'][2])
            in_mask+=t['valid'] and any(r['box'][0]<=g['center_x']<r['box'][2] and r['box'][1]<=g['center_y']<r['box'][3] for r in regions)
        jobs[folder.name]={'processed_frames':total,'states':dict(state),'global_search_calls':search,
            'mean_traditional_roi_side_px':sum(sizes)/len(sizes),'valid_processed_outputs':valid,
            'valid_processed_centers_inside_edit_regions':in_mask,
            'note':'Geometric overlap with edited background regions; not a substitute for human accuracy labels.'}
    return jobs


def async_failure_sources(root):
    """Distinguish cache-loop discontinuities from ordinary measurement age."""
    import csv
    labels={x['id']:x for x in read(root/'HUMAN_LABELS.json')}
    reviewed=read(root/'ASYNC_REVIEW_METRICS.json')['jobs']
    timing=read(root/'PERFORMANCE_WINDOW_ACCURACY.json')['jobs']
    jobs={};groups=collections.defaultdict(collections.Counter)
    for name,info in {**reviewed,**timing}.items():
        folder=root/'results'/name
        with (folder/'feed.csv').open() as f:feed={int(x['sequence']):{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)}
        order=list(feed);next_feed={a:feed[b] for a,b in zip(order,order[1:])}
        output=list(rows(folder/'targets.jsonl'));times=[t['timestamp_us'] for t in output]
        import bisect
        details=[]
        for sample in info['samples']:
            if not sample['positive'] or sample['hit']:continue
            f=feed[sample['instance_sequence']];following=next_feed.get(f['sequence'])
            end=following['received_us'] if following else f['received_us']+5556
            lo=bisect.bisect_left(times,f['received_us']);hi=bisect.bisect_left(times,end)
            t=output[hi-1] if hi>lo else None
            assert sample['valid']==bool(t and t['valid'])
            src=feed.get(t.get('position_source_sequence',0)) if t else None
            item={'id':sample['id'],'input_frame':f['source_frame'],'input_loop':f['source_loop'],
                'input_sequence':f['sequence'],'valid':bool(t and t['valid']),'error_px':sample['error'],
                'position_source_frame':src['source_frame'] if src else None,
                'position_source_loop':src['source_loop'] if src else None,
                'position_measurement_age_ms':t['green']['measurement_age_us']/1000 if t else None,
                'uses_previous_cache_loop_measurement':bool(src and src['source_loop']!=f['source_loop']),
                'invalid_causes':sample['invalid_causes'],'output':t}
            details.append(item)
            key='masked' if ('_after' in name or 'before' not in name) else 'unmasked'
            counter=groups[key]
            counter['positive_miss_instances']+=1
            counter['using_previous_cache_loop_measurement']+=item['uses_previous_cache_loop_measurement']
            counter['no_output_interval']+=t is None
            counter['valid_wrong_location']+=bool(t and t['valid'])
        jobs[name]={'positive_failure_instances':len(details),'details':details}
    result={'jobs':jobs,'totals_across_diagnostic_suites_not_unique_samples':{k:dict(v) for k,v in groups.items()},
            'limits':['The same human frame can occur in two suites and many loops; do not sum as independent labels.',
                      'Previous-loop measurement is a proven source discontinuity; its numerical contribution to error is not separately measured.']}
    save(root,'ASYNC_FAILURE_SOURCES.json',result);return result


def add_filter_diagnostics(root):
    streams=read(root/'REVIEWED_STREAMS.json');labels={x['id']:x for x in read(root/'HUMAN_LABELS.json')}
    model={x['id']:x for x in streams['model_current_when_scheduled']}
    result=read(root/'FUSION_DIAGNOSTICS.json');paired={}
    for exposure in (2500,3000):
        chosen=[x for x in streams['final_gate'] if labels[x['id']]['exposure_us']==exposure and x['positive'] and
                x['valid'] and x['id'] in model and model[x['id']]['valid']]
        paired[str(exposure)]={'same_frames':len(chosen),
            'current_model_error_px':ref.distribution([model[x['id']]['error'] for x in chosen]),
            'filtered_final_error_px':ref.distribution([x['error'] for x in chosen]),
            'current_model_strict4px_hits':sum(model[x['id']]['strict'] for x in chosen),
            'filtered_final_strict4px_hits':sum(x['strict'] for x in chosen),
            'filter_strict4px_regression_ids':[x['id'] for x in chosen if model[x['id']]['strict'] and not x['strict']],
            'filter_strict4px_improvement_ids':[x['id'] for x in chosen if x['strict'] and not model[x['id']]['strict']]}
    result['paired_current_model_vs_filtered_final']=paired
    result['limits'].append('Raw model/final error comparison uses identical human frames with both valid outputs; invalid final gates are excluded from this error-only subset and remain misses in formal metrics.')
    save(root,'FUSION_DIAGNOSTICS.json',result)


def add_log_health(root,audit):
    checked=0;fraction=0.;max_write=0
    for folder in sorted((root/'results').glob('async*')):
        if not (folder/'feed.csv').is_file():continue
        for name in ('measurements.jsonl','models.jsonl','targets.jsonl','vision.csv','motion.csv'):
            sidecar=folder/(name+'.io.json');info=read(sidecar)
            assert not info['failed'] and info['written_bytes']==(folder/name).stat().st_size
            assert info['high_water_bytes']<=info['capacity_bytes']
            checked+=1;fraction=max(fraction,info['high_water_bytes']/info['capacity_bytes']);max_write=max(max_write,info['max_write_us'])
    assert checked==120
    audit['asynchronous_log_health']={'files_checked':checked,'all_writes_complete':True,
        'maximum_buffer_high_water_fraction':fraction,'maximum_single_background_write_us':max_write,
        'note':'Background write time is not caller blocking time; no missing records or queue saturation observed.'}
    save(root,'ASYNC_PROTOCOL_VALIDATION.json',audit)


def diagnosis(root,clips=(31,32,33)):
    labels={(x['clip'],x['frame']):x for x in read(root/'HUMAN_LABELS.json')}
    old={s['id']:s for s in read(root/'BASELINE_REVIEWED_STREAMS.json')['final_gate']}
    scores={s['id']:s for s in read(root/'REVIEWED_STREAMS.json')['final_gate']}
    config=async_ref.config_values(root/'optimized.conf')
    categories=collections.defaultdict(collections.Counter);details=[];source_checks={};predicted={}
    for clip in clips:
        folder=root/'results'/f'full_clip{clip}';events={m['source_sequence']:m for m in rows(folder/'models.jsonl')}
        masks={m['frame']:m['regions'] for m in rows(ROOT/'artifacts/competition_mask_sim_20261117'/f'masks_clip{clip}.jsonl')}
        window=collections.deque(maxlen=24);seen=0;flags=collections.Counter()
        for f in rows(folder/'measurements.jsonl'):
            index=f['sequence']-1;seen+=1;t=f['target'];g=t['green'];m=events.get(f['sequence'])
            window.append({'frame':index,'roi':f['roi'],'search_ran':f['search_ran'],'traditional':f['traditional'],
                           'final':{'valid':t['valid'],'x':g['center_x'],'y':g['center_y'],'state':g['state']},'model':m})
            assert not t['safe_for_control'] and not t['angles_valid']
            if t['position_source_received_us']:
                assert g['measurement_age_us']==f['source_us']-t['position_source_received_us']
                assert g['predicted']==(g['measurement_age_us']>0)
            if m:
                assert m['source_us']==f['source_us']
                if m['position_applied']:assert m['accepted'] and m['valid']
            if t['position_measurement_fused'] and t['position_source_sequence']==f['sequence']:
                assert m and m['valid'] and f['traditional']['valid']
                assert math.dist([m['x'],m['y']],[f['traditional']['x'],f['traditional']['y']])<=4.0001
            label=labels.get((clip,index))
            if label is None:continue
            s=scores[label['id']];flags['reviewed']+=1;flags['predicted_final_valid']+=t['valid'] and g['predicted']
            flags['predicted_final_hits']+=s['hit'] and g['predicted']
            failure=(s['positive'] and not s['hit']) or (not s['positive'] and s['valid'])
            if not failure:continue
            category='negative_false_positive'
            rect=m['roi'] if m else f['roi']
            reference_point=[m['x'],m['y']] if m and m['valid'] else [rect[0]+rect[2]/2,rect[1]+rect[3]/2]
            target=min(label['targets'],key=lambda v:(not covered(rect,v['center']),math.dist(v['center'],reference_point))) if label['targets'] else None
            bbox_fraction=None;model_score=ref.sample(label,m) if m else None
            if target and m:
                a,b,w,h=m['roi'];bbox=target['bbox'];area=(bbox[2]-bbox[0])*(bbox[3]-bbox[1])
                bbox_fraction=intersection([a,b,a+w,b+h],bbox)/area
            if s['positive']:
                if m is None:category='no_current_model_invocation'
                elif not covered(m['roi'],target['center']):
                    category='model_roi_missed_target'
                elif not m['valid']:category='model_rejected_inside_roi'
                elif not model_score['hit']:category='model_wrong_position_inside_target_roi'
                elif not s['valid']:category='correct_model_but_final_gate_invalid'
                else:category='correct_model_but_filtered_center_outside_tolerance'
            subcategory=None
            if category=='model_roi_missed_target':
                if m and m['valid'] and m['position_applied']:
                    subcategory='current_model_keeps_other_location'
                elif f['prior_prediction']['valid'] and not f['search_ran']:
                    subcategory='tracking_roi_misses_target'
                else:subcategory='search_or_reacquisition_roi_elsewhere'
            if category=='negative_false_positive':
                subcategory='current_model_positive' if m and m['valid'] else 'retained_identity_or_prediction'
            mask_regions=masks[index]
            on_mask=any(r['box'][0]<=g['center_x']<r['box'][2] and r['box'][1]<=g['center_y']<r['box'][3] for r in mask_regions)
            rect=m['roi'] if m else f['roi'];a,b,w,h=rect
            overlap=sum(intersection([a,b,a+w,b+h],r['box']) for r in mask_regions)/(w*h)
            detail={'id':label['id'],'clip':clip,'frame':index,'exposure_us':label['exposure_us'],
                    'category':category,'subcategory':subcategory,'score':s,'unmasked_score':old[s['id']],
                    'traditional':f['traditional'],'model':m,'model_score':model_score,'traditional_roi':f['roi'],
                    'prior_prediction':f['prior_prediction'],'target':t,'human_targets':label['targets'],
                    'bbox_fraction_in_model_roi':bbox_fraction,'search_ran':f['search_ran'],
                    'invalid_causes':async_ref.invalid_causes(t,config),'mask_regions':mask_regions,
                    'final_center_inside_black_mask':on_mask,'mask_fraction_of_model_roi':overlap,
                    'recent_history':list(window)}
            details.append(detail);categories[str(label['exposure_us'])][category]+=1
        source_checks[str(clip)]={'frames':seen,'source_time_prediction_fusion_checks':True}
        predicted[str(clip)]=dict(flags)
    result={'complete':tuple(clips)==(31,32,33),'causes':{k:dict(v) for k,v in categories.items()},'failures':details,
            'source_checks':source_checks,'prediction_diagnostic':predicted,
            'limits':['ROI exclusion identifies an upstream observation failure, not proof of model weakness.',
                      'Mask overlap in a crop does not establish causality for a false positive.',
                      'History positions are diagnostic outputs, never ground truth.']}
    save(root,'FAILURE_DIAGNOSIS.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'artifacts/masked_replay_20261118')
    args=parser.parse_args();root=args.root.resolve()
    if not (root/'results').is_dir() and (root/'RAW_RESULTS.zip').is_file():
        raise SystemExit('Raw logs are archived. Run: python3 '+str(root/'recompute_metrics.py'))
    comparison=position.analyze(root)
    timing=load_tool('competition_opt/analyze_async.py').analyze(root)
    targeted=async_ref.analyze(root)
    load_tool('competition_opt/fusion_diagnostics.py').analyze(root)
    add_filter_diagnostics(root)
    load_tool('competition_opt/score_performance_windows.py').analyze(root)
    async_failure_sources(root)
    audit=load_tool('competition_opt/audit_async.py').analyze(root)
    assert timing['complete'] and audit['passed']
    add_log_health(root,audit)
    diag=diagnosis(root)
    metrics=read(root/'METRICS.json');table=[]
    for clip,c in metrics['clips'].items():
        summary=c['summary'];v=summary['frames']/(summary['wall_ms']/1000)
        table.append({'clip':int(clip),'exposure_us':c['exposure_us'],
            'frame_count':summary['frames'],'synchronous_software_decode_replay_fps':v,
            'synchronous_engine_work_hz':1000/summary['processing']['mean_ms'],
            'final':c['metrics']['final_gate'],'stage_timings':{k:summary[k] for k in ('decode','conversion','processing','motion')}})
    save(root,'RESULT_SUMMARY.json',{'complete':True,'clips':table,'exposures':comparison['exposures'],
         'paired_changes':comparison['paired_changes'],'failure_causes':diag['causes'],'performance':timing['summary'],
         'targeted_async_exposures':targeted['exposures'],
         'performance_scene_diagnostics':performance_scene_diagnostics(root),
         'limits':read(root/'PROTOCOL.json')['limits'],'variant_aliases':read(root/'PROTOCOL.json')['variant_aliases']})
    print(json.dumps({'complete':True,'exposures':comparison['exposures'],'failure_causes':diag['causes'],'performance':timing['summary']},indent=2))


if __name__=='__main__':main()
