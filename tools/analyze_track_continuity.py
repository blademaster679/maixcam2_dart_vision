"""Causal output-only replay. No inference, new labels, or future interpolation."""
import argparse,bisect,csv,hashlib,io,json,math,subprocess
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'artifacts/approach_async_20261120/balanced_pipeline_ab'
OUT=ROOT/'artifacts/track_continuity_20261121'
METHODS=('hold60','linear60','damped60','damped75')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(values):
    a=sorted(values)
    return dict(n=len(a),mean=sum(a)/len(a) if a else None,p95=a[min(len(a)-1,math.ceil(.95*len(a))-1)] if a else None,max=max(a) if a else None)
def count_transitions(a):return sum(x and not y for x,y in zip(a,a[1:]))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',type=Path,default=Path('/tmp/track_continuity_replay'));args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((SOURCE/'PROTOCOL_LOCK.json').read_bytes())
    labels=json.loads((SOURCE/'HUMAN_LABELS.json').read_bytes())
    excluded=set(json.loads((SOURCE/'USER_REVIEW_DECISIONS.json').read_bytes())['excluded_ids'])
    records=[r for r in json.loads((SOURCE/'RUNS.json').read_bytes()) if r['variant']=='candidate']
    assert len(records)==8
    metrics=defaultdict(lambda:dict(positive=0,negative=0,available_positive=0,strict4_hits=0,false_positives=0,errors=[],coast_positive=0,coast_strict4_hits=0,coast_errors=[],on_to_off=0,available_ticks=0,scored_ticks=0))
    rows=[];run_summary=[];fingerprints={};gap_durations=[];gap_moves=[];coast_spans=[]
    def record_score(key,label,available,x,y,coast):
        m=metrics[key]
        if label['targets']:
            m['positive']+=1
            if available:
                e=min(math.hypot(x-t['center'][0],y-t['center'][1]) for t in label['targets'])
                m['available_positive']+=1;m['strict4_hits']+=e<=4;m['errors'].append(e)
                if coast:m['coast_positive']+=1;m['coast_strict4_hits']+=e<=4;m['coast_errors'].append(e)
                return e
        else:m['negative']+=1;m['false_positives']+=available
        return None
    for rec in records:
        w=next(w for w in protocol['windows'] if w['name']==rec['window'])
        path=SOURCE/rec['archive'];assert sha(path)==rec['archive_sha256'];fingerprints[rec['archive']]=sha(path)
        with ZipFile(path) as z:
            pub=[json.loads(l) for l in z.read('targets.jsonl').splitlines()]
            source=list(csv.DictReader(io.StringIO(z.read('source.csv').decode())))
            feed=json.loads(z.read('feed.json'))
        times=[p['timestamp_us'] for p in pub];assert all(a<b for a,b in zip(times,times[1:]))
        events=[]
        for p in pub:
            g=p['green'];vals=[p['timestamp_us'],p['fusion_generation'],p['position_source_sequence'],p['position_source_received_us'],p['model_source_received_us'],int(p['valid']),int(g['valid']),int(p['model_confirmed']),g['center_x'],g['center_y'],g['apparent_size']]
            events.append((p['timestamp_us'],0,'P '+' '.join(map(str,vals))))
        for s in source:events.append((int(s['scheduled_us']),1,f"Q {s['source_frame']} {s['scheduled_us']}"))
        events.sort();payload='\n'.join(e[2] for e in events)+'\n'
        result=subprocess.run([str(args.binary)],input=payload,text=True,capture_output=True,check=True)
        header='frame,arm,tick,state,available,predicted,x,y,generation,track_id,source_sequence,source_us,age_us,gap_us,expires_at_us,reason\n'
        (OUT/(rec['run_id']+'_tracks.csv')).write_text(header+result.stdout)
        tracks={(int(r['frame']),int(r['arm'])):r for r in csv.DictReader(io.StringIO(header+result.stdout))}
        assert len(tracks)==len(source)*len(METHODS)
        wl={l['frame']:l for l in labels if l['clip']==w['clip'] and w['score_first_frame']<=l['frame']<w['first_frame']+w['frames'] and l['id'] not in excluded}
        availability=defaultdict(list);states=defaultdict(list)
        prior_good=None;gap_start=None;last_scored=None
        for s in source:
            frame=int(s['source_frame']);tick=int(s['scheduled_us']);i=bisect.bisect_right(times,tick)-1;p=pub[i] if i>=0 else None
            original=bool(p and p['valid']);fresh=bool(original and tick-p['position_source_received_us']<=35000)
            if frame<w['score_first_frame']:continue
            if original:
                if gap_start is not None and prior_good and p['fusion_generation']==prior_good['fusion_generation']:
                    gap_durations.append((tick-gap_start)/1000);gap_moves.append(math.hypot(p['center_x']-prior_good['center_x'],p['center_y']-prior_good['center_y']))
                gap_start=None;prior_good=p
            elif gap_start is None:gap_start=tick
            for name,v in [('original_final',original),('fresh35_at_tick',fresh)]:availability[name].append(v)
            for arm,name in enumerate(METHODS):
                r=tracks[(frame,arm)];v=r['available']=='1';availability[name].append(v);states[name].append(r['state'])
                assert int(r['tick'])==tick
                if v:assert 0<int(r['source_us'])<=tick and tick<=int(r['expires_at_us'])
            if frame not in wl:continue
            label=wl[frame]
            for name,v in [('original_final',original),('fresh35_at_tick',fresh)]:
                e=record_score((name,str(w['exposure_us'])),label,v,p['center_x'] if p else 0,p['center_y'] if p else 0,False)
                rows.append(dict(run_id=rec['run_id'],label=label['id'],method=name,positive=bool(label['targets']),available=v,state='ORIGINAL' if v else 'LOST',error_px=e))
            for arm,name in enumerate(METHODS):
                r=tracks[(frame,arm)];v=r['available']=='1';coast=r['state']=='COASTING'
                e=record_score((name,str(w['exposure_us'])),label,v,float(r['x']),float(r['y']),coast)
                rows.append(dict(run_id=rec['run_id'],label=label['id'],method=name,positive=bool(label['targets']),available=v,state=r['state'],error_px=e))
        for name,flags in availability.items():
            m=metrics[(name,str(w['exposure_us']))];m['on_to_off']+=count_transitions(flags);m['available_ticks']+=sum(flags);m['scored_ticks']+=len(flags)
        run_summary.append(dict(run_id=rec['run_id'],window=w['name'],exposure_us=w['exposure_us'],methods={n:dict(on_to_off=count_transitions(v),available_ticks=sum(v),ticks=len(v)) for n,v in availability.items()}))
    summary={}
    for (name,exposure),m in metrics.items():
        q={k:v for k,v in m.items() if k not in ('errors','coast_errors')};q['all_available_error_px']=stats(m['errors']);q['coast_only_error_px']=stats(m['coast_errors'])
        summary.setdefault(name,{})[exposure]=q
    report=dict(mode='causal output-only postprocessing of eight already-recorded balanced board runs; no new board inference',input_protocol_sha256=sha(SOURCE/'PROTOCOL_LOCK.json'),labels_sha256=sha(SOURCE/'HUMAN_LABELS.json'),exclusions_sha256=sha(SOURCE/'USER_REVIEW_DECISIONS.json'),header_sha256=sha(ROOT/'main/include/dart/track_continuity.hpp'),replay_cpp_sha256=sha(ROOT/'tools/track_continuity_replay.cpp'),binary_sha256=sha(args.binary),independent_positive=77,independent_negative=22,repeats=2,predictions_are_not_measurements_or_truth=True,original_final_unchanged=True,gap_duration_ms=stats(gap_durations),recovery_position_distance_px=stats(gap_moves),summary=summary,runs=run_summary,source_archives_sha256=fingerprints)
    (OUT/'COMPARISON.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (OUT/'human_scores.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(gap_duration_ms=report['gap_duration_ms'],recovery_position_distance_px=report['recovery_position_distance_px'],summary=summary),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
