"""One evidence batch for moving-background-mask replay with the frozen V6 binary."""
from pathlib import Path
import argparse,importlib.util,json,shlex,shutil,subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/masked_replay_20261118'
REMOTE='/root/green_masked_replay_20261118'
OLD='/root/green_competition_opt3_20261117'
BASE=ROOT/'artifacts/competition_opt_20261117'
MASK=ROOT/'artifacts/competition_mask_sim_20261117'
spec=importlib.util.spec_from_file_location('frozen_ssh',ROOT/'tools/full180_v6/remote.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def read(p):return json.loads(p.read_text())
def save(name,data):
    temp=OUT/(name+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(OUT/name)
def remote_python(code,timeout=90):
    reply=r.run('python3 -S -c '+shlex.quote(code),timeout=timeout)
    if reply.returncode:raise RuntimeError('Remote command failed: '+reply.stderr[-1200:])
    marker=reply.stdout.find('RESULT=')
    if marker<0:raise RuntimeError('Missing structured remote result')
    return json.JSONDecoder().raw_decode(reply.stdout[marker+len('RESULT='):].lstrip())[0]
def sdk_state():
    sdk='/home/blade_master/maix/MaixCDK'
    return {k:subprocess.check_output(['git','-C',sdk,*args],text=True).strip() for k,args in
            [('head',['rev-parse','HEAD']),('status',['status','--porcelain'])]}


def prepare():
    if (OUT/'PROTOCOL.json').exists():raise RuntimeError('Protocol already prepared')
    provenance=read(BASE/'build-final/BUILD_PROVENANCE.json')
    assert all(r.sha(ROOT/n)==h for n,h in provenance['source_sha256'].items())
    assert r.sha(BASE/'build-final/board_full_replay')==provenance['binary_sha256']
    for source,target in [('HUMAN_LABELS.json','HUMAN_LABELS.json'),('METRICS.json','BASELINE_METRICS.json'),
                          ('REVIEWED_STREAMS.json','BASELINE_REVIEWED_STREAMS.json')]:
        shutil.copyfile(BASE/source,OUT/target)
    lock=read(BASE/'REPLAY_PROTOCOL_LOCK.json');delivery=read(MASK/'DELIVERY_VALIDATION.json')
    assert r.sha(OUT/'HUMAN_LABELS.json')==lock['selected_labels_sha256']==delivery['human_labels_sha256']
    assert delivery['passed'] and delivery['approved_positive_frames_checked']==301
    inputs={}
    for clip,info in delivery['clips'].items():
        path=ROOT/'recordings/maixcam2/competition_masked_20261117'/info['output']
        assert r.sha(path)==info['sha256']
        inputs[f'inputs/clip{clip}.mp4']={'local':str(path.relative_to(ROOT)),'sha256':info['sha256'],
                                      'bytes':path.stat().st_size,'frames':info['frames'],'exposure_us':info['exposure_us']}
    for name in ('dart_target_pose.mud','dart_target_pose_vnpu.axmodel'):
        path=ROOT/'models/runtime'/name
        assert r.sha(path)==lock['source_sha256']['models/'+name]['sha256']
        inputs['models/'+name]={'local':str(path.relative_to(ROOT)),'sha256':r.sha(path),'bytes':path.stat().st_size}
    inputs['optimized_replay']={'local':str((BASE/'build-final/board_full_replay').relative_to(ROOT)),
                               'sha256':provenance['binary_sha256'],'bytes':(BASE/'build-final/board_full_replay').stat().st_size}
    save('INPUTS.json',inputs);save('BUILD_PROVENANCE.json',provenance)
    save('SSH_TRUST_BASELINE.json',{'known_hosts_sha256':r.sha(Path('/home/blade_master/.ssh/known_hosts'))})
    save('SDK_PREFLIGHT.json',sdk_state())
    save('BUSINESS_SOURCE_SHA256.json',provenance['source_sha256'])
    text=(ROOT/'config/green_detector_full180_competition.conf').read_text()
    text='\n'.join('npu.model_path='+REMOTE+'/models/dart_target_pose.mud' if x.startswith('npu.model_path=') else x for x in text.splitlines())+'\n'
    values=lambda t:dict(x.strip().split('=',1) for x in t.splitlines() if '=' in x and not x.strip().startswith('#'))
    old=values((BASE/'optimized.conf').read_text());new=values(text)
    assert {k:v for k,v in old.items() if k!='npu.model_path'}=={k:v for k,v in new.items() if k!='npu.model_path'}
    for variant in ('baseline','optimized'):(OUT/(variant+'.conf')).write_text(text)
    review=read(BASE/'ASYNC_REVIEW_PROTOCOL.json')
    review.update(purpose='Same human frames; unmasked versus masked inputs, identical business binary/configuration.',
                  variants={'before':'unmasked','after':'masked'})
    save('ASYNC_REVIEW_PROTOCOL.json',review)
    jobs=[]
    def job(name,clip,variant='optimized',start=None,seconds=20,limit=None):
        # baseline/optimized are aliases required by existing immutable audit tools.
        video=(OLD if variant=='baseline' else REMOTE)+f'/inputs/clip{clip}.mp4'
        args=[REMOTE+'/optimized_replay',REMOTE+'/'+variant+'.conf',video,str(lock['frames'][str(clip)])]
        if limit:args.append(str(limit))
        args.append('--fast-range')
        timeout=180 if limit or start is not None else 2700
        if start is not None:
            args=[REMOTE+'/optimized_replay','--async','--input',video,'--config',REMOTE+'/'+variant+'.conf',
                  '--start-seconds',str(start),'--seconds',str(seconds),'--cache-frames','90']
        jobs.append({'name':name,'args':args,'timeout':timeout})
        save(name+'_COMMAND.json',{'args':args,'binary_sha256':provenance['binary_sha256'],
             'config_sha256':r.sha(OUT/(variant+'.conf')),'variant':variant,
             'input_variant':'unmasked' if variant=='baseline' else 'masked','source_clip':clip,
             'source_mp4':video,'camera_or_services_modified':False})
    job('smoke_clip32',32,limit=180)
    for repeat in (0,1):
        for clip,start in ((31,30),(32,20),(33,30)):
            order=('baseline','optimized') if (repeat+(clip==32))%2==0 else ('optimized','baseline')
            for variant in order:
                name='async_'+('before_' if variant=='baseline' else '')+('repeat_' if repeat else '')+'clip'+str(clip)
                job(name,clip,variant,start)
    for index,w in enumerate(review['windows']):
        for kind,variant in [('before','baseline'),('after','optimized')]:
            job(f'async_review_{index}_{kind}',w['clip'],variant,w['start_seconds'],w['seconds'])
    for clip in (32,31,33):job('full_clip'+str(clip),clip)
    save('JOBS.json',jobs)
    lock.update(source_sha256=inputs,paired_baseline='Unmasked full-frame regression from competition_opt_20261117; same binary/model/config values.',
                masked_video_scope='Moving black masks remove background markers, not approved green target bboxes.')
    save('REPLAY_PROTOCOL_LOCK.json',lock)
    save('PROTOCOL.json',{'batch':'20261118','host':r.HOST,'remote':REMOTE,'frames':39957,'human_frames':463,
          'positive_frames':301,'negative_frames':162,'jobs':len(jobs),'async_jobs':24,'performance_trials':12,
          'variant_aliases':{'baseline':'original unmasked input','optimized':'moving background mask input'},
          'same_binary_and_semantic_config_in_both_variants':True,
          'camera_exposure_setting_not_applied_to_offline_video':True,
          'truth':'Frozen approved human labels only; no prediction/interpolation truth; original target boxes outside masks.',
          'limits':['Synthetic edited regression clips, not independent real-match accuracy.',
                    'Full-frame synchronous reference has no modeled asynchronous inference delay.',
                    '180Hz cached windows measure recognition and model rates separately from output; capture/decode excluded.',
                    'Repeated cached instances are not new human samples.']})
    print('Protocol frozen:',len(jobs),'jobs; current binary/source/model verified.',flush=True)


def stage():
    assert (OUT/'PROTOCOL.json').is_file() and not (OUT/'STAGED_SHA256.json').exists()
    manifest=read(OUT/'INPUTS.json')
    expected=remote_python('''from pathlib import Path
import hashlib,json,os
old=Path('''+repr(OLD)+''');new=Path('''+repr(REMOTE)+''')
if new.exists():
 assert {p.name for p in new.iterdir()}<={'inputs','models'} and not any(p.is_file() for p in new.rglob('*')), 'Remote directory is not an empty staging attempt'
v=os.statvfs('/root');assert v.f_bavail*v.f_frsize>14000000000, 'Insufficient space'
expected='''+repr(read(BASE/'REPLAY_PROTOCOL_LOCK.json')['source_sha256'])+'''
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
for c in (31,32,33):assert sha(old/f'inputs/clip{c}.mp4')==expected[f'inputs/clip{c}.mp4']['sha256']
new.mkdir(exist_ok=True);(new/'inputs').mkdir(exist_ok=True);(new/'models').mkdir(exist_ok=True)
print('RESULT='+json.dumps({'unmasked_inputs_verified':True}))''',timeout=180)
    save('UNMASKED_BOARD_INPUTS_VALIDATION.json',expected)
    uploads=[(ROOT/info['local'],name) for name,info in manifest.items()]
    uploads += [(OUT/name,name) for name in ('baseline.conf','optimized.conf','JOBS.json')]
    uploads += [(Path(__file__).with_name('board_runner.py'),'board_runner.py')]
    device=r.device();checks={}
    with (OUT/'transfer.log').open('w') as log:
        for local,name in uploads:
            print('Transfer',name,local.stat().st_size,'bytes',flush=True)
            result=subprocess.run(r.ssh.scp_to_command(device,str(local),REMOTE+'/'+name),env=r.ssh.command_env(device),
                                  stdout=log,stderr=subprocess.STDOUT,timeout=2400)
            if result.returncode:raise RuntimeError('Transfer failed: '+name)
            checks[name]=r.sha(local)
    actual=remote_python('''from pathlib import Path
import hashlib,json,os
root=Path('''+repr(REMOTE)+''');names='''+repr(list(checks))+'''
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
os.chmod(root/'optimized_replay',0o755)
print('RESULT='+json.dumps({n:sha(root/n) for n in names}))''',timeout=300)
    assert checks==actual,'Board input hashes differ'
    actual['baseline_replay']=actual['optimized_replay']
    save('STAGED_SHA256.json',actual)
    print('All remote input/binary/config hashes match.',flush=True)


def start():
    assert (OUT/'STAGED_SHA256.json').is_file()
    result=remote_python('''from pathlib import Path
import json,subprocess
r=Path('''+repr(REMOTE)+''');p=r/'baseline_replay'
assert not (r/'RUN_STATUS.json').exists()
assert not p.exists()
p.symlink_to('optimized_replay')
with (r/'runner.log').open('x') as log:
 child=subprocess.Popen(['timeout','-s','TERM','-k','15','10000','python3','-S','board_runner.py'],cwd=r,
   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('RESULT='+json.dumps({'timeout_pid':child.pid,'baseline_binary_is_same_file_alias':p.samefile(r/'optimized_replay')}))''')
    save('LAUNCH_VALIDATION.json',result)
    print('Started bounded sequential board runner.',flush=True)


def verify_stage():
    """Resume verification after a host transport/session interruption; never reupload."""
    assert not (OUT/'STAGED_SHA256.json').exists()
    manifest=read(OUT/'INPUTS.json');checks={name:info['sha256'] for name,info in manifest.items()}
    checks.update({name:r.sha(OUT/name) for name in ('baseline.conf','optimized.conf','JOBS.json')})
    checks['board_runner.py']=r.sha(Path(__file__).with_name('board_runner.py'))
    actual=remote_python('''from pathlib import Path
import hashlib,json,os
root=Path('''+repr(REMOTE)+''');names='''+repr(list(checks))+'''
assert not (root/'RUN_STATUS.json').exists()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
os.chmod(root/'optimized_replay',0o755)
print('RESULT='+json.dumps({n:sha(root/n) for n in names}))''',timeout=300)
    assert checks==actual, 'Transferred file is incomplete or differs'
    actual['baseline_replay']=actual['optimized_replay'];save('STAGED_SHA256.json',actual)
    print('Resumed hash verification passed; no retransmission or overwrite.',flush=True)


def extend_limits():
    """Increase decoder-related bounds before full replays, retaining all finished jobs."""
    assert not (OUT/'DECODER_TIMEOUT_AMENDMENT.json').exists()
    stopped=remote_python('''from pathlib import Path
import json,os,signal,time
r=Path('''+repr(REMOTE)+''');s=json.loads((r/'RUN_STATUS.json').read_text())
assert not s['failed'] and not s['complete']
name=s['current_job'];assert name.startswith('async'), 'Amend only before full reference jobs'
(r/'RUN_STATUS_INITIAL.json').write_text(json.dumps(s,indent=2)+'\\n')
os.kill(s['pid'],signal.SIGTERM)
time.sleep(.3)
own=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  if str((p/'exe').resolve())==str(r/'optimized_replay'):
   own.append(int(p.name));os.kill(int(p.name),signal.SIGTERM)
 except (OSError,ProcessLookupError):pass
for attempt in range(200):
 active=[pid for pid in own if (Path('/proc')/str(pid)).exists() and (Path('/proc')/str(pid)/'stat').read_text().split()[2]!='Z']
 if not active:break
 time.sleep(.1)
assert not active, 'Isolated replay failed to exit; do not launch another NPU job'
# This one interrupted trial is kept aside and will be rerun without using its samples.
folder=r/name
if folder.exists():folder.rename(r/('interrupted_'+name))
s['jobs'].pop(name);s['current_job']=None
(r/'RUN_STATUS.json').write_text(json.dumps(s,indent=2)+'\\n')
print('RESULT='+json.dumps({'interrupted_job_excluded':name,'completed_jobs_retained':list(s['jobs']),
 'reason':'Lossless decode smoke: 108.6ms/frame; initial2700s full-clip bound has insufficient headroom.'}))''',timeout=40)
    old=read(OUT/'STAGED_SHA256.json');save('INITIAL_STAGED_SHA256.json',old)
    jobs=read(OUT/'JOBS.json')
    for job in jobs:
        if job['name'].startswith('full_clip'):job['timeout']=4500
    save('JOBS.json',jobs)
    device=r.device();updated={}
    for local,name in [(OUT/'JOBS.json','JOBS.json'),(Path(__file__).with_name('board_runner.py'),'board_runner.py')]:
        with (OUT/'transfer.log').open('a') as log:
            result=subprocess.run(r.ssh.scp_to_command(device,str(local),REMOTE+'/'+name),env=r.ssh.command_env(device),
                                  stdout=log,stderr=subprocess.STDOUT,timeout=40)
        assert result.returncode==0;updated[name]=r.sha(local)
    resumed=remote_python('''from pathlib import Path
import json,hashlib,subprocess
r=Path('''+repr(REMOTE)+''');expected='''+repr(updated)+'''
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in expected.items())
with (r/'runner.log').open('a') as log:
 p=subprocess.Popen(['timeout','-s','TERM','-k','15','16000','python3','-S','board_runner.py','--resume'],
   cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('RESULT='+json.dumps({'timeout_pid':p.pid,'full_job_timeout_seconds':4500,'overall_timeout_seconds':16000}))''')
    save('STAGED_SHA256.json',{**old,**updated})
    save('DECODER_TIMEOUT_AMENDMENT.json',{**stopped,**resumed,'old_metadata_sha256':{n:old[n] for n in updated},
            'new_metadata_sha256':updated,'business_binary_model_configs_and_accuracy_protocol_unchanged':True})
    print(json.dumps(read(OUT/'DECODER_TIMEOUT_AMENDMENT.json'),indent=2))


def status():
    data=remote_python('''from pathlib import Path
import json
r=Path('''+repr(REMOTE)+''');p=r/'RUN_STATUS.json'
d=json.loads(p.read_text()) if p.exists() else {'not_started':True}
name=d.get('current_job')
if name:
 log=r/name/'process.log';d['progress_tail']=log.read_text(errors='replace')[-700:] if log.exists() else ''
 trace=r/name/'measurements.jsonl'
 if trace.exists() and trace.stat().st_size:
  with trace.open('rb') as f:
   f.seek(max(0,trace.stat().st_size-16384));lines=f.read().splitlines()
  for line in reversed(lines):
   try:
    row=json.loads(line);d['current_processed_sequence']=row['sequence'];break
   except (ValueError,KeyError):pass
if (r/'runner.log').exists():d['runner_tail']=(r/'runner.log').read_text()[-1500:]
print('RESULT='+json.dumps(d))''')
    save('RUN_STATUS.json',data)
    print(json.dumps({k:data.get(k) for k in ('complete','failed','current_job','current_processed_sequence','progress_tail')}
                     |{'completed_jobs':sum('exit_code' in v for v in data.get('jobs',{}).values())},indent=2))


def fetch():
    if (OUT/'RAW_RESULTS.zip').is_file():
        print('Final raw logs already archived locally; use recompute_metrics.py.');return
    state=remote_python("from pathlib import Path;import json;p=Path("+repr(REMOTE)+
                        ")/'RUN_STATUS.json';print('RESULT='+p.read_text())")
    if (OUT/'RUN_STATUS.json').exists():
        previous=read(OUT/'RUN_STATUS.json')
        if previous.get('current_job')==state.get('current_job'):
            state.update({k:previous[k] for k in ('current_processed_sequence','progress_tail','runner_tail') if k in previous})
    save('RUN_STATUS.json',state)
    device=r.device();dest=OUT/'results';dest.mkdir(exist_ok=True)
    allowed={'measurements.jsonl','models.jsonl','summary.json','business.json','replay.json','feed.csv','targets.jsonl',
             'vision.csv','motion.csv','process.log','exit_code'}
    allowed.update(name+'.io.json' for name in ('measurements.jsonl','models.jsonl','targets.jsonl','vision.csv','motion.csv'))
    fetched=read(OUT/'FETCHED.json') if (OUT/'FETCHED.json').exists() else {}
    for name,info in state['jobs'].items():
        if 'exit_code' not in info or name in fetched:continue
        folder=dest/name;folder.mkdir(exist_ok=True)
        # Fetch only the explicit isolated job, never a deployed app or credentials.
        with (OUT/'fetch.log').open('a') as log:
            result=subprocess.run(r.ssh.scp_from_command(device,REMOTE+'/'+name+'/*',str(folder)+'/'),
                                  env=r.ssh.command_env(device),stdout=log,stderr=subprocess.STDOUT,timeout=300)
        if result.returncode:raise RuntimeError('Fetch failed: '+name)
        assert all(p.name in allowed for p in folder.iterdir()),'Unexpected test output'
        fetched[name]={p.name:{'bytes':p.stat().st_size,'sha256':r.sha(p)} for p in folder.iterdir()}
        save('FETCHED.json',fetched)
        print('Fetched',name,flush=True)


def finish():
    state=read(OUT/'RUN_STATUS.json');assert state['complete'] and not state['failed']
    before=read(OUT/'BOARD_PREFLIGHT.json');after=r.preflight();save('BOARD_POSTFLIGHT.json',after)
    expected=read(OUT/'STAGED_SHA256.json')
    result=remote_python('''from pathlib import Path
import hashlib,json
root=Path('''+repr(REMOTE)+''');expected='''+repr(expected)+'''
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
running=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  exe=str((p/'exe').resolve());args=(p/'cmdline').read_bytes().split(bytes([0]))
  if exe.startswith(str(root)+'/') or (len(args)>2 and args[1]==b'-S' and args[2]==b'board_runner.py'):
   running.append({'pid':int(p.name),'name':(p/'comm').read_text().strip()})
 except OSError:pass
print('RESULT='+json.dumps({'sha256':{n:sha(root/n) for n in expected},'remaining_test_processes':running}))''',timeout=300)
    save('BOARD_FINAL_INPUTS.json',result)
    build=read(OUT/'BUILD_PROVENANCE.json')
    checks={'protected_file_count':len(before['protected_files']),
            'protected_files_unchanged':before['protected_files']==after['protected_files'],
            'services_unchanged':before['services']==after['services'],
            'original_app_presence_unchanged':before['original_app_exists']==after['original_app_exists'],
            'original_processes_still_present':all(p in after['processes'] for p in before['processes']),
            'all_input_binary_model_config_hashes_unchanged':result['sha256']==expected,
            'no_test_process_remaining':not result['remaining_test_processes'],
            'sdk_unchanged':sdk_state()==read(OUT/'SDK_PREFLIGHT.json'),
            'ssh_trust_unchanged':r.sha(Path('/home/blade_master/.ssh/known_hosts'))==read(OUT/'SSH_TRUST_BASELINE.json')['known_hosts_sha256'],
            'business_sources_unchanged_and_match_binary':all(r.sha(ROOT/n)==h for n,h in build['source_sha256'].items()),
            'labels_unchanged':r.sha(OUT/'HUMAN_LABELS.json')==read(OUT/'REPLAY_PROTOCOL_LOCK.json')['selected_labels_sha256']}
    checks['passed']=all(v for k,v in checks.items() if k!='protected_file_count')
    checks['missing_original_processes']=[p for p in before['processes'] if p not in after['processes']]
    checks['new_processes']=[p for p in after['processes'] if p not in before['processes']]
    save('PRESERVATION_CHECK.json',checks);print(json.dumps(checks,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','stage','verify_stage','start','extend_limits','status','fetch','finish'))
    globals()[parser.parse_args().action]()
