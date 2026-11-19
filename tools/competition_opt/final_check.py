"""Verify both isolated iterations and preserved deployment state after tests."""
from pathlib import Path
import json,shlex,subprocess
import remote as r

before=json.loads((r.OUT/'BOARD_PREFLIGHT.json').read_text())
after=r.preflight();r.save('BOARD_POSTFLIGHT.json',after)
expected={r.REMOTE:json.loads((r.OUT/'STAGED_SHA256.json').read_text())}
for folder in sorted(r.OUT.glob('iteration*')):
 info=json.loads((folder/'ITERATION.json').read_text())
 expected[info['remote']]=json.loads((folder/'STAGED_SHA256.json').read_text())
script='''from pathlib import Path
import hashlib,json
expected='''+repr(expected)+'''
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
running=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  exe=str((p/'exe').resolve())
  if any(exe.startswith(root+'/') for root in expected):running.append({'pid':int(p.name),'exe':exe})
 except OSError:pass
print('FINAL_JSON='+json.dumps({'files':{root:{p:digest(Path(root)/p) for p in files} for root,files in expected.items()},'running':running}))
'''
reply=r.run('python3 -S -c '+shlex.quote(script),timeout=180)
if reply.returncode:raise RuntimeError('Final hash query failed')
data=json.loads(next(x[11:] for x in reply.stdout.splitlines() if x.startswith('FINAL_JSON=')))
r.save('BOARD_FINAL_SHA256.json',data)
start=json.loads((r.OUT/'TURN_START_SOURCE_SHA256.json').read_text())
allowed={'main/include/dart/position_fusion.hpp','main/include/dart/highfps_green.hpp',
 'main/include/dart/green_detector.hpp','main/src/highfps_green.cpp','main/src/target_json.cpp',
 'tests/test_position_fusion.cpp','tests/test_highfps_model.cpp','README.md',
 'tools/model_position/async_accuracy.py'}
unrelated=[p for p,h in start.items() if p not in allowed and r.sha(r.ROOT/p)!=h]
known=json.loads((r.OUT/'SSH_TRUST_BASELINE.json').read_text())
sdk=Path('/home/blade_master/maix/MaixCDK')
sdk_state={'head':subprocess.check_output(['git','-C',str(sdk),'rev-parse','HEAD'],text=True).strip(),
 'status':subprocess.check_output(['git','-C',str(sdk),'status','--porcelain'],text=True).splitlines()}
r.save('SDK_STATE.json',sdk_state)
build=json.loads((r.OUT/'build-final/BUILD_PROVENANCE.json').read_text())
vin=json.loads((r.OUT/'build-vin/BUILD_PROVENANCE.json').read_text())
source_matches=all(r.sha(r.ROOT/p)==h for p,h in build['source_sha256'].items())
runtime=json.loads((r.ROOT/'models/runtime/V6_SHA256.json').read_text())['sha256']
runtime_matches=all(r.sha(r.ROOT/'models/runtime'/name)==h and
 expected[r.REMOTE]['models/'+name]==h for name,h in runtime.items())
checks={'protected_file_count':len(before['protected_files']),
 'protected_files_identical':before['protected_files']==after['protected_files'],
 'services_identical':before['services']==after['services'],
 'original_processes_present':all(p in after['processes'] for p in before['processes']),
 'original_app_presence_unchanged':before['original_app_exists']==after['original_app_exists'],
 'known_hosts_identical':r.sha(Path('/home/blade_master/.ssh/known_hosts'))==known['known_hosts_sha256'],
 'all_test_input_binary_config_hashes_identical':data['files']==expected,
 'no_test_process_remaining':not data['running'],
 'sdk_state_identical':sdk_state==json.loads((r.OUT/'SDK_PREFLIGHT.json').read_text()),
 'current_business_sources_match_tested_binary':source_matches,
 'local_competition_profile_uses_tested_model':runtime_matches,
 'vin_links_same_business_objects':vin['business_build_sha256']==r.sha(r.OUT/'build-final/BUILD_PROVENANCE.json'),
 'unrelated_preexisting_files_changed':unrelated}
checks['passed']=all(v for k,v in checks.items() if k!='unrelated_preexisting_files_changed') and not unrelated
checks['verification_complete']=True
checks['missing_original_processes']=[p for p in before['processes'] if p not in after['processes']]
checks['new_observed_processes']=[p for p in after['processes'] if p not in before['processes']]
checks['process_status_note']='Exact original-PID continuity is required for passed=true. A changed launcher PID is retained as a failed check; unchanged files/services do not erase this difference. See LAUNCHER_RESTART_DIAGNOSTIC.json.'
r.save('PRESERVATION_CHECK.json',checks);print(json.dumps(checks,indent=2))
if not checks['passed']:raise SystemExit(1)
