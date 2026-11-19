"""Copy byte-verified assets into the new directory and upload explicit configs."""
import json,shlex,subprocess
import remote as r
manifest=json.loads((r.OUT/'BOARD_INPUTS.json').read_text())
old_binary=r.ROOT/'artifacts/model_position_unthrottled_20261117/build-final/board_full_replay'
expected={name:info['sha256'] for name,info in manifest.items()}
expected['baseline_replay']=r.sha(old_binary)
script='''from pathlib import Path
import hashlib,json,shutil
old=Path('''+repr(r.OLD_REMOTE)+''');new=Path('''+repr(r.REMOTE)+''');expected='''+repr(expected)+'''
new.mkdir(exist_ok=False)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
actual={}
for name,digest in expected.items():
 source=old/('board_full_replay' if name=='baseline_replay' else name)
 assert sha(source)==digest,name
 target=new/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
 actual[name]=sha(target);assert actual[name]==digest,name
print('STAGED_JSON='+json.dumps(actual))
'''
result=r.run('python3 -S -c '+shlex.quote(script),timeout=240)
if result.returncode:raise RuntimeError('Independent asset copy failed: '+result.stderr[-1200:])
actual=json.loads(next(line[12:] for line in result.stdout.splitlines() if line.startswith('STAGED_JSON=')))
for name in ('baseline.conf','optimized.conf'):
 device=r.device()
 with (r.OUT/'upload.log').open('a') as log:
  result=subprocess.run(r.ssh.scp_to_command(device,str(r.OUT/name),r.REMOTE+'/'+name),
                        env=r.ssh.command_env(device),stdout=log,stderr=subprocess.STDOUT,timeout=60)
 if result.returncode:raise RuntimeError('Upload failed: '+name)
 result=r.run('sha256sum '+shlex.quote(r.REMOTE+'/'+name))
 if result.returncode or result.stdout.split()[0]!=r.sha(r.OUT/name):raise RuntimeError('Config hash mismatch')
 actual[name]=r.sha(r.OUT/name)
r.save('STAGED_SHA256.json',actual)
print('Staged and verified',len(actual),'files in',r.REMOTE)
