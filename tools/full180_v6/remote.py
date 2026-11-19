"""Explicit-target SSH with existing auth and strict, pre-existing trust."""
from pathlib import Path
import dataclasses, hashlib, json, os, shlex, subprocess, sys
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/full180_v6_20261117'
REMOTE='/root/green_full180_v6_20261117'
HOST='10.104.119.1'
sys.path.insert(0,str(ROOT/'tools/v6_takeover'))
import remote_access as previous
from maixpy_skill import ssh
from maixpy_skill.config import get_device

def device():
    # This exact alias/fingerprint successfully authenticated the replacement
    # board. Never accept an unseen key or update a trust store here.
    ssh.DEFAULT_SSH_OPTIONS=['-o','StrictHostKeyChecking=yes','-o','HostKeyAlias=10.11.105.1','-o','ConnectTimeout=8',
        '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3']
    return dataclasses.replace(get_device(),host=HOST)

def run(command,timeout=50):
    try:return ssh.run_ssh(device(),command,timeout=timeout)
    except Exception as e:raise RuntimeError('SSH operation failed: '+type(e).__name__) from None

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def preflight():
    script=r'''
from pathlib import Path
import hashlib,json,subprocess,sys,sysconfig,importlib.metadata,platform
sys.path.append(sysconfig.get_path('purelib'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
files=[]
for folder in [Path('/root/green_center_20261007/application'),Path('/maixapp/apps')]:
 if folder.is_dir():
  for p in folder.rglob('*'):
   if p.is_file() and (p.suffix in ['.conf','.mud','.axmodel','.sh','.yaml'] or p.name=='dart_green_detect'):files.append(p)
for p in [Path('/opt/lib/libsns_os04a10.so'),Path('/maixapp/sys_config.yaml')]:
 if p.is_file():files.append(p)
services={}
for name in ['maixvision-server.service','launcher.service']:
 r=subprocess.run(['systemctl','show',name,'-p','ActiveState','-p','SubState','-p','UnitFileState','-p','MainPID','-p','ExecMainStatus'],capture_output=True,text=True)
 services[name]=dict(x.split('=',1) for x in r.stdout.splitlines() if '=' in x)
processes=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  name=(p/'comm').read_text().strip()
  if any(x in name.lower() for x in ['dart','launcher','maix','capture','replay']):processes.append({'pid':int(p.name),'name':name})
 except OSError:pass
try:version=importlib.metadata.version('MaixPy')
except importlib.metadata.PackageNotFoundError:version='unavailable'
result={'hostname':Path('/etc/hostname').read_text().strip(),'kernel':platform.release(),'maixpy_version':version,'python':sys.version,
 'protected_files':{str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(set(files))},'services':services,'processes':processes,
 'original_app_exists':Path('/root/green_center_20261007/application').is_dir(),
 'memory':Path('/proc/meminfo').read_text(),'storage':subprocess.run(['df','-B1','/root'],capture_output=True,text=True).stdout}
print('BOARD_STATE_JSON='+json.dumps(result))
'''
    r=run('python3 -S -c '+shlex.quote(script),timeout=90)
    if r.returncode:raise RuntimeError('Board probe failed: '+r.stderr[-1000:])
    lines=[x[len('BOARD_STATE_JSON='):] for x in r.stdout.splitlines() if x.startswith('BOARD_STATE_JSON=')]
    if len(lines)!=1:raise RuntimeError('Invalid probe output')
    return json.loads(lines[0])

if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'BOARD_PREFLIGHT.json'
    if (OUT/name).exists():raise SystemExit('Refusing overwrite')
    data=preflight();save(name,data)
    print(json.dumps({k:data[k] for k in ['hostname','maixpy_version','original_app_exists','services','processes']},ensure_ascii=False,indent=2))
    print('Protected file hashes:',len(data['protected_files']))
