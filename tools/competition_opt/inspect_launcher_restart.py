"""Read-only diagnosis of a changed launcher PID; never print command lines."""
import json, shlex
import remote as r

script = r'''
from pathlib import Path
import datetime,hashlib,json,subprocess,time
data={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'uptime':Path('/proc/uptime').read_text().split()[0], 'processes':[]}
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  name=(p/'comm').read_text().strip()
  if name not in ('launcher','launcher_daemon','maixvision_serv'):continue
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  exe=(p/'exe').resolve()
  data['processes'].append({'pid':int(p.name),'name':name,'state':stat[0],'ppid':int(stat[1]),
   'start_ticks':int(stat[19]),'exe':str(exe),
   'sha256':hashlib.sha256(exe.read_bytes()).hexdigest()})
 except (OSError,ValueError):pass
# Only retain kernel fault records matching the launcher / OOM vocabulary.
k=subprocess.run(['dmesg'],capture_output=True,text=True).stdout
data['kernel_fault_records']=[line[:600] for line in k.splitlines()
 if any(token in line.lower() for token in ('out of memory','oom-kill','killed process','launcher: unhandled','launcher[','segfault'))][-30:]
data['launcher_journal_faults']=[]
for name in ('launcher','launcher_daemon'):
 j=subprocess.run(['journalctl','--no-pager','-n','80','-o','short-iso','_COMM='+name],capture_output=True,text=True).stdout
 data['launcher_journal_faults'] += [line[:600] for line in j.splitlines()
  if any(token in line.lower() for token in ('segfault','core dump','exited','terminated','signal','killed','restart','abort'))]
data['launcher_process_currently_running']=any(x['name']=='launcher' and x['state']!='Z' for x in data['processes'])
print('DIAGNOSTIC_JSON='+json.dumps(data))
'''
result=r.run('python3 -S -c '+shlex.quote(script),timeout=60)
if result.returncode:raise RuntimeError('Read-only launcher diagnosis failed')
data=json.loads(next(line[len('DIAGNOSTIC_JSON='):] for line in result.stdout.splitlines() if line.startswith('DIAGNOSTIC_JSON=')))
history_path=r.OUT/'LAUNCHER_RESTART_OBSERVATIONS.json'
history=json.loads(history_path.read_text()) if history_path.exists() else []
history.append(data)
r.save('LAUNCHER_RESTART_OBSERVATIONS.json',history)
r.save('LAUNCHER_RESTART_DIAGNOSTIC.json',data)
print(json.dumps(data,indent=2))
