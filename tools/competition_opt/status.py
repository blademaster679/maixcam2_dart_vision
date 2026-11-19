"""Read the last completed source frame without touching a running test."""
import json,shlex,sys,time
import remote as r
job=sys.argv[1]
assert job and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in job)
script='''from pathlib import Path
import json
root=Path('''+repr(r.REMOTE)+''');folder=root/'''+repr(job)+'''
out={'job':folder.name}
p=folder/'measurements.jsonl'
if p.exists():
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-32768));lines=f.read().splitlines()
 for line in reversed(lines):
  try:obj=json.loads(line);out['last_sequence']=obj['sequence'];break
  except (ValueError,KeyError):pass
for name in ('exit_code','summary.json'):
 p=folder/name
 if p.exists():out[name]=p.read_text()
out['thermal']={str(p):p.read_text().strip() for p in Path('/sys/class/thermal').glob('thermal_zone*/temp')}
out['cpu_frequency_khz']={str(p):p.read_text().strip() for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq/scaling_cur_freq')}
print('STATUS_JSON='+json.dumps(out))
'''
result=r.run('python3 -S -c '+shlex.quote(script),timeout=30)
if result.returncode:raise RuntimeError('Status read failed')
d=json.loads(next(x[12:] for x in result.stdout.splitlines() if x.startswith('STATUS_JSON=')))
d['host_unix_time']=time.time()
with (r.OUT/'PROGRESS.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
print(json.dumps(d,ensure_ascii=False,indent=2))
