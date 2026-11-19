"""Interleaved A/B asynchronous trials, then complete source-frame regression."""
import json,subprocess,sys
import remote as r
def invoke(args,timeout=3000):
 print('Running:', ' '.join(args),flush=True)
 subprocess.run([sys.executable,*args],cwd=r.ROOT,check=True,timeout=timeout)
def job(name,clip,variant='optimized',start=None,seconds=20,limit=None):
 args=['tools/competition_opt/run_board.py',name,'--clip',str(clip),'--variant',variant]
 if start is not None:args+=['--async-start',str(start),'--seconds',str(seconds)]
 if limit:args+=['--limit',str(limit)]
 invoke(args);invoke(['tools/competition_opt/fetch.py',name],timeout=600)
job('smoke_clip32',32,limit=180)
for repeat in (0,1):
 for clip,start in ((31,30),(32,20),(33,30)):
  order=['baseline','optimized'] if (repeat+(clip==32))%2==0 else ['optimized','baseline']
  for variant in order:
   prefix='async_' + ('before_' if variant=='baseline' else '') + ('repeat_' if repeat else '')
   job(prefix+'clip'+str(clip),clip,variant,start)
protocol=json.loads((r.OUT/'ASYNC_REVIEW_PROTOCOL.json').read_text())
for index,window in enumerate(protocol['windows']):
 for kind,variant in [('before','baseline'),('after','optimized')]:
  job(f'async_review_{index}_{kind}',window['clip'],variant,window['start_seconds'],window['seconds'])
for clip in (31,32,33):job('full_clip'+str(clip),clip)
print('All bounded A/B trials and full replays completed.',flush=True)
