import argparse,subprocess
import remote as r
p=argparse.ArgumentParser();p.add_argument('jobs',nargs='+');a=p.parse_args()
for job in a.jobs:
 assert job and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in job)
 dest=r.OUT/'results'/job;dest.mkdir(parents=True,exist_ok=True)
 names=['process.log','exit_code','measurements.jsonl','models.jsonl']
 names+=['replay.json','business.json','vision.csv','targets.jsonl','motion.csv','feed.csv'] if job.startswith('async') else ['summary.json']
 for name in names:
  device=r.device()
  with (r.OUT/'fetch.log').open('a') as log:
   result=subprocess.run(r.ssh.scp_from_command(device,r.REMOTE+'/'+job+'/'+name,str(dest/name)),
                         env=r.ssh.command_env(device),stdout=log,stderr=subprocess.STDOUT,timeout=180)
  if result.returncode:raise RuntimeError('Download failed: '+job+'/'+name)
 print('Fetched',job,flush=True)
