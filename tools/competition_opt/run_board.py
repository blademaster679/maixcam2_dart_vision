"""One bounded isolated replay at a time, explicit inputs and configurations."""
import argparse,json,shlex
import remote as r
ENV='/usr/local/lib/python3.13/site-packages/maix/dl_lib:/usr/local/lib:/opt/lib:/opt/usr/lib:/usr/lib:/lib'
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--clip',type=int,choices=(31,32,33),required=True)
p.add_argument('--variant',choices=('baseline','optimized'),default='optimized');p.add_argument('--limit',type=int)
p.add_argument('--async-start',type=float);p.add_argument('--seconds',type=int,default=20);a=p.parse_args()
assert 1<=a.seconds<=30
assert a.name and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in a.name)
binary=a.variant+'_replay';config=a.variant+'.conf';frames={31:17987,32:10079,33:11891}[a.clip]
args=[r.REMOTE+'/'+binary,r.REMOTE+'/'+config,r.REMOTE+f'/inputs/clip{a.clip}.mp4',str(frames)]
timeout=2700
if a.limit:args.append(str(a.limit));timeout=180
args.append('--fast-range')
if a.async_start is not None:
 args=[r.REMOTE+'/'+binary,'--async','--input',r.REMOTE+f'/inputs/clip{a.clip}.mp4','--config',r.REMOTE+'/'+config,
       '--start-seconds',str(a.async_start),'--seconds',str(a.seconds),'--cache-frames','90'];timeout=180
folder=r.REMOTE+'/'+a.name
command='mkdir '+shlex.quote(folder)+' || exit 75; cd '+shlex.quote(folder)+' || exit 76; '
command+='LD_LIBRARY_PATH='+shlex.quote(ENV)+' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -s TERM -k 10 '+str(timeout)+' '+shlex.join(args)+' > process.log 2>&1; rc=$?; '
command+='printf "%s\\n" "$rc" > '+shlex.quote(folder+'/exit_code')+'; tail -4 '+shlex.quote(folder+'/process.log')+'; exit "$rc"'
manifest=json.loads((r.OUT/'STAGED_SHA256.json').read_text())
r.save(a.name+'_COMMAND.json',{'command':command,'binary_sha256':manifest[binary],'config_sha256':manifest[config],
                             'variant':a.variant,'camera_or_services_modified':False})
result=r.run(command,timeout=timeout+40)
(r.OUT/(a.name+'_ssh.log')).write_text(result.stdout+result.stderr)
print(result.stdout);print('SSH exit:',result.returncode)
if result.returncode:raise SystemExit(result.returncode)
