"""Bounded, sequential replay jobs; no camera, service, deployment or SDK writes."""
from pathlib import Path
import json,os,subprocess,sys,time

ROOT=Path(__file__).resolve().parent
ENV='/usr/local/lib/python3.13/site-packages/maix/dl_lib:/usr/local/lib:/opt/lib:/opt/usr/lib:/usr/lib:/lib'


def save(name,data):
    temp=ROOT/(name+'.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    temp.replace(ROOT/name)


def main():
    jobs=json.loads((ROOT/'JOBS.json').read_text())
    if '--resume' in sys.argv:
        state=json.loads((ROOT/'RUN_STATUS.json').read_text())
        assert not state['complete'] and not state['failed']
        assert all(v.get('exit_code')==0 for v in state['jobs'].values())
        state['resumed_epoch']=time.time();state['pid']=os.getpid()
    else:
        assert not (ROOT/'RUN_STATUS.json').exists(), 'Refusing to reuse run'
        state={'started_epoch':time.time(),'pid':os.getpid(),'complete':False,'failed':False,'jobs':{}}
    env=os.environ.copy();env.update(LD_LIBRARY_PATH=ENV,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for job in jobs:
        name=job['name'];assert all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name)
        if name in state['jobs']:
            assert (ROOT/name/'exit_code').read_text().strip()=='0'
            continue
        folder=ROOT/name;folder.mkdir(exist_ok=False)
        state['current_job']=name;state['jobs'][name]={'started_epoch':time.time()};save('RUN_STATUS.json',state)
        print('START',name,flush=True)
        with (folder/'process.log').open('w') as log:
            result=subprocess.run(['timeout','-s','TERM','-k','10',str(job['timeout']),*job['args']],
                                  cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=False)
        (folder/'exit_code').write_text(str(result.returncode)+'\n')
        state['jobs'][name].update(finished_epoch=time.time(),exit_code=result.returncode)
        save('RUN_STATUS.json',state)
        print('DONE',name,result.returncode,flush=True)
        if result.returncode:
            state['failed']=True;break
    state['complete']=not state['failed'];state['finished_epoch']=time.time();state['current_job']=None
    save('RUN_STATUS.json',state)
    if state['failed']:raise SystemExit(1)


if __name__=='__main__':main()
