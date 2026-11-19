"""Run bounded crop diagnostics only after all formal replay jobs have exited."""
from pathlib import Path
import json,math,shlex,shutil,subprocess
import run as r


def main():
    state=r.remote_python("from pathlib import Path;import json;print('RESULT='+Path("+repr(r.REMOTE+"/RUN_STATUS.json")+").read_text())")
    assert state['complete'] and not state['failed'], 'Formal replay must finish before this NPU diagnostic'
    out=r.OUT/'diagnostic';out.mkdir(exist_ok=True)
    build=Path('/tmp/green-masked-crop-probe')
    provenance=r.read(build/'BUILD_PROVENANCE.json')
    assert provenance['source_sha256']==r.r.sha(Path(__file__).with_name('crop_probe.cpp'))
    assert provenance['binary_sha256']==r.r.sha(build/'crop_probe')
    for name in ('crop_probe','BUILD_PROVENANCE.json'):shutil.copyfile(build/name,out/name)
    labels={x['id']:x for x in r.read(r.OUT/'HUMAN_LABELS.json')}
    diag=r.read(r.OUT/'FAILURE_DIAGNOSIS.json')
    extra=[]
    for category in ('model_rejected_inside_roi','model_roi_missed_target'):
        matches=[x for x in diag['failures'] if x['clip']==33 and x['category']==category]
        if matches:
            f=matches[0];t=labels[f['id']]['targets'][0];roi=f['model']['roi']
            extra.append(f"{f['id']} {f['frame']} {t['center'][0]} {t['center'][1]} {' '.join(map(str,roi))} 1")
    if extra:(out/'human_failures_clip33.tsv').write_text('\n'.join(extra)+'\n')
    cases=[(31,'human_failures_clip31.tsv'),(32,'nearfield_clip32.tsv')]
    if extra:cases.append((33,'human_failures_clip33.tsv'))
    r.remote_python('''from pathlib import Path
import json
p=Path('''+repr(r.REMOTE)+''')
assert not any(str((x/'exe').resolve()).startswith(str(p)+'/') for x in Path('/proc').iterdir() if x.name.isdigit() and (x/'exe').exists())
(p/'diagnostic').mkdir(exist_ok=False)
print('RESULT='+json.dumps({'no_formal_test_process_remaining':True}))''')
    uploads=[(out/'crop_probe','diagnostic/crop_probe')]+[(out/name,'diagnostic/'+name) for _,name in cases]
    device=r.r.device();expected={}
    for local,name in uploads:
        with (out/'transfer.log').open('a') as log:
            p=subprocess.run(r.r.ssh.scp_to_command(device,str(local),r.REMOTE+'/'+name),env=r.r.ssh.command_env(device),
                             stdout=log,stderr=subprocess.STDOUT,timeout=60)
        assert p.returncode==0;expected[name]=r.r.sha(local)
    actual=r.remote_python('''from pathlib import Path
import json,hashlib,os
p=Path('''+repr(r.REMOTE)+''');names='''+repr(list(expected))+'''
os.chmod(p/'diagnostic/crop_probe',0o755)
print('RESULT='+json.dumps({n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names}))''')
    assert actual==expected
    r.save('STAGED_SHA256.json',{**r.read(r.OUT/'STAGED_SHA256.json'),**expected})
    result=[]
    for clip,name in cases:
        remote=r.REMOTE+'/diagnostic/run_clip'+str(clip)
        args=[r.REMOTE+'/diagnostic/crop_probe',r.REMOTE+'/optimized.conf',r.REMOTE+f'/inputs/clip{clip}.mp4',r.REMOTE+'/diagnostic/'+name]
        command='mkdir '+shlex.quote(remote)+' && cd '+shlex.quote(remote)+' && '
        command+='LD_LIBRARY_PATH=/usr/local/lib/python3.13/site-packages/maix/dl_lib:/usr/local/lib:/opt/lib:/opt/usr/lib:/usr/lib:/lib '
        command+='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -s TERM -k 10 300 '+shlex.join(args)+' > process.log 2>&1; '
        command+='rc=$?; printf "%s\\n" "$rc" > '+shlex.quote(remote+'/exit_code')+'; exit "$rc"'
        response=r.r.run(command,timeout=330)
        folder=out/('run_clip'+str(clip));folder.mkdir(exist_ok=False)
        (folder/'COMMAND.json').write_text(json.dumps({'command':command,'binary_sha256':expected['diagnostic/crop_probe'],
                'formal_metrics_modified':False,'scope':'Crop diagnosis only; human-centered crops do not count toward formal accuracy.'},indent=2)+'\n')
        for filename in ('process.log','exit_code'):
            with (out/'transfer.log').open('a') as log:
                p=subprocess.run(r.r.ssh.scp_from_command(device,remote+'/'+filename,str(folder/filename)),
                                 env=r.r.ssh.command_env(device),stdout=log,stderr=subprocess.STDOUT,timeout=60)
            assert p.returncode==0
        assert response.returncode==0 and (folder/'exit_code').read_text().strip()=='0'
        entries=[json.loads(line[len('PROBE_JSON='):]) for line in (folder/'process.log').read_text().splitlines() if line.startswith('PROBE_JSON=')]
        assert len(entries)==len((out/name).read_text().splitlines())
        for entry in entries:
            entry['clip']=clip;label=labels.get(entry['id'])
            if label:
                assert label['targets'] and label['origin']=='human_browser_ui' and label['status']=='approved'
                t=label['targets'][0];tolerance=max(4,max(t['bbox'][2]-t['bbox'][0],t['bbox'][3]-t['bbox'][1])/2)
                for crop in entry['crops']:
                    error=math.dist([crop['x'],crop['y']],t['center']) if crop['valid'] else None
                    crop.update(error_to_existing_human_center_px=error,strict4px_match=error is not None and error<=4,
                                within_formal_tolerance=error is not None and error<=tolerance)
            result.append(entry)
        print('Crop diagnostic completed:',clip,flush=True)
    (out/'RESULTS.json').write_text(json.dumps({'scope':'Independent crops; human-centered inputs are not formal pipeline accuracy.',
                'labels_sha256':r.r.sha(r.OUT/'HUMAN_LABELS.json'),'formal_model_config_and_metrics_unchanged':True,
                'cases':result},indent=2)+'\n')


if __name__=='__main__':main()
