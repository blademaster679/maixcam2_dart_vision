"""Keep one compact, byte-verified result archive with standalone metric replay."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,sys,zipfile

ROOT=Path(__file__).resolve().parents[2]
TOOLS=['masked_replay/analyze.py','full180_v6/analyze.py','model_position/analyze.py','model_position/async_accuracy.py',
       'competition_opt/analyze_async.py','competition_opt/audit_async.py','competition_opt/fusion_diagnostics.py',
       'competition_opt/score_performance_windows.py']
METRICS=['METRICS.json','REVIEWED_STREAMS.json','FAILURES.json','COMPARISON.json','ASYNC_AB.json',
         'ASYNC_REVIEW_METRICS.json','FUSION_DIAGNOSTICS.json','PERFORMANCE_WINDOW_ACCURACY.json',
         'ASYNC_PROTOCOL_VALIDATION.json','ASYNC_FAILURE_SOURCES.json','FAILURE_DIAGNOSIS.json','RESULT_SUMMARY.json']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4194304),b''):h.update(chunk)
    return h.hexdigest()


RECOMPUTE=r'''"""Standalone standard-library check; no device, model, video or workspace imports."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
root=Path(__file__).resolve().parent
manifest=json.loads((root/'REPRODUCTION.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
for n,h in manifest['metric_sha256'].items():assert sha(root/n)==h,n
assert sha(root/'RAW_RESULTS.zip')==manifest['archive_sha256']
for n,h in manifest['frozen_analysis_sha256'].items():assert sha(root/n)==h,n
with tempfile.TemporaryDirectory(prefix='green-masked-metrics-') as tmp:
 tmp=Path(tmp);data=tmp/'data';source=tmp/'source';data.mkdir();source.mkdir()
 for p in root.iterdir():
  if p.is_file() and (p.suffix=='.conf' or p.suffix=='.json') and p.name not in manifest['metric_sha256']:
   shutil.copyfile(p,data/p.name)
 shutil.copytree(root/'reproduction/current/tools',source/'tools')
 with zipfile.ZipFile(root/'RAW_RESULTS.zip') as z:
  assert z.testzip() is None
  for entry in z.infolist():
   name=Path(entry.filename)
   assert not name.is_absolute() and '..' not in name.parts
   if name.parts[0]=='results':dest=data/name
   elif name.parts[0]=='mask_metadata':dest=source/'artifacts/competition_mask_sim_20261117'/name.name
   else:raise AssertionError('Unexpected archive entry: '+entry.filename)
   dest.parent.mkdir(parents=True,exist_ok=True)
   with z.open(entry) as f,dest.open('wb') as out:shutil.copyfileobj(f,out)
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
 subprocess.run([sys.executable,str(source/'tools/masked_replay/analyze.py'),'--root',str(data)],
                check=True,stdout=subprocess.DEVNULL,env=env)
 for name,digest in manifest['metric_sha256'].items():assert sha(data/name)==digest,name
print('PASS: all12 metric/diagnostic files reproduced byte-for-byte from the compressed raw results; Python standard library only.')
'''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'artifacts/masked_replay_20261118')
    a=parser.parse_args();out=a.root.resolve()
    state=json.loads((out/'RUN_STATUS.json').read_text());assert state['complete'] and not state['failed']
    assert len(state['jobs'])==28 and all(x['exit_code']==0 for x in state['jobs'].values())
    assert json.loads((out/'RESULT_SUMMARY.json').read_text())['complete']
    archive=out/'RAW_RESULTS.zip';assert not archive.exists(),'Archive already finalized'
    raw=sorted(p for p in (out/'results').rglob('*') if p.is_file())
    files={str(p.relative_to(out)):p for p in raw}
    for c in (31,32,33):
        p=ROOT/f'artifacts/competition_mask_sim_20261117/masks_clip{c}.jsonl'
        files['mask_metadata/'+p.name]=p
    expected={n:sha(p) for n,p in files.items()}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6,strict_timestamps=False) as z:
        for name,p in files.items():z.write(p,name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,digest in expected.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    frozen={}
    for name in TOOLS:
        dest=out/'reproduction/current/tools'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/'tools'/name,dest);frozen[str(dest.relative_to(out))]=sha(dest)
    manifest={'archive_sha256':sha(archive),'archive_files_sha256':expected,
              'metric_sha256':{n:sha(out/n) for n in METRICS},'frozen_analysis_sha256':frozen,
              'scope':'Offline metrics only; raw measurements remain outputs, human labels remain the only truth.'}
    (out/'REPRODUCTION.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'recompute_metrics.py').write_text(RECOMPUTE)
    result=subprocess.run([sys.executable,str(out/'recompute_metrics.py')],capture_output=True,text=True)
    (out/'RECOMPUTE_VALIDATION.json').write_text(json.dumps({'passed':result.returncode==0,'output':result.stdout,
                'errors':result.stderr,'metric_files':12},indent=2)+'\n')
    if result.returncode:raise RuntimeError('Independent archive recomputation failed; expanded raw logs retained')
    # Delete only byte-verified copies of this new batch; all content remains in ZIP.
    assert all(sha(p)==expected[n] for n,p in files.items()),'Inputs changed during archive'
    raw_bytes=sum(p.stat().st_size for p in raw)
    shutil.rmtree(out/'results')
    (out/'STORAGE.json').write_text(json.dumps({'expanded_raw_bytes_before':raw_bytes,
        'raw_archive_bytes':archive.stat().st_size,'raw_files_in_zip':len(raw),
        'all_raw_hashes_verified':True,'temporary_expansion_for_recomputation':True,
        'current_videos_not_duplicated':True,'standalone_metric_reproduction_passed':True},indent=2)+'\n')
    print(result.stdout.strip());print('Compressed',raw_bytes,'raw bytes to',archive.stat().st_size,'bytes.')


if __name__=='__main__':main()
