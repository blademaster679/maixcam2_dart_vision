"""Cache only the three exact audited source videos; do not copy device configs."""
from pathlib import Path
import base64,json,subprocess,time
from remote import ROOT,OUT,sha,save,previous

def main():
    locked=json.loads((ROOT/'artifacts/v6_takeover_20261113/PROTOCOL_LOCK.json').read_text())
    folder=OUT/'inputs';folder.mkdir(exist_ok=True)
    manifest=[]
    for item in locked['videos']:
        if item['clip'] not in [31,32,33]:continue
        dest=folder/('clip%d.mp4'%item['clip']);part=dest.with_suffix('.mp4.partial')
        if not dest.exists():
            if part.exists():raise SystemExit('Existing partial copy requires inspection: '+str(part))
            path=item['path'].replace("'","''")
            script="$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';$f=[IO.File]::OpenRead('"+path+"');try{$f.CopyTo([Console]::OpenStandardOutput())}finally{$f.Dispose()}"
            encoded=base64.b64encode(script.encode('utf-16le')).decode('ascii')
            cmd=[str(previous.NATIVE_SSH),'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8',previous.WINDOWS_TARGET,
                 'powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',encoded]
            started=time.monotonic()
            with part.open('xb') as data, (OUT/('fetch_clip%d.log'%item['clip'])).open('wb') as log:
                proc=subprocess.Popen(cmd,stdout=data,stderr=log)
                try:
                    while proc.poll() is None:
                        if time.monotonic()-started>900:proc.kill();raise RuntimeError('Video transfer timeout')
                        print('clip',item['clip'],'local_bytes',part.stat().st_size,flush=True)
                        time.sleep(10)
                    if proc.returncode:raise RuntimeError('Video SSH transfer failed; see log')
                finally:
                    if proc.poll() is None:proc.kill()
                    proc.wait()
            if sha(part)!=item['source_sha256']:raise RuntimeError('Video hash mismatch: '+str(part))
            part.rename(dest)
        if sha(dest)!=item['source_sha256']:raise RuntimeError('Cached source hash mismatch')
        manifest.append({'clip':item['clip'],'source':item['path'],'local':str(dest.relative_to(ROOT)),
                         'sha256':sha(dest),'bytes':dest.stat().st_size,'frames':item['frames'],
                         'width':item['width'],'height':item['height'],'fps':item['fps'],'exposure_us':item['exposure_us']})
        save('INPUTS.json',manifest)
        print('verified clip',item['clip'],flush=True)
if __name__=='__main__':main()
