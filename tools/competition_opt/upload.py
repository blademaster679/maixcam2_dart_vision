import json,shlex,subprocess
import remote as r
local=r.OUT/'build-final/board_full_replay';name='optimized_replay';device=r.device()
with (r.OUT/'upload.log').open('a') as log:
 status=subprocess.run(r.ssh.scp_to_command(device,str(local),r.REMOTE+'/'+name),env=r.ssh.command_env(device),
                       stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
if status:raise RuntimeError('Binary upload failed')
check=r.run('sha256sum '+shlex.quote(r.REMOTE+'/'+name))
assert check.returncode==0 and check.stdout.split()[0]==r.sha(local)
manifest=json.loads((r.OUT/'STAGED_SHA256.json').read_text());manifest[name]=r.sha(local);r.save('STAGED_SHA256.json',manifest)
print('Uploaded and verified',name,r.sha(local))
