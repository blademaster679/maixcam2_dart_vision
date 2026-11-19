#!/usr/bin/env python3
"""Upload only reviewed input files/model to a new isolated board directory."""
import json, shlex, subprocess
import remote as r

def upload(local, dest):
    device=r.device()
    command=r.ssh.scp_to_command(device,str(local),dest)
    with (r.OUT/'upload.log').open('a') as log:
        status=subprocess.run(command,env=r.ssh.command_env(device),stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
    if status:raise RuntimeError('SCP failed; see upload.log')

def main():
    # This directory was created by this session before a local scp env failure.
    status=r.run('test -d '+shlex.quote(r.REMOTE+'/inputs')+' && test -d '+shlex.quote(r.REMOTE+'/models'))
    if status.returncode:raise RuntimeError('Expected isolated directory missing')
    files=[]
    for clip in (31,32,33):
        files.append((r.OUT/f'inputs/clip{clip}.mp4',f'inputs/clip{clip}.mp4'))
    for name in ('dart_target_pose.mud','dart_target_pose_vnpu.axmodel'):
        files.append((r.ROOT/'artifacts/v6_takeover_20261113/replay/models'/name,'models/'+name))
    manifest={}
    for local,rel in files:
        upload(local,r.REMOTE+'/'+rel)
        digest=r.sha(local)
        result=r.run('sha256sum '+shlex.quote(r.REMOTE+'/'+rel),timeout=60)
        if result.returncode or result.stdout.split()[0]!=digest:raise RuntimeError('Board hash mismatch '+rel)
        manifest[rel]={'sha256':digest,'bytes':local.stat().st_size,'board_verified':True}
        print('Uploaded and verified:',rel,flush=True)
    r.save('BOARD_INPUTS.json',manifest)

if __name__=='__main__':main()
