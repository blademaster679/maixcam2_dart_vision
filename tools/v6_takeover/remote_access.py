"""Use existing SSH authentication; never serialize credentials."""
from pathlib import Path
import base64,dataclasses,json,os,subprocess,sys

ROOT=Path(__file__).resolve().parents[2]
BOARD_HOST='10.11.104.1'
# 100.110.130.6 is the WSL host, not the training-data machine.
# Use the pre-existing Windows SSH alias and its saved identity/host key.
WINDOWS_TARGET='rog8plus'
NATIVE_SSH=Path('/mnt/c/Windows/System32/OpenSSH/ssh.exe')
NATIVE_POWERSHELL=Path('/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')
sys.path.insert(0,'/home/blade_master/pnx/maixpy-skill/maixpy/scripts')
os.environ['PATH']=str(ROOT/'.maixpy/host-tools/sshpass/usr/bin')+os.pathsep+os.environ['PATH']

def board_device():
    from maixpy_skill.config import get_device
    return dataclasses.replace(get_device(),host=BOARD_HOST)

def known_board_identity():
    hosts=Path('/home/blade_master/.ssh/known_hosts')
    for host in [BOARD_HOST,'10.11.105.1']:
        result=subprocess.run(['ssh-keygen','-F',host,'-f',str(hosts)],capture_output=True,text=True)
        if result.returncode==0:
            fingerprints=subprocess.run(['ssh-keygen','-lf','-'],input=result.stdout,capture_output=True,text=True)
            return host,[line.split()[1] for line in fingerprints.stdout.splitlines() if len(line.split())>=2]
    raise RuntimeError('No existing trusted host key for the board; do not auto-accept a new identity.')

def configure_board_ssh():
    from maixpy_skill import ssh
    alias,fingerprints=known_board_identity()
    ssh.DEFAULT_SSH_OPTIONS=['-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes']
    if alias!=BOARD_HOST:ssh.DEFAULT_SSH_OPTIONS+=['-o','HostKeyAlias='+alias]
    return alias,fingerprints

def board_run(command,timeout=40):
    from maixpy_skill import ssh
    configure_board_ssh()
    result=ssh.run_ssh(board_device(),command,timeout=timeout)
    return result

def windows_run(script,timeout=50):
    prefix="[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); $ErrorActionPreference='Stop'; "
    # Windows OpenSSH's default cmd.exe has a short command-line limit.
    # Keep authentication unchanged and send the actual script over stdin.
    bootstrap="[Console]::InputEncoding=New-Object System.Text.UTF8Encoding($false); $payload=[Console]::In.ReadToEnd(); & ([ScriptBlock]::Create($payload))"
    encoded=base64.b64encode(bootstrap.encode('utf-16le')).decode('ascii')
    command=[str(NATIVE_SSH),'-o','BatchMode=yes','-o','ConnectTimeout=8',WINDOWS_TARGET,
        'powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',encoded]
    return subprocess.run(command,input=(prefix+script).encode('utf-8'),capture_output=True,timeout=timeout)

def windows_local_run(script,timeout=50):
    """Read the explicitly identified WSL Windows host; no SSH trust changes."""
    prefix="[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); $ErrorActionPreference='Stop'; "
    encoded=base64.b64encode((prefix+script).encode('utf-16le')).decode('ascii')
    return subprocess.run([str(NATIVE_POWERSHELL),'-NoProfile','-NonInteractive','-EncodedCommand',encoded],capture_output=True,timeout=timeout)

def decode_windows(result):
    if result.returncode:raise RuntimeError(result.stderr.decode('utf-8',errors='replace'))
    return json.loads(result.stdout.decode('utf-8-sig').strip())
