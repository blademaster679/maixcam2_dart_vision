import json,subprocess
import remote as r
if (r.OUT/'BOARD_PREFLIGHT.json').exists():raise SystemExit('Preflight already recorded')
d=r.preflight();r.save('BOARD_PREFLIGHT.json',d)
sdk='/home/blade_master/maix/MaixCDK'
r.save('SDK_PREFLIGHT.json',{'head':subprocess.check_output(['git','-C',sdk,'rev-parse','HEAD'],text=True).strip(),
                           'status':subprocess.check_output(['git','-C',sdk,'status','--porcelain'],text=True).splitlines()})
print(json.dumps({k:d[k] for k in ['hostname','maixpy_version','services','processes']},indent=2))
print('Protected files:',len(d['protected_files']))
