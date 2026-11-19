"""Freeze reproducible evidence, explicitly excluding credentials and local device state."""
from pathlib import Path
import difflib,hashlib,json,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/competition_opt_20261117'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
# Failed preservation checks must be deliverable, not hidden by the packager.
assert json.loads((OUT/'PRESERVATION_CHECK.json').read_text())['verification_complete']
assert json.loads((OUT/'COMPARISON.json').read_text())['complete']
assert json.loads((OUT/'ASYNC_AB.json').read_text())['complete']
assert json.loads((OUT/'ASYNC_PROTOCOL_VALIDATION.json').read_text())['passed']
source=OUT/'reproduction/current'
paths=[*ROOT.glob('main/src/*.cpp'),*ROOT.glob('main/include/dart/*.hpp'),*ROOT.glob('tools/competition_opt/*.py'),
 ROOT/'tools/competition_opt/README_zh.md',ROOT/'config/green_detector_full180_competition.conf',ROOT/'models/runtime/V6_SHA256.json',
 ROOT/'tools/model_position/analyze.py',ROOT/'tools/model_position/async_accuracy.py',ROOT/'tools/full180_v6/analyze.py',
 ROOT/'tools/full180_v6/board_full_replay.cpp',ROOT/'tools/full180_v6/range_lut.hpp',ROOT/'tools/full180_v6/build.py',
 ROOT/'tools/video_replay/board_nv21_replay.cpp',ROOT/'tools/os04a10_highfps/business_capture.cpp',
 ROOT/'tools/os04a10_highfps/official_capture.cpp',ROOT/'tools/os04a10_highfps/vin_nv21_frame.hpp',
 ROOT/'tools/os04a10_highfps/vin_camera_settings.hpp',*ROOT.glob('tests/test*cpp'),
 ROOT/'tests/CMakeLists.txt',ROOT/'tests/stubs/maix_image.hpp',ROOT/'README.md']
for p in paths:
 dest=source/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
diff=[]
for before in sorted((OUT/'baseline').rglob('*')):
 if not before.is_file():continue
 rel=before.relative_to(OUT/'baseline');after=ROOT/rel
 if after.is_file() and before.read_bytes()!=after.read_bytes():
  diff.extend(difflib.unified_diff(before.read_text().splitlines(True),after.read_text().splitlines(True),fromfile='a/'+str(rel),tofile='b/'+str(rel)))
for p in paths:
 rel=p.relative_to(ROOT)
 if str(rel).startswith(('tools/competition_opt/','config/green_detector_full180_competition.conf')):
  diff.extend(difflib.unified_diff([],p.read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+str(rel)))
(OUT/'CHANGES_FROM_TURN_START.patch').write_text(''.join(diff))
models=OUT/'reproduction/models';models.mkdir(exist_ok=True)
for name in ('dart_target_pose.mud','dart_target_pose_vnpu.axmodel'):
 shutil.copyfile(ROOT/'artifacts/v6_takeover_20261113/replay/models'/name,models/name)
sdk=json.loads((ROOT/'artifacts/model_position_unthrottled_20261117/SDK_BUILD_DEPENDENCIES.json').read_text())
for path,expected in sdk['linked_static_archives_sha256'].items():assert sha(Path(path))==expected,path
sdk['reverified_for_build']='build-final/BUILD_PROVENANCE.json'
(OUT/'SDK_BUILD_DEPENDENCIES.json').write_text(json.dumps(sdk,indent=2)+'\n')
recompute='''from pathlib import Path
import hashlib,json,subprocess,sys
root=Path(__file__).resolve().parent
names=['METRICS.json','REVIEWED_STREAMS.json','FAILURES.json','COMPARISON.json','ASYNC_AB.json',
       'ASYNC_REVIEW_METRICS.json','FUSION_DIAGNOSTICS.json','PERFORMANCE_WINDOW_ACCURACY.json','ASYNC_PROTOCOL_VALIDATION.json']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={n:sha(root/n) for n in names}
for tool in ['model_position/analyze.py','competition_opt/analyze_async.py','model_position/async_accuracy.py',
             'competition_opt/fusion_diagnostics.py','competition_opt/score_performance_windows.py','competition_opt/audit_async.py']:
 subprocess.run([sys.executable,str(root/'reproduction/current/tools'/tool),'--root',str(root)],
                check=True,stdout=subprocess.DEVNULL)
assert before=={n:sha(root/n) for n in names}, 'Recomputed metrics differ from supplied metrics'
print('PASS: all nine metric/audit files reproduced byte-for-byte using Python standard library.')
'''
(OUT/'recompute_metrics_from_bundle.py').write_text(recompute)
result=subprocess.run([sys.executable,str(OUT/'recompute_metrics_from_bundle.py')],capture_output=True,text=True)
if result.returncode:raise RuntimeError(result.stdout+result.stderr)
(OUT/'RECOMPUTE_VALIDATION.json').write_text(json.dumps({'passed':True,'output':result.stdout.strip(),
 'method':'Python standard library, offline, all nine metric/audit files byte-identical'},indent=2)+'\n')
(OUT/'BUNDLE_README_zh.txt').write_text('解压后在本目录执行：\npython3 recompute_metrics_from_bundle.py\n仅需Python标准库，不连接设备。\n报告：REPORT_zh.md；最终结果：results/；未采用的试验：iteration1/、iteration2/。\n源码、差异、编译记录、模型和原始日志均有SHA256。未包含.maixpy或凭据。\n原视频不重复打包，BOARD_INPUTS.json列出原片SHA。\n本包是独立验证交付，不是部署包；VIN入口仅编译，未进行现场相机联测。\n')
excluded={'host-build','inputs'}
files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.relative_to(OUT).parts[0] not in excluded and
 '__pycache__' not in p.parts and p.suffix not in ('.o','.pyc') and p.name!='FILES_SHA256.json')
assert all('.maixpy' not in p.parts for p in files)
manifest={str(p.relative_to(OUT)):sha(p) for p in files}
(OUT/'FILES_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
dest=OUT.with_suffix('.zip')
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files+[OUT/'FILES_SHA256.json']:z.write(p,OUT.name+'/'+str(p.relative_to(OUT)))
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 for name,digest in manifest.items():
  with z.open(OUT.name+'/'+name) as f:
   h=hashlib.sha256()
   for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
  assert h.hexdigest()==digest,name
Path(str(dest)+'.sha256').write_text(sha(dest)+'  '+dest.name+'\n')
print(result.stdout.strip());print(dest,'bytes',dest.stat().st_size,'files',len(files)+1)
