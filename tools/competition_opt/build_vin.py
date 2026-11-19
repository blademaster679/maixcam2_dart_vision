"""Compile/link the live entry against exactly the tested business objects."""
from pathlib import Path
import json,shlex,shutil,subprocess
from remote import ROOT,OUT,sha
out=OUT/'build-vin';out.mkdir(exist_ok=False)
source=ROOT/'tools/os04a10_highfps/business_capture.cpp'
isolated_headers=ROOT/'.maixpy/business-full180-v10';headers={}
for name in ('ax_middleware.hpp','maix_camera.hpp','maix_video.hpp'):
 p=isolated_headers/name
 if p.exists():shutil.copyfile(p,out/name);headers[name]=sha(p)
flags={k:shlex.split(v) for line in (ROOT/'build/main/CMakeFiles/main.dir/flags.make').read_text().splitlines() if ' = ' in line for k,v in [line.split(' = ',1)]}
link=shlex.split((ROOT/'build/CMakeFiles/dart_green_detect.dir/link.txt').read_text())
obj=out/'business_capture.o'
cmd=[link[0],'-I'+str(out),*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-O2','-c',str(source),'-o',str(obj)]
with (out/'compile.log').open('w') as log:r=subprocess.run(cmd,cwd=ROOT/'build',stdout=log,stderr=subprocess.STDOUT)
if r.returncode:raise RuntimeError('VIN entry compile failed')
objects=[str(p) for p in sorted((OUT/'build-final').glob('*.o')) if p.name!='board_full_replay.o']
link=[x for x in link if x not in ['main/libmain.a','CMakeFiles/dart_green_detect.dir/exe_src.c.o']]
link[1:1]=['-Wl,--as-needed',str(obj),*objects];binary=out/'business_capture';link[link.index('-o')+1]=str(binary)
with (out/'link.log').open('w') as log:r=subprocess.run(link,cwd=ROOT/'build',stdout=log,stderr=subprocess.STDOUT)
if r.returncode:raise RuntimeError('VIN entry link failed')
(out/'BUILD_PROVENANCE.json').write_text(json.dumps({'compile':cmd,'link':link,'isolated_header_sha256':headers,
 'business_build_sha256':sha(OUT/'build-final/BUILD_PROVENANCE.json'),'binary_sha256':sha(binary),
 'scope':'compile/link only, no live VIN or sensor operation',
 'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [source,source.parent/'official_capture.cpp',source.parent/'vin_camera_settings.hpp',source.parent/'vin_nv21_frame.hpp']}},indent=2)+'\n')
print(binary)
