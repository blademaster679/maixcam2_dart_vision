#!/usr/bin/env python3
"""Build all current business objects, never link a stale main/libmain.a."""
from pathlib import Path
import argparse,json,shlex,subprocess
from remote import ROOT,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'BUILD_INCOMPLETE').write_text('Build not yet validated.\n')
    build=ROOT/'build'
    flags_path=build/'main/CMakeFiles/main.dir/flags.make'
    link_path=build/'CMakeFiles/dart_green_detect.dir/link.txt'
    flags={k:shlex.split(v) for line in flags_path.read_text().splitlines() if ' = ' in line for k,v in [line.split(' = ',1)]}
    original=shlex.split(link_path.read_text())
    sources=sorted(p for p in (ROOT/'main/src').glob('*.cpp') if p.name!='main.cpp')
    sources.append(ROOT/'tools/full180_v6/board_full_replay.cpp')
    inputs=sources+sorted((ROOT/'main/include/dart').glob('*.hpp'))+[ROOT/'tools/video_replay/board_nv21_replay.cpp',ROOT/'tools/full180_v6/range_lut.hpp']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    commands=[];objects=[]
    for source in sources:
        obj=out/(source.stem+'.o')
        cmd=[original[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-O2','-c',str(source),'-o',str(obj)]
        commands.append(cmd)
        with (out/(source.stem+'.log')).open('w') as log:
            result=subprocess.run(cmd,cwd=build,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise SystemExit('compile failed: '+source.name)
        objects.append(str(obj));print('compiled',source.name,flush=True)
    link=[x for x in original if x not in ['main/libmain.a','CMakeFiles/dart_green_detect.dir/exe_src.c.o']]
    link[1:1]=['-Wl,--as-needed',*objects]
    binary=out/'board_full_replay';link[link.index('-o')+1]=str(binary)
    with (out/'link.log').open('w') as log:
        result=subprocess.run(link,cwd=build,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise SystemExit('link failed')
    if hashes!={str(p.relative_to(ROOT)):sha(p) for p in inputs}:raise SystemExit('Source changed during build')
    manifest={'source_sha256':hashes,'compile':commands,'link':link,'binary_sha256':sha(binary),
              'build_flags_sha256':sha(flags_path),'link_template_sha256':sha(link_path),'scope':'isolated native green pipeline + V6 float NPU; SDK read-only'}
    (out/'BUILD_PROVENANCE.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'BUILD_INCOMPLETE').unlink();print(binary)
if __name__=='__main__':main()
