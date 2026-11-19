"""Compile a diagnostic entry against the unchanged, tested business objects."""
from pathlib import Path
import argparse,hashlib,json,shlex,subprocess

ROOT=Path(__file__).resolve().parents[2]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    tested=ROOT/'artifacts/competition_opt_20261117/build-final'
    provenance=json.loads((tested/'BUILD_PROVENANCE.json').read_text())
    assert all(sha(ROOT/n)==h for n,h in provenance['source_sha256'].items())
    flags={k:shlex.split(v) for line in (ROOT/'build/main/CMakeFiles/main.dir/flags.make').read_text().splitlines()
           if ' = ' in line for k,v in [line.split(' = ',1)]}
    link=shlex.split((ROOT/'build/CMakeFiles/dart_green_detect.dir/link.txt').read_text())
    source=Path(__file__).with_name('crop_probe.cpp');obj=out/'crop_probe.o'
    compile=[link[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-O2','-c',str(source),'-o',str(obj)]
    with (out/'compile.log').open('w') as log:r=subprocess.run(compile,cwd=ROOT/'build',stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise SystemExit('Probe compile failed; see '+str(out/'compile.log'))
    objects=[p for p in sorted(tested.glob('*.o')) if p.name!='board_full_replay.o']
    assert len(objects)==9
    link=[x for x in link if x not in ('main/libmain.a','CMakeFiles/dart_green_detect.dir/exe_src.c.o')]
    link[1:1]=['-Wl,--as-needed',str(obj),*[str(p) for p in objects]]
    binary=out/'crop_probe';link[link.index('-o')+1]=str(binary)
    with (out/'link.log').open('w') as log:r=subprocess.run(link,cwd=ROOT/'build',stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise SystemExit('Probe link failed; see '+str(out/'link.log'))
    (out/'BUILD_PROVENANCE.json').write_text(json.dumps({'compile':compile,'link':link,'source_sha256':sha(source),
        'tested_business_objects_sha256':{p.name:sha(p) for p in objects},'binary_sha256':sha(binary),
        'scope':'Independent crop diagnosis only; business objects unchanged; human-centered results are not recall.'},indent=2)+'\n')
    print(binary)


if __name__=='__main__':main()
