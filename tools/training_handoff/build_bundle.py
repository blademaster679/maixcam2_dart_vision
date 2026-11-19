#!/usr/bin/env python3
"""Build a portable ZIP; no training, video decoding or annotation approval."""
from pathlib import Path
import argparse,hashlib,json,shutil,zipfile
SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE.parents[1]
OUT=ROOT/'artifacts/training_handoff_20261111'
NAME='green_training_handoff'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,data):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True);destination=output/NAME
    if destination.exists():raise SystemExit('Output package directory already exists; use a new --output.')
    destination.mkdir()
    names=['kit.py','annotation.html','AGENTS.md','README_zh.md','START_AGENT.md','MODEL_CONTRACT.md',
           'requirements-prep.txt','requirements-train.txt','verify_package.py']
    for name in names:shutil.copyfile(SOURCE/name,destination/name)
    shutil.copytree(SOURCE/'tests',destination/'tests',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'tools/model/prepare_pulsar2.py',destination/'prepare_pulsar2.py')
    shutil.copytree(SOURCE/'configs',destination/'configs')
    # Frozen source metadata belongs to the kit, not to disposable replay runs.
    catalog=load(SOURCE/'metadata/catalog.json')
    assert sorted(row['clip'] for row in catalog)==list(range(31,38))
    save(destination/'metadata/catalog.json',catalog)
    schedule=load(SOURCE/'metadata/frame_schedule.json')
    assert set(schedule)=={str(n) for n in range(31,38)}
    assert sum(map(len,schedule.values()))==1260
    save(destination/'metadata/frame_schedule.json',schedule)
    weight=ROOT/'models/training/V4_best.pt'
    assert sha(weight)=='36b88031132473fdb8131be5a342aa449369d1a558fed645079f948f55295a25'
    (destination/'models').mkdir();shutil.copyfile(weight,destination/'models/V4_best.pt')
    save(destination/'videos.example.json',{str(n):f'YOUR_VIDEO_FOLDER/clip{n}.mp4' for n in range(31,38)})
    save(destination/'HANDOFF.json',dict(schema='dart-green-training-handoff/v1',created_date='2026-11-11',
        language='zh-CN',agent_instructions='AGENTS.md',user_start_prompt='START_AGENT.md',entrypoint='kit.py',
        required_external_inputs=['31--37 original videos','Python3.10/3.11','FFmpeg/ffprobe','compatible GPU PyTorch for training'],
        bundled_trainable_model='models/V4_best.pt',video_files_included=False,old_labeled_dataset_required=False,
        deployment=dict(exposure_us=2500,conversion_gain='LCG',gain='1x',rgb_processing=[480,360],model_input=320),
        split=dict(train=[31,32,34,36],val=[33],test=[35,37]),
        test_limitation='test35/37 use1000us; no independent2500us test is included',
        human_annotation=dict(required=True,expected_default_frames=1260,url='http://127.0.0.1:8765/',
            state_file='work/HUMAN_ACTION_REQUIRED.json',blocked_exit_code=3,ready_file='work/DATASET_READY.json',
            agent_must_not_approve_or_synthesize_labels=True),
        no_training_started=True,new_weights_created=0))
    if (SOURCE/'VALIDATION.md').exists():shutil.copyfile(SOURCE/'VALIDATION.md',destination/'VALIDATION.md')
    hashes={p.relative_to(destination).as_posix():sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    # Generated data/config paths must be relative to this handoff, never the source PC.
    for p in destination.rglob('*'):
        if p.suffix in ['.py','.md','.json','.txt','.html']:
            text=p.read_text(encoding='utf-8');assert '/home/blade_master/' not in text,str(p)
    save(destination/'PACKAGE_FILES.json',dict(schema=1,sha256=hashes))
    archive=output/(NAME+'_20261111.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(destination.rglob('*')):
            if p.is_file():z.write(p,arcname=f'{NAME}/'+p.relative_to(destination).as_posix())
    save(output/'PACKAGE_STATUS.json',dict(complete=True,zip_file=archive.name,zip_sha256=sha(archive),
        zip_bytes=archive.stat().st_size,package_files=len(hashes)+1,
        original_video_files_included=False,baseline_v4_pt_included=True,training_started=False,new_model_weights=0))
    print(json.dumps(load(output/'PACKAGE_STATUS.json'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
