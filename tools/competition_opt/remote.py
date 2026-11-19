"""Existing strict SSH trust/authentication, with a new isolated test directory."""
from pathlib import Path
import importlib.util
import json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/competition_opt_20261117'
REMOTE='/root/green_competition_opt3_20261117'
OLD_REMOTE='/root/green_model_position_20261117'
spec=importlib.util.spec_from_file_location('existing_board_remote',ROOT/'tools/full180_v6/remote.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
sha=base.sha;run=base.run;device=base.device;ssh=base.ssh;preflight=base.preflight
def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
