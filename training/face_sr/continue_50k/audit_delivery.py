"""Audit delivered continuation and real parent tensors; never forward or train."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE));sys.path.insert(0,str(HERE))
from continuation import load_parent
from policy import PARENT_SHA,WEIGHTS,acceptance
from model_arch import MSRResNet


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    torch.set_num_threads(2)
    delivery=json.loads((HERE/'delivery.json').read_text('utf-8'))
    notebook=ROOT/delivery['notebook']
    assert digest(notebook)==delivery['sha256']
    parent=ROOT/'outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256/payload'
    old=json.loads((parent/'run_config.json').read_text('utf-8'))
    config=json.loads((HERE/'config.json').read_text('utf-8'))
    expected=config|{'input_identity':old['input_identity'],'source_G_sha256':old['source_G_sha256'],
                     'source_hashes':delivery['source_hashes']}
    last=load_parent(parent/'last.pt',expected)
    assert digest(parent/'last.pt')==PARENT_SHA
    assert last['state']['cursor']==20002 and last['state']['step']==20000
    steps=[int(v['step']) for v in last['optimizer']['state'].values()]
    assert steps and set(steps)=={20000}
    model=MSRResNet(num_feat=64,num_block=16,upscale=4)
    model.load_state_dict(last['model'],strict=True)
    assert all(torch.isfinite(v).all() for v in last['model'].values())
    base=json.loads((parent/'evaluation/baseline_validation/complete.json').read_text('utf-8'))
    initial=json.loads((parent/'evaluation/update_0020000/complete.json').read_text('utf-8'))
    accepted,checks,scores=acceptance(base,initial,base,WEIGHTS)
    assert accepted,checks
    assets=json.loads((BASE/'assets_ready.json').read_text('utf-8'))
    assert digest(ROOT/assets['input_zip'])==assets['sha256']
    result=subprocess.run([sys.executable,'-X','utf8',str(HERE/'test_continuation.py')],
                          capture_output=True,text=True,encoding='utf-8',cwd=ROOT,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=120)
    (HERE/'tests.log').write_text(result.stdout+result.stderr,'utf-8')
    assert result.returncode==0,'See tests.log'
    report={'status':'passed','notebook':delivery['notebook'],'notebook_sha256':delivery['sha256'],
            'code_cells_parsed':4,'contract_tests':8,'parent_step':20000,'parent_cursor':20002,
            'parent_sha256':PARENT_SHA,'Adam_state_count':len(steps),'Adam_steps':sorted(set(steps)),
            'parent_model_strict_loaded':True,'parent_start_score':scores['candidate'],
            'parent_20k_passes_new_selection':True,'offline_assets_unchanged_sha256':assets['sha256'],
            'target_step':50000,'additional_updates':30000,'lr_start':1e-6,'lr_end':5e-7,
            'notebook_cells_executed':False,'pretrained_forward_executed':False,
            'optimizer_step_executed':False,'training_executed':False,'T4_continuation_runtime_verified':False}
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
