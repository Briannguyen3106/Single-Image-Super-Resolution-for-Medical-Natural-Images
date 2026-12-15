import hashlib,json
from pathlib import Path
import torch
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parents[1]
status=json.loads((ROOT/'outputs/code_audit/lesson17_local_execution_status.json').read_text())
assert status['status']=='complete'
run=Path(status['run_dir'])
history=json.loads((run/'history.json').read_text())
config=json.loads((run/'config.json').read_text())
assert len(history)==6 and history[-1]['epoch']==5
initial=torch.load(run/'initial_control.pt',map_location='cpu',weights_only=True)
report={}
for filename in ['last.pt','best_lpips.pt','best_psnr.pt']:
    saved=torch.load(run/filename,map_location='cpu',weights_only=True)
    assert saved['config']==config and saved['pending_validation'] is False
    assert saved['history']==history[:saved['epoch']+1]
    assert saved['kind']=='srgan_checkpoint'
    r={'epoch':saved['epoch'],'all_model_and_optimizer_tensors_finite':True,'optimizers':{},'BN_batch_counter_delta':{}}
    for name in ['G','D']:
        assert all(torch.isfinite(v).all().item() for v in saved[name].values())
        deltas=[int(saved[name][k])-int(v) for k,v in initial[name].items() if k.endswith('num_batches_tracked')]
        expected=saved['epoch']*(1 if name=='G' else 3)*24
        assert set(deltas)=={expected},(filename,name,deltas,expected)
        r['BN_batch_counter_delta'][name]={'all_equal':expected,'tensors':len(deltas)}
        opt=saved['optimizer_'+name]
        steps=[]
        for state in opt['state'].values():
            assert all(not torch.is_tensor(v) or torch.isfinite(v).all().item() for v in state.values())
            if 'step' in state:steps.append(float(state['step']))
        if saved['epoch']:assert set(steps)=={saved['epoch']*24}
        else:assert not steps
        r['optimizers'][name]={'entries':len(steps),'step_values':sorted(set(steps))}
        r[name+'_state_tensors_changed']=sum(not torch.equal(v,initial[name][k]) for k,v in saved[name].items())
    if filename=='last.pt':assert saved['epoch']==5
    report[filename]=r
    del saved
source_hash=hashlib.file_digest((run/'source_srresnet.pt').open('rb'),'sha256').hexdigest()
assert source_hash==config['source_sha256']
out={'checkpoints':report,'source_SHA_unchanged':True,'actual_training_updates_per_optimizer':120,
    'BN_counter_accounting':'G+120/D+360; calibration and preflight left no extra BN updates',
    'audit_training_updates':0}
path=ROOT/'outputs/code_audit/lesson17_local_checkpoint_audit.json'
path.write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out,indent=2),flush=True)
