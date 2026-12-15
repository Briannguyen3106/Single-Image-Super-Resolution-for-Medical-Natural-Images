"""CPU metadata/serialization/optimizer-state tests and simulated control flow; no training."""
import ast,copy,hashlib,json,math,random,sys,tempfile,time
from pathlib import Path
import nbformat
sys.stdout.reconfigure(encoding='utf8')
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'lesson_20_srgan_paired_continue_to30_kaggle_b32.ipynb'
n=json.loads(path.read_text(encoding='utf8'))
old=json.loads((ROOT/'lesson_19_srgan_paired_ablation_kaggle_b32.ipynb').read_text(encoding='utf8'))
src=lambda book,i:''.join(book['cells'][i]['source'])
checks={}
def check(k,v):
    assert v,k
    checks[k]=True
nbformat.validate(nbformat.from_dict(n))
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code':
        compile(c['source'],f'lesson20-cell{i}','exec')
        check(f'cell{i}_unexecuted',c['execution_count'] is None and not c['outputs'])
for i in [4,8,9,13,14,16,17,19]:check(f'same_data_models_loss_preflight_metrics_driver_cell{i}',src(n,i)==src(old,i))
check('target30_start10_locked','PILOT_EPOCHS=30' in src(n,6) and 'CONTINUE_FROM_EPOCH=10' in src(n,6) and 'PILOT_EPOCHS==30' in src(n,11))
check('only_result_archives_autoselected',"rglob('srgan_start_*.zip')" not in src(n,2))
check('requires_both_last_checkpoints',"assert all((BUNDLE_ROOT/'arms'/a/'last.pt').is_file() for a in ARM_ORDER)" in src(n,11))
check('no_fresh_training_fallback',"epoch=0;history=[]" not in src(n,11) and "raise AssertionError('Thiếu last.pt" in src(n,11))
check('marker_and_parent_hash_guards',"json.loads(marker_path.read_text())==expected_marker" in src(n,11) and "sha256(BUNDLE_ROOT/'arms'/a/filename)==expected" in src(n,11))
check('never_writes_parent_checkpoint',"original=BUNDLE_ROOT/'arms'/a/filename" in src(n,11) and "target=PAIR_DIR/'arms'/a/filename" in src(n,11))
check('target_export20','srgan_result_ablation20_' in src(n,23))
check('first_view_epoch30','VIEW_EPOCH=30' in src(n,21))
provenance=json.loads((ROOT/'outputs/code_audit/lesson20_parent_provenance.json').read_text())
PARENT_CONFIGS=provenance['parent_configs'];HASHES=provenance['parent_checkpoint_sha256']
parent=Path(provenance['parent_run'])
constants={}
for node in ast.parse(src(n,11)).body:
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ['PARENT_PAIR_ID','PARENT_CONFIGS','PARENT_CHECKPOINT_SHA256']:
        constants[node.targets[0].id]=ast.literal_eval(node.value)
check('parent_constants_match_provenance',constants['PARENT_CONFIGS']==PARENT_CONFIGS and constants['PARENT_CHECKPOINT_SHA256']==HASHES)

import numpy as np
import torch
from torch import nn
torch.set_num_threads(4)
env={'torch':torch,'nn':nn,'np':np,'random':random,'json':json,'Path':Path,'copy':copy,
     'hashlib':hashlib,'math':math,'PILOT_EPOCHS':30,'CONTINUE_FROM_EPOCH':10,'ARM_ORDER':['A','B'],
     **constants}
defs=[x for x in ast.parse(src(n,11)).body if isinstance(x,ast.FunctionDef)]
exec(compile(ast.Module(body=defs,type_ignores=[]),'<resume_functions_only>','exec'),env)
for arm in ['A','B']:
    cfg=env['expected_arm_config'](arm)
    changed={k for k in cfg if k not in PARENT_CONFIGS[arm] or cfg[k]!=PARENT_CONFIGS[arm][k]}
    check(arm+'_only_extension_metadata_config_changed',changed=={'kind','pilot_epochs','revision_scope','extension_parent_pair','extension_start_epoch','extension_parent_last_sha256'})
a,b=env['expected_arm_config']('A'),env['expected_arm_config']('B')
check('A_B_only_arm_adv_differ',{k for k in a if a[k]!=b[k]}=={'arm','lambda_adv'})

def equal_tree(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b

print('Testing six actual parent checkpoints on CPU; no models executed...',flush=True)
protected=['G','D','optimizer_G','optimizer_D','scheduler_G','scheduler_D','history','rng','early',
           'epoch','pending_validation','pending_train','best_lpips','best_psnr','runtime']
with tempfile.TemporaryDirectory(dir=ROOT/'outputs/code_audit',prefix='lesson20_resume_') as td:
    for arm in ['A','B']:
        for filename,expected in HASHES[arm].items():
            p=parent/'arms'/arm/filename
            with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            check(arm+'_'+filename+'_parent_hash',actual==expected)
            original=torch.load(p,map_location='cpu',weights_only=True)
            changed=env['migrate_parent_payload'](original,arm,filename,actual)
            check(arm+'_'+filename+'_all_state_objects_preserved',all(changed[k] is original[k] for k in protected))
            check(arm+'_'+filename+'_old_metadata_unchanged',original['config']==PARENT_CONFIGS[arm])
            if filename=='last.pt':
                target=Path(td)/'arms'/arm/'last.pt';target.parent.mkdir(parents=True,exist_ok=True)
                torch.save(changed,target)
                reloaded=torch.load(target,map_location='cpu',weights_only=True)
                check(arm+'_serialized_state_values_unchanged',all(equal_tree(reloaded[k],original[k]) for k in protected))
                check(arm+'_serialized_config20',reloaded['config']==env['expected_arm_config'](arm))
                try:env['migrate_parent_payload'](original,arm,'last.pt','wrong_hash')
                except AssertionError:checks[arm+'_wrong_parent_hash_rejected']=True
                else:raise AssertionError('Accepted wrong parent hash')
                other='B' if arm=='A' else 'A'
                try:env['migrate_parent_payload'](original,other,'last.pt',HASHES[other]['last.pt'])
                except AssertionError:checks[arm+'_cross_arm_parent_rejected']=True
                else:raise AssertionError('Accepted wrong arm')
                del reloaded
            del original,changed

    # Real architecture/Adam load on CPU to check trained moments/step counters survive activation.
    classes=[x for x in ast.parse(src(n,8)).body if isinstance(x,ast.ClassDef) and x.name in
             ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator']]
    exec(compile(ast.Module(body=classes,type_ignores=[]),'<architectures_only>','exec'),env)
    env.update(G=env['SRResNet'](),D=env['SRGANDiscriminator'](),PAIR_DIR=Path(td),
        initial_control=torch.load(parent/'initial_control.pt',map_location='cpu',weights_only=True),
        runtime={'isolated_CPU_resume_test':True},LAMBDA_PIXEL=54.198932140226525,
        ADAM_BETAS=(.9,.99),LR_MILESTONES=[50000,100000,200000,300000],LR_GAMMA=.5)
    for arm in ['A','B']:
        original=torch.load(parent/'arms'/arm/'last.pt',map_location='cpu',weights_only=True)
        env['activate_arm'](arm)
        check(arm+'_activation_starts_at10_with_history11',env['epoch']==10 and len(env['history'])==11 and not env['pending_validation'])
        check(arm+'_actual_G_state_loaded',equal_tree(env['G'].state_dict(),original['G']))
        d_expected=env['initial_control']['D'] if arm=='A' else original['D']
        check(arm+'_actual_D_state_loaded',equal_tree(env['D'].state_dict(),d_expected))
        for opt_name in ['optimizer_G','optimizer_D']:
            check(arm+'_'+opt_name+'_trained_moments_steps_preserved',equal_tree(env[opt_name].state_dict()['state'],original[opt_name]['state']))
        check(arm+'_actual_schedulers_preserved',env['scheduler_G'].last_epoch==240 and env['scheduler_D'].last_epoch==(240 if arm=='B' else 0))
        check(arm+'_early_and_CPU_RNG_preserved',env['early']==original['early'] and torch.equal(torch.get_rng_state(),original['rng']['cpu']))
        del original

# Exercise unchanged actual driver at the new bounds with stubbed train/validation functions.
nodes=ast.parse(src(n,19)).body
start=next(i for i,x in enumerate(nodes) if isinstance(x,ast.Assert) and 'metrics_setup_ready' in ast.unparse(x))
driver=compile(ast.Module(body=nodes[start:],type_ignores=[]),'<actual_paired_driver>','exec')
with tempfile.TemporaryDirectory(dir=ROOT/'outputs/code_audit',prefix='lesson20_flow_') as td:
    ns={'ARM_ORDER':['A','B'],'PILOT_EPOCHS':30,'PAIR_DIR':Path(td),'SESSION_BUDGET_HOURS':10.,
        'session_started':time.monotonic(),'time':time,'metrics_setup_ready':True,'inference_setup_ready':True,
        'training_incomplete':False,'train_calls':[],'val_calls':[],'did_fail':False}
    def activate(name):
        ns.update(ARM=name,epoch=10,history=[{'epoch':e,'validation_seconds':0,'training':{'train_seconds':0}} for e in range(11)],
            early={'stopped':False},pending_validation=False,preflight_ready=False,run_dir=Path(td)/name)
        ns['run_dir'].mkdir(exist_ok=True)
    def train():ns['epoch']+=1;ns['train_calls'].append((ns['ARM'],ns['epoch']));ns['pending_validation']=True
    def validate():
        if ns['ARM']=='B' and ns['epoch']==15 and not ns['did_fail']:
            ns['did_fail']=True;raise RuntimeError('intentional B validation failure')
        ns['val_calls'].append((ns['ARM'],ns['epoch']));ns['history'].append({'epoch':ns['epoch'],'validation_seconds':0,'training':{'train_seconds':0}});ns['pending_validation']=False
    ns.update(activate_arm=activate,train_epoch=train,validate_epoch=validate,
              preflight_arm=lambda:ns.update(preflight_ready=True),save_gan=lambda name:(ns['run_dir']/name).write_text('stub'))
    activate('A')
    try:exec(driver,ns)
    except RuntimeError:pass
    else:raise AssertionError('Missing intentional validation failure')
    check('B15_retry_stays_pending',ns['ARM']=='B' and ns['epoch']==15 and ns['pending_validation'])
    exec(driver,ns)
    expected=[(a,e) for a in ['A','B'] for e in range(11,31)]
    check('only_train_epoch11_through30_each_arm',ns['train_calls']==expected)
    check('no_revalidation_or_duplication_0_through10',ns['val_calls']==expected)
    before=list(ns['train_calls']);exec(driver,ns)
    check('completed30_no_more_updates',ns['train_calls']==before)

report={'passed':True,'checks':checks,'check_count':len(checks),'notebook':str(path),
        'notebook_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_epoch':10,'target_epoch':30,'new_epochs_per_arm':20,'new_G_updates_total':960,
        'notebook_cells_executed':0,'model_forward_backward_executed':False,'optimizer_updates':0,
        'scope':'CPU metadata/state roundtrips and trained Adam activation; actual paired driver simulated.',
        'limitations':'No real epoch11+ training, batch32 preflight or runtime/quality on Kaggle observed.'}
(ROOT/'outputs/code_audit/lesson20_delivery_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print('PASS',len(checks),'checks. No notebook cells, model forward/backward or optimizer updates.',flush=True)
