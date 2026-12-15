import ast,hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
from textwrap import dedent
import nbformat
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'lesson_16_srgan_kaggle_batch32_bnfix.ipynb'
raw=path.read_bytes();nb=json.loads(raw)
backup=ROOT/'outputs/notebook_backups'/('lesson16_before_performance_audit_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.ipynb')
backup.parent.mkdir(parents=True,exist_ok=True);backup.write_bytes(raw)
old_outputs=hashlib.sha256(json.dumps([(c.get('execution_count'),c.get('outputs')) for c in nb['cells']],sort_keys=True).encode()).hexdigest()
def replace_fn(cell,name,new_source):
    s=''.join(cell['source']);lines=s.splitlines()
    node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name)
    begin=min([node.lineno]+[d.lineno for d in node.decorator_list])-1
    lines[begin:node.end_lineno]=dedent(new_source).strip().splitlines()
    cell['source']='\n'.join(lines)+'\n'

# Pinned CPU batches + async H2D; num_workers/RNG/crop order unchanged.
c=nb['cells'][9];c['source']=''.join(c['source']).replace('num_workers=0,drop_last=False)', 'num_workers=0,drop_last=False,pin_memory=True)')
c=nb['cells'][19];s=''.join(c['source'])
s=s.replace("batch['lr'].to(DEVICE),batch['hr'].to(DEVICE)","batch['lr'].to(DEVICE,non_blocking=True),batch['hr'].to(DEVICE,non_blocking=True)")
c['source']=s

# Keep the original norm expression but aggregate finite checks on device and sync once.
replace_fn(nb['cells'][17],'grad_norm_finite','''
def grad_norm_finite(net):
    values=[p.grad for p in net.parameters() if p.grad is not None]
    assert values, 'Không có gradient.'
    norm=torch.stack([v.detach().norm() for v in values]).norm()
    finite=torch.stack([torch.isfinite(v).all() for v in values]).all()
    norm_value,finite_value=torch.stack((norm,finite.to(norm.dtype))).detach().cpu().tolist()
    assert finite_value==1 and math.isfinite(norm_value) and norm_value>0, 'Gradient NaN/Inf hoặc bằng0.'
    return norm_value
''')
c=nb['cells'][17];s=''.join(c['source'])
s=s.replace('features_sr=VGG(sr)\n        with torch.no_grad():features_hr=VGG(hr)',
    'with torch.no_grad():features_hr=VGG(hr)\n        features_sr=VGG(sr)')
s=s.replace("assert all(torch.isfinite(v).item() for v in [content,adv,total])", "assert torch.stack([torch.isfinite(v) for v in [content,adv,total]]).all().item()")
s=s.replace('content_value,adv_value,total_value=content.item(),adv.item(),total.item()',
    'content_value,adv_value,total_value=torch.stack((content,adv,total)).detach().cpu().tolist()')
old_result="""result={'loss_D':.5*(loss_real.item()+loss_fake.item()),
            'loss_D_real':loss_real.item(),'loss_D_fake':loss_fake.item(),
            'loss_content':content_value,'loss_adv':adv_value,'loss_G':total_value,
            'D_grad_norm':dn,'G_grad_norm':gn,
            'D_train_real_probability':real.detach().sigmoid().mean().item(),
            'D_train_fake_probability':fake.detach().sigmoid().mean().item()}"""
new_result="""real_value,fake_value,real_probability,fake_probability=torch.stack((
            loss_real.detach(),loss_fake.detach(),real.detach().sigmoid().mean(),
            fake.detach().sigmoid().mean())).cpu().tolist()
        result={'loss_D':.5*(real_value+fake_value),
            'loss_D_real':real_value,'loss_D_fake':fake_value,
            'loss_content':content_value,'loss_adv':adv_value,'loss_G':total_value,
            'D_grad_norm':dn,'G_grad_norm':gn,
            'D_train_real_probability':real_probability,
            'D_train_fake_probability':fake_probability}"""
assert old_result in s;s=s.replace(old_result,new_result);c['source']=s

# Return the already-copied prediction only when requested for preview; no prediction cache.
c=nb['cells'][13];s=''.join(c['source'])
s=s.replace('def measure_rgb_full(reference,prediction):','def measure_rgb_full(reference,prediction,return_prediction=False):')
s=s.replace("return {'PSNR_dB':psnr,'SSIM':ssim,'LPIPS':distance}",
    "scores={'PSNR_dB':psnr,'SSIM':ssim,'LPIPS':distance}\n    return (scores,prediction_cpu) if return_prediction else scores")
c['source']=s
c=nb['cells'][19];s=''.join(c['source'])
s=s.replace('scores=measure_rgb_full(hr_array,sr)',
    "if i==0:scores,sr_cpu=measure_rgb_full(hr_array,sr,return_prediction=True)\n        else:scores=measure_rgb_full(hr_array,sr)")
s=s.replace('            sr_cpu=as_hwc_numpy(sr)\n','')
s=s.replace("        del lr_array,hr_array,lr_cpu,sr\n", "        del lr_array,hr_array,lr_cpu,sr\n        if i==0:del sr_cpu,crop,hrcrop,images\n")
c['source']=s

# Build one CPU checkpoint snapshot per validation commit and serialize to best/last targets.
c=nb['cells'][19];s=''.join(c['source']);lines=s.splitlines()
node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='save_gan')
old_save='\n'.join(lines[node.lineno-1:node.end_lineno])
new_save=dedent('''
def make_gan_payload(records=None,early_state=None,lp=None,ps=None,pending=None):
    state={'kind':'srgan_checkpoint','config':config,'runtime':runtime,
        'G':G.state_dict(),'D':D.state_dict(),
        'optimizer_G':optimizer_G.state_dict(),'optimizer_D':optimizer_D.state_dict(),
        'epoch':epoch,'history':history if records is None else records,
        'early':early if early_state is None else early_state,
        'best_lpips':best_lpips if lp is None else lp,
        'best_psnr':best_psnr if ps is None else ps,
        'pending_validation':pending_validation if pending is None else pending,
        'pending_train':pending_train,'rng':rng_state()}
    return cpu_tree(state)

def save_gan(name,records=None,early_state=None,lp=None,ps=None,pending=None,payload=None):
    if payload is None:payload=make_gan_payload(records,early_state,lp,ps,pending)
    target=run_dir/name;tmp=target.with_name(target.name+'.tmp')
    torch.save(payload,tmp);tmp.replace(target)
''').strip()
s=s.replace(old_save,new_save)
old_commit="""if means['LPIPS']<best_lpips:save_gan('best_lpips.pt',next_history,next_early,next_lp,next_ps,False)
    if means['PSNR_dB']>best_psnr:save_gan('best_psnr.pt',next_history,next_early,next_lp,next_ps,False)
    save_gan('last.pt',next_history,next_early,next_lp,next_ps,False)"""
new_commit="""payload=make_gan_payload(next_history,next_early,next_lp,next_ps,False)
    if means['LPIPS']<best_lpips:save_gan('best_lpips.pt',payload=payload)
    if means['PSNR_dB']>best_psnr:save_gan('best_psnr.pt',payload=payload)
    save_gan('last.pt',payload=payload)
    del payload"""
assert old_commit in s;s=s.replace(old_commit,new_commit);c['source']=s

# After an OOM, do not retry the same large CUDA assembly for every remaining image.
c=nb['cells'][16];s=''.join(c['source'])
s=s.replace('val_core_in_use=VAL_CORE_LR\n','val_core_in_use=VAL_CORE_LR\nval_output_device=DEVICE\n')
c['source']=s
replace_fn(c,'infer_validation','''
@torch.inference_mode()
def infer_validation(network,lr_cpu):
    global sr_oom_fallbacks,val_core_in_use,val_output_device
    oom=False
    try:
        return infer_tiled(network,lr_cpu,core=val_core_in_use,halo=48,output_device=val_output_device)
    except torch.cuda.OutOfMemoryError:
        if DEVICE.type!='cuda':raise
        oom=True
    if oom:
        sr_oom_fallbacks+=1
        torch.cuda.empty_cache()
        val_core_in_use=64;val_output_device=torch.device('cpu')
        print('SR OOM: giữ core64/ghép CPU cho phần còn lại của phiên, không đổi tolerance.',flush=True)
        return infer_tiled(network,lr_cpu,core=64,halo=48,output_device=val_output_device)
''')
c['source']=''.join(c['source']).replace("'sr_oom_fallbacks_total':sr_oom_fallbacks}","'sr_oom_fallbacks_total':sr_oom_fallbacks,'assembly_device':str(val_output_device)}")
c=nb['cells'][19];c['source']=''.join(c['source']).replace("'validation_core_lr':val_core_in_use,'lpips_cpu_fallbacks'", "'validation_core_lr':val_core_in_use,'validation_assembly_device':str(val_output_device),'lpips_cpu_fallbacks'")

nb['cells'][0]['source']=''.join(nb['cells'][0]['source'])+dedent('''

Tối ưu30/10: pinned batches/nonblocking H2D, giảm đồng bộ scalar GPU, tính HR VGG trước
SR VGG để giảm peak memory, dùng lại bản SR CPU cho preview, một snapshot CPU cho
best/last trong mỗi validation commit. OOM inference chuyển core64/CPU đến hết phiên.
Không đổi Dataset RNG/num_workers, kiến trúc, công thức loss/Adam/BN policy, FP32,
50ảnh validation hoặc ngưỡng parity/early stopping. Chưa có benchmark T4 cho bản tối ưu.
''')
for c in nb['cells']:
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
nbformat.validate(nbformat.from_dict(nb))
new_outputs=hashlib.sha256(json.dumps([(c.get('execution_count'),c.get('outputs')) for c in nb['cells']],sort_keys=True).encode()).hexdigest()
assert old_outputs==new_outputs
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
record={'backup':str(backup),'outputs_preserved_sha256':old_outputs,'model_or_training_executed':False}
(ROOT/'outputs/code_audit/lesson16_optimization_edit.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('Updated notebook; backup:',backup,'syntax/schema/output preservation PASS.')
