"""Fixed Kaggle fine-tune. Models run only when execute is called in Kaggle."""
from contextlib import redirect_stdout,redirect_stderr
import gc
import hashlib
import json
from importlib import metadata
import math
from pathlib import Path
import shutil
from time import monotonic,time
import traceback
from zipfile import ZipFile,ZIP_STORED

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from face_data import (BudgetExpired,check_time,FaceTraining,FaceBatches,prepare_inputs,
                       read,save,sha,safe_extract,face_pair)
from face_models import (Guidance,VGGFeatures,IndependentLandmarks,load_lpips,frozen,
                         heatmap_loss,perceptual_loss,acceptance)
from face_evaluation import evaluate,model_digest
from model_arch import MSRResNet
from policy import PARENT_RUN,PARENT_SHA,learning_rate,acceptance as weighted_acceptance,score


def parent_source(control,output,input_root=Path('/kaggle/input')):
    """Only the verified completed20k parent is eligible; raw folder/ZIP deduplicated."""
    roots=[]
    if control=='auto':
        roots=list(input_root.rglob('last.pt'))
        archives=list(input_root.rglob(f'face_sr_{PARENT_RUN}_u0020000.zip'))
    else:
        path=Path(control)
        archives=[path] if path.suffix=='.zip' else []
        roots=[path/'last.pt' if path.is_dir() else path] if not archives else []
    for archive in archives:
        with ZipFile(archive) as z:
            names=[n for n in z.namelist() if n.endswith('/run_config.json')]
            if len(names)!=1 or json.loads(z.read(names[0])).get('run_id')!=PARENT_RUN:continue
        destination=output/'parent_input'/archive.stem
        safe_extract(archive,destination)
        roots.extend(destination.rglob('last.pt'))
    matches={sha(p):p for p in roots if p.is_file() and sha(p)==PARENT_SHA}
    if len(matches)!=1:
        raise ValueError('Gắn Output20k đã hoàn tất: face_sr_fb0a02ab3aa6650fac5fd67c_u0020000.zip, không dùng best.pt hoặc bản web.')
    return matches[PARENT_SHA]


def load_parent(path,config):
    if sha(path)!=PARENT_SHA:raise ValueError('Parent20k sai SHA256.')
    last=torch.load(path,map_location='cpu',weights_only=True)
    old=last['config']
    if (last.get('kind')!='face_sr_resume_v1' or old.get('run_id')!=PARENT_RUN
            or last['state']['step']!=20000 or last['state'].get('pending_eval') is not None
            or old.get('source_G_sha256')!=config['source_G_sha256']
            or old.get('input_identity')!=config['input_identity']):
        raise ValueError('Parent20k không đúng run/data/G145k hoặc chưa chấm xong.')
    for name in ['face_data.py','face_models.py','face_evaluation.py','model_arch.py','fan68_arch.py','fan98_arch.py']:
        if old['source_hashes'][name]!=config['source_hashes'][name]:
            raise ValueError('Code dữ liệu/loss/metric thay đổi so với parent: '+name)
    return last


def encode(obj):return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()


def atomic_torch(path,obj):
    path=Path(path);temporary=path.with_suffix('.pt.tmp')
    torch.save(obj,temporary);temporary.replace(path)


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def save_resume(folder,model,optimizer,scaler,state,config):
    atomic_torch(folder/'last.pt',{'kind':'face_sr_resume_v1','model':cpu_state(model),
        'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'state':dict(state),'config':config,
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(0)})


def save_best(folder,model,step,metrics,config):
    atomic_torch(folder/'best.pt',{'kind':'face_sr_G_inference_v1','model':cpu_state(model),
        'step':step,'metrics':metrics,'config':config,'source_G_sha256':config['source_G_sha256']})
    save(folder/'best.json',{'step':step,'metrics':metrics,'state_sha256':model_digest(model)})


def resume_source(control,run_id,output):
    if control is None or control=='working':return None
    if control!='auto':
        source=Path(control)
        if source.suffix=='.zip':
            safe_extract(source,output/'resume_input')
            found=list((output/'resume_input').rglob('last.pt'))
            if len(found)!=1:raise ValueError('Resume ZIP cần đúng một last.pt.')
            return found[0].parent
        return source.parent if source.is_file() else source
    matches=[]
    for path in Path('/kaggle/input').rglob('run_config.json'):
        record=read(path)
        if record.get('kind')=='face_sr_frozen_geometry_v1' and record.get('run_id')==run_id:
            if (path.parent/'last.pt').exists():matches.append(path.parent)
    for path in Path('/kaggle/input').rglob('face_sr_*_u*.zip'):
        with ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('/run_config.json')]
            if len(names)!=1 or json.loads(z.read(names[0])).get('run_id')!=run_id:continue
        destination=output/'resume_input'/path.stem;safe_extract(path,destination)
        found=list(destination.rglob('last.pt'))
        if len(found)==1:matches.append(found[0].parent)
    # Kaggle Output can expose both the raw run folder and its identical exported ZIP.
    unique={sha(path/'last.pt'):path for path in matches}
    if len(unique)!=1:raise ValueError('Resume auto cần đúng một Output face_sr mới nhất, đúng code/config/input.')
    return next(iter(unique.values()))


def check_gradient(student,guide,inputs,config,device):
    low,high=face_pair(inputs['faces'][0],16)
    student.eval();student.zero_grad(set_to_none=True)
    sr=student(low.unsqueeze(0).to(device)).float()
    with torch.no_grad():target=guide(high.unsqueeze(0).to(device))
    loss,coverage=heatmap_loss(guide(sr),target,config['landmark_peak'])
    loss.backward()
    norm=sum(float(p.grad.detach().abs().sum()) for p in student.parameters() if p.grad is not None)
    if not math.isfinite(norm) or norm<=0:raise RuntimeError('Gradient ngũ quan không truyền về G.')
    if any(p.grad is not None for p in guide.parameters()):raise RuntimeError('FAN phải đóng băng.')
    student.zero_grad(set_to_none=True)
    return {'passed':True,'heatmap_loss':float(loss.detach()),'G_gradient_L1':norm,
            'HR_landmark_coverage':coverage,'optimizer_updates':0,'FAN_frozen':True}


def export(folder,output,state,session_start,started,status,reason=None):
    best=read(folder/'best.json') if (folder/'best.json').exists() else {}
    summary={'status':status,'reason':reason,'run_id':folder.name.removeprefix('run_'),
        'step':state['step'],'next_attempt':state['cursor'],'pending_evaluation':state['pending_eval'],
        'best_step':best.get('step'),'training_executed':state['step']>0,
        'updates_this_session':state['step']-session_start,'seconds_this_session':round(monotonic()-started,2),
        'resume_needed':status=='paused','model_web_changed':False,
        'training_target_reached':state['step']>=read(folder/'run_config.json')['total_updates'],
        'final_report_complete':(folder/'final_report.json').exists()}
    config=read(folder/'run_config.json')
    summary.update(parent_run_id=PARENT_RUN,parent_step=20000,target_step=50000,
                   additional_updates_completed=state['step']-20000,
                   training_executed=state['step']>session_start,
                   selection_weights=config['selection_weights'],
                   best_score=score(best['metrics'],read(folder/'baseline_metrics.json'),config['selection_weights']) if best and (folder/'baseline_metrics.json').exists() else None)
    save(folder/'final_summary.json',summary)
    save(folder/'export_manifest.json',{'files':{
        p.relative_to(folder).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size}
        for p in folder.rglob('*') if p.is_file() and p.name!='export_manifest.json'
        and not p.name.endswith(('.tmp','.tmp.npz'))}})
    target=output/f'face_sr_{summary["run_id"]}_u{state["step"]:07d}.zip'
    temp=target.with_suffix('.zip.part')
    with ZipFile(temp,'w',ZIP_STORED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and not p.name.endswith(('.tmp','.tmp.npz')):
                z.write(p,folder.name+'/'+p.relative_to(folder).as_posix())
    temp.replace(target);summary['archive']=str(target)
    save(output/'final_summary.json',summary)
    return summary


def train(config,controls,sources):
    assert Path('/kaggle/working').is_dir(),'Chỉ chạy workflow trong Kaggle.'
    if controls['action'] not in ('train','prepare','evaluate_final'):raise ValueError('ACTION không hợp lệ.')
    if config['lr_sizes']!=[12,16,24,32]:raise ValueError('Giữ nguyên bốn kích thước của recipe đã chốt.')
    if config['schedule_start']!=20000 or config['total_updates']!=50000:
        raise ValueError('Continuation này dành cho20k→50k; không sửa CONFIG khi nối phiên.')
    if not torch.cuda.is_available():raise RuntimeError('Bật GPU T4 trong Kaggle Settings.')
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=monotonic();deadline=started+controls['session_hours']*3600-120
    output=Path('/kaggle/working/face_sr_continue');output.mkdir(parents=True,exist_ok=True)
    def progress(**values):save(output/'progress.json',{'updated_unix':time(),**values})
    inputs=prepare_inputs('/kaggle/input',output/'prepared',controls.get('input_paths',{}),progress)
    identity={**config,'input_identity':inputs['identity'],
        'runtime_versions':{name:metadata.version(name) for name in ['torch','torchvision','numpy','Pillow','scikit-image','scipy']},
        'GPU':torch.cuda.get_device_name(0),'source_hashes':{
        name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()}}
    run_id=hashlib.sha256(encode(identity)).hexdigest()[:24]
    config={**identity,'run_id':run_id,'source_G_sha256':inputs['manifest']['source_G_sha256']}
    folder=output/('run_'+run_id)
    external=None if (folder/'last.pt').exists() else resume_source(controls.get('resume_from'),run_id,output)
    if external and not (folder/'last.pt').exists():shutil.copytree(external,folder,dirs_exist_ok=True)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'run_config.json').exists() and read(folder/'run_config.json')!=config:
        raise ValueError('Config thay đổi; không nối checkpoint khác objective.')
    save(folder/'run_config.json',config)
    sourcefolder=folder/'source';sourcefolder.mkdir(exist_ok=True)
    for name,text in sources.items():(sourcefolder/name).write_text(text,encoding='utf-8')
    shutil.copy2(output/'prepared/ffhq_index.json',folder/'ffhq_index.json')
    save(folder/'data_summary.json',{'FFHQ':{'train':60000,'validation':5000,'test':5000},
        'cases_per_face_split':5000,'cases_per_lr_size':1250,'identity_disjoint_claim':False,
        'natural_train_images':750,'natural_selection_images':50,'natural_final_images':100,
        'identity':inputs['identity'],'known_diagnostics_not_unseen_test':['0033','0173']})
    torch.manual_seed(config['seed']);np.random.seed(config['seed'])
    assets=inputs['assets'];original=torch.load(assets/'srgan145k.pt',map_location='cpu',weights_only=True)
    if original.get('kind')!='lesson25_G_inference' or original.get('step')!=145000:
        raise ValueError('Cần checkpoint G145k gốc, không dùng last20k.')
    baseline=frozen(MSRResNet(num_feat=64,num_block=16,upscale=4))
    baseline.load_state_dict(original['model'],strict=True);baseline.to(device)
    student=MSRResNet(num_feat=64,num_block=16,upscale=4)
    student.load_state_dict(original['model'],strict=True);student.to(device)
    optimizer=torch.optim.Adam(student.parameters(),lr=config['lr'],betas=(.9,.999))
    scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=1024)
    state={'step':0,'cursor':0,'pending_eval':0,'overflow_skips':0}
    resumed=(folder/'last.pt').exists()
    if resumed:
        last=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if last.get('kind')!='face_sr_resume_v1' or last['config']!=config:raise ValueError('Resume sai config/input/source.')
    else:
        parent=parent_source(controls.get('parent_from','auto'),output)
        last=load_parent(parent,config)
        save(folder/'parent.json',{'run_id':PARENT_RUN,'checkpoint_sha256':PARENT_SHA,'step':20000,
                                  'cursor':last['state']['cursor'],'source':str(parent),'full_optimizer_scaler_rng_restored':True})
    student.load_state_dict(last['model'],strict=True);optimizer.load_state_dict(last['optimizer'])
    scaler.load_state_dict(last['scaler']);state=dict(last['state'])
    if not resumed:state['pending_eval']=20000
    restored_torch_rng,restored_cuda_rng=last['torch_rng'],last['cuda_rng'];del last
    guide=Guidance(assets/'fan68.pth').to(device);vgg=VGGFeatures(assets/'vgg19_block3.pth').to(device)
    evaluator=IndependentLandmarks(assets/'fan98.pth');metric=load_lpips(assets)
    torch.set_rng_state(restored_torch_rng);torch.cuda.set_rng_state(restored_cuda_rng,device=0)
    save(folder/'environment.json',{'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0),
        'GPU_MiB':torch.cuda.get_device_properties(0).total_memory/1024**2,
        'G_precision':'AMP FP16 forward, FP32 parameters','guidance_and_metrics':'FP32, TF32off',
        'resumed':resumed,'session_hours':controls['session_hours']})
    if not (folder/'gradient_check.json').exists():
        save(folder/'gradient_check.json',check_gradient(student,guide,inputs,config,device))
    if not (folder/'last.pt').exists():save_resume(folder,student,optimizer,scaler,state,config)
    session_start=state['step']

    def validation(model,tag,final=False):
        guide.cpu();vgg.cpu();gc.collect();torch.cuda.empty_cache()
        result=evaluate(model,baseline,inputs,evaluator,metric,folder/'evaluation',tag,
                        config,deadline,progress,final=final)
        evaluator.cpu();metric.cpu();gc.collect();torch.cuda.empty_cache()
        return result

    def finish(status,reason=None):
        result=export(folder,output,state,session_start,started,status,reason)
        progress(stage=status,step=state['step'],best_step=result['best_step'],archive=result['archive'])
        return result

    try:
        base=validation(baseline,'baseline_validation')
        if base['face']['hr_point_coverage']<.8:raise RuntimeError('HR landmark coverage dưới80%; dừng để kiểm supervision.')
        tolerances={'PSNR_dB':.02,'SSIM':2e-4,'LPIPS':3e-4}
        delta={k:base['natural'][k]-original['metrics'][k] for k in tolerances}
        if any(abs(delta[k])>tolerances[k] for k in tolerances):
            raise RuntimeError('Không tái hiện baseline DIV2K50; dừng trước train: '+str(delta))
        save(folder/'baseline_check.json',{'passed':True,'deltas':delta,'tolerances':tolerances})
        save(folder/'baseline_metrics.json',base)
        if not (folder/'best.pt').exists():save_best(folder,baseline,0,base,config)

        def commit_validation():
            step=state['pending_eval'];result=base if step==0 else validation(student,f'update_{step:07d}')
            best=read(folder/'best.json');accepted,checks,scores=weighted_acceptance(base,result,best['metrics'],config['selection_weights'])
            save(folder/f'selection_{step:07d}.json',{'step':step,'accepted':accepted,'checks':checks,'scores':scores,
                                                   'weights':config['selection_weights']})
            checkpoint_dir=folder/'checkpoints';checkpoint_dir.mkdir(exist_ok=True)
            atomic_torch(checkpoint_dir/f'update_{step:07d}.pt',{'kind':'face_sr_G_inference_v1',
                'model':cpu_state(student),'step':step,'metrics':result,'config':config,'source_G_sha256':config['source_G_sha256']})
            if accepted:save_best(folder,student,step,result,config)
            state['pending_eval']=None;save_resume(folder,student,optimizer,scaler,state,config)

        if state['pending_eval'] is not None:commit_validation()
        if controls['action']=='prepare':return finish('prepared','Đã kiểm input, gradient, G145k và parent20k; chưa cập nhật Adam.')
        if state['step']<config['total_updates'] and controls['action']=='evaluate_final':
            raise ValueError('Chưa hoàn tất50k; không xem test giữa lượt để chọn thời điểm dừng.')
        if controls['action']=='train' and state['step']<config['total_updates']:
            run_updates(student,baseline,guide,vgg,optimizer,scaler,state,config,inputs,folder,
                        device,deadline,progress,commit_validation)
        check_time(deadline)
        # Never replace the resume student's weights with selected best weights.
        best=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        chosen=frozen(MSRResNet(num_feat=64,num_block=16,upscale=4))
        chosen.load_state_dict(best['model'],strict=True);chosen.to(device)
        base_final=validation(baseline,'baseline_final_test',final=True)
        best_final=validation(chosen,'best_final_test',final=True)
        if best['step']==20000:
            parent_final=best_final
        else:
            anchor=torch.load(folder/'checkpoints/update_0020000.pt',map_location='cpu',weights_only=True)
            parent_model=frozen(MSRResNet(num_feat=64,num_block=16,upscale=4))
            parent_model.load_state_dict(anchor['model'],strict=True);parent_model.to(device);del anchor
            parent_final=validation(parent_model,'parent20k_final_test',final=True)
            del parent_model
        recorded=next(r for r in read(assets/'recorded_official100.json')['models'] if r['method']=='srgan')
        final_delta={k:base_final['natural'][k]-recorded[k] for k in tolerances}
        if any(abs(final_delta[k])>tolerances[k] for k in tolerances):
            raise RuntimeError('Baseline official100 lệch số đã có: '+str(final_delta))
        save(folder/'final_baseline_check.json',{'passed':True,'deltas':final_delta,'tolerances':tolerances})
        save(folder/'final_report.json',{'baseline':base_final,'selected':best_final,'best_step':best['step'],
            'parent20k':parent_final,
            'parent_run_id':PARENT_RUN,'selection_weights':config['selection_weights'],
            'test_used_for_checkpoint_selection':False,'all_official100':True,'all_face_test5000':True})
        return finish('complete')
    except BudgetExpired:
        save_resume(folder,student,optimizer,scaler,state,config)
        return finish('paused','Hết ngân sách phiên; gắn Output này và đặt RESUME_FROM=auto.')
    except (KeyboardInterrupt,Exception) as error:
        # Keep the last atomic optimizer-boundary checkpoint, never a partially interrupted Adam update.
        (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if (folder/'last.pt').exists():state.update(torch.load(folder/'last.pt',map_location='cpu',weights_only=True)['state'])
        return finish('paused' if isinstance(error,KeyboardInterrupt) else 'error',
                      'Xem error.txt; last.pt giữ optimizer boundary gần nhất.')


def run_updates(student,baseline,guide,vgg,optimizer,scaler,state,config,inputs,folder,
                device,deadline,progress,commit_validation):
    dataset=FaceTraining(inputs['faces'],config['seed'])
    batches=FaceBatches(state['cursor'],config['total_updates']*3,config['face_microbatches'],
                        config['micro_batch'],config['lr_sizes'])
    loader=DataLoader(dataset,batch_sampler=batches,num_workers=2,pin_memory=True,
                      persistent_workers=True,prefetch_factor=2,generator=torch.Generator().manual_seed(config['seed']))
    iterator=iter(loader);natural=np.load(inputs['patches'],mmap_mode='r')
    training_started=monotonic();first_step=state['step']
    try:
        while state['step']<config['total_updates']:
            check_time(deadline)
            if state['cursor']>=config['total_updates']*3:raise RuntimeError('Quá nhiều update overflow; dừng để kiểm log.')
            guide.to(device);vgg.to(device);student.train()
            lr=learning_rate(config,state['step'])
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            losses={'pixel':0.,'perceptual':0.,'geometry':0.,'retention':0.}
            total_micro=config['face_microbatches']+config['natural_microbatches']
            for _ in range(config['face_microbatches']):
                low,high=next(iterator);low=low.to(device,non_blocking=True);high=high.to(device,non_blocking=True)
                with torch.autocast('cuda',dtype=torch.float16):sr=student(low)
                with torch.no_grad():target=guide(high);hr_features=vgg(high)
                pix=F.l1_loss(sr.float(),high)
                per=perceptual_loss(vgg(sr.float()),hr_features)
                geom,coverage=heatmap_loss(guide(sr.float()),target,config['landmark_peak'])
                loss=(pix+config['perceptual_weight']*per+config['geometry_weight']*geom)/total_micro
                scaler.scale(loss).backward()
                for name,value in [('pixel',pix),('perceptual',per),('geometry',geom)]:
                    losses[name]+=float(value.detach())/config['face_microbatches']
                del low,high,sr,target,hr_features,pix,per,geom,loss
            rng=np.random.default_rng(np.random.SeedSequence([config['seed'],state['cursor'],999]))
            for _ in range(config['natural_microbatches']):
                idx=rng.integers(len(natural),size=config['micro_batch'])
                low=torch.from_numpy(np.array(natural[idx]).transpose(0,3,1,2).copy()).float().to(device)/255
                with torch.no_grad():target=baseline(low)
                with torch.autocast('cuda',dtype=torch.float16):sr=student(low)
                keep=F.l1_loss(sr.float(),target)
                scaler.scale(keep/total_micro).backward()
                losses['retention']+=float(keep.detach())/config['natural_microbatches']
                del low,target,sr,keep
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(student.parameters(),config['gradient_clip'])
            good=bool(torch.isfinite(norm))
            if good:
                scaler.step(optimizer);scaler.update();state['step']+=1
            else:
                scaler.update(new_scale=max(float(scaler.get_scale())*.5,1.));state['overflow_skips']+=1
            state['cursor']+=1
            if state['step']%25==0 or not good:
                logged={k:v if math.isfinite(v) else None for k,v in losses.items()}
                with (folder/'training.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps({'step':state['step'],'attempt':state['cursor'],'lr':lr,
                                        'finite':good,'HR_point_coverage':coverage,**logged})+'\n')
                elapsed=monotonic()-training_started
                progress(stage='training',step=state['step'],total=config['total_updates'],losses=logged,
                         measured_updates_per_second=(state['step']-first_step)/max(elapsed,1e-6))
            if good and state['step']%config['validate_every']==0:
                state['pending_eval']=state['step'];save_resume(folder,student,optimizer,scaler,state,config)
                commit_validation()
            elif good and state['step']%config['save_every']==0:
                save_resume(folder,student,optimizer,scaler,state,config)
        save_resume(folder,student,optimizer,scaler,state,config)
    finally:
        del iterator,loader,natural


def execute(config,controls,sources):
    root=Path('/kaggle/working/face_sr_continue');root.mkdir(parents=True,exist_ok=True)
    with (root/'session.log').open('a',encoding='utf-8',buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:return train(config,controls,sources)
            except Exception:
                (root/'setup_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                return {'status':'setup_error','details':str(root/'setup_error.txt'),'training_executed':False}
