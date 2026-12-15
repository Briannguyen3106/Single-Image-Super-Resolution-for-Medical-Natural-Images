import ast,json,hashlib,zipfile
from pathlib import Path
from textwrap import dedent
import nbformat

ROOT=Path(__file__).resolve().parents[1]
n09=json.loads((ROOT/'lesson_09_srresnet_kaggle_batch32.ipynb').read_text(encoding='utf-8'))
n13=json.loads((ROOT/'lesson_13_srgan_few_batches.ipynb').read_text(encoding='utf-8'))
def old(i):return ''.join(n09['cells'][i]['source'])
def classes(nb,names):
    found={}
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        s=''.join(c['source']);lines=s.splitlines()
        for n in ast.parse(s).body:
            if isinstance(n,ast.ClassDef) and n.name in names:
                found[n.name]='\n'.join(lines[n.lineno-1:n.end_lineno])
    return '\n\n'.join(found[k] for k in names)
cells=[]
def add(kind,s):
    c={'id':f'l14-{len(cells):03}','cell_type':kind,'metadata':{},'source':dedent(s).strip()+'\n'}
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)

add('markdown','''
# Lesson14 — SRGAN Kaggle batch32 · dừng theo validation

G khởi tạo từ **SRResNet last.pt epoch800** do bạn chọn; D và hai Adam mới.
Train750 / validation50 như trước; không sử dụng100 ảnh final evaluation.
Mỗi epoch24 cặp cập nhật D→G, batch cuối14. VGG19 cố định, content VGG54 +0.001 adversarial.

**Early stopping:** theo mean LPIPS của50 ảnh (thấp hơn tốt hơn), min_delta0.0001,
patience30 epoch liên tiếp không cải thiện đáng kể. Không giới hạn ở10/100epoch.
Lưu best_lpips.pt theo giá trị thấp nhất thật, best_psnr.pt riêng và last.pt để resume.
Epoch0 là G pretrained trước GAN, có thể vẫn là best nếu GAN chưa cải thiện.

Bạn tự chạy. Assistant chưa chạy cell, model hoặc training. Batch32 phải qua preflight
thực tế trên GPU; nếu OOM không tự hạ batch hoặc bật AMP. Hai T4 không tự gộp VRAM:
notebook dùng cuda:0, một GPU, fp32 như bài đã kiểm tra.

Kaggle: bật GPU và Internet, gắn dataset DIV2K training cùng gói
srgan_start_srresnet_last800_batch32.zip. Gói khởi tạo kèm manifest/Bicubic/source G.
Phiên mới để nối tiếp: gắn ZIP srgan_result... và đặt INPUT_STATE_PATH, RESUME_FROM
đúng GAN last.pt đã giải nén; không dùng SRResNet last.pt làm GAN resume.

Chạy1–7 để setup/preflight; mục8 mới train. Mục5 khởi tạo/nạp lại model và optimizer:
không chạy lại khi đang train. Lỗi validation: chạy lại8 để hoàn tất pending.
Ngắt giữa training epoch: nạp lại last.pt ranh giới epoch, không tiếp tục RAM dở.
''')
add('markdown','''
## 1. Input metadata / gói khởi tạo hoặc kết quả resume

Nếu gắn nhiều ZIP phù hợp, chọn INPUT_STATE_PATH rõ ràng. Không tự chọn run mới nhất.
''')
setup=old(2).replace("state_zips = sorted(set(INPUT_ROOT.rglob('srresnet_state_epoch_*.zip')) |\n                        set(INPUT_ROOT.rglob('srresnet_result_epoch_*.zip')))","state_zips = sorted(set(INPUT_ROOT.rglob('srgan_start_*.zip')) |\n                        set(INPUT_ROOT.rglob('srgan_result_*.zip')))")
setup=setup.replace("'batch16_state_'","'srgan_state_'")
add('code',setup)
add('markdown','## 2. Dữ liệu750/50 · chỉ DIV2K training800 cặp')
add('code',old(4).replace('srresnet_data','srgan_data'))
add('markdown','''
## 3. Thư viện và cấu hình lượt train

Giữ batch32, lr_G=lr_D=1e-4, betas0.9/0.999, fp32, không scheduler/AMP.
Patience tính theo số lần validation (mỗi epoch), không theo batch hoặc phiên Kaggle.
SESSION_BUDGET_HOURS là ngân sách phiên tự đặt, dừng ở ranh giới epoch để tải ZIP;
đó là tạm dừng để resume, không phải early stopping. Không bảo đảm kịp timeout bên ngoài.
''')
add('code',old(6)+'''
from torchvision.models import vgg19,VGG19_Weights
import math,copy,random
EARLY_PATIENCE=30
EARLY_MIN_DELTA=1e-4
SESSION_BUDGET_HOURS=10.0
SOURCE_SHA256='29c9407bf777a601bfc89507e6f3a69593f7a46aae48c535f0359b21817389f3'
RESUME_FROM=None  # Ví dụ: STATE_ROOT/'.../last.pt' của SRGAN; không phải SRResNet.
SOURCE_G_PATH=None # Tùy chọn file nguồn; None tìm đúng SHA256 trong STATE_ROOT.
session_started=time.monotonic()
''')
add('markdown','## 4. Kiến trúc G/D/VGG và paired Dataset giữ nguyên bài13')
add('code',classes(n13,['DIV2KPatchDataset','ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator','VGG54']))
add('code','''
train_dataset=DIV2KPatchDataset(train_ids,HR_DIR,LR_DIR,lr_patch=24,scale=4,training=True,augment=True)
train_loader=DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True,num_workers=0,drop_last=False)
assert len(train_loader)==24
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    batch_check=next(iter(train_loader))
assert tuple(batch_check['lr'].shape)==(32,3,24,24)
assert tuple(batch_check['hr'].shape)==(32,3,96,96)
print('Batch32 ·24 batch/epoch · batch cuối14 · LR24/HR96')
del batch_check
''')
add('markdown','''
## 5. Khởi tạo / resume đầy đủ hai mạng và hai optimizer

Fresh: G nạp last800; không nạp optimizer MSE. Resume: khôi phục G/D, Adam, RNG,
epoch, validation pending và early stopping. Config phải khớp; không reset bộ đếm patience.
Lưu run mới mỗi lần nạp để bảo toàn nguồn. Khôi phục RNG sau khi tạo VGG/model.
''')
add('code','''
def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def cpu_tree(v):
    if torch.is_tensor(v):return v.detach().cpu()
    if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_tree(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
    return v

def write_json_atomic(path,value):
    def safe(x):
        if isinstance(x,float) and x==float('inf'):return 'Infinity'
        if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
        if isinstance(x,list):return [safe(v) for v in x]
        return x
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(safe(value),indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def rng_state():
    state=np.random.get_state()
    return {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),
        'python':random.getstate(),'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]]}

def restore_rng(s):
    random.setstate(s['python'])
    n=s['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(s['cpu'])
    if len(s['cuda'])==torch.cuda.device_count():torch.cuda.set_rng_state_all(s['cuda'])
    else:
        torch.cuda.manual_seed_all(42)
        print('Số GPU khác nguồn: CUDA RNG reseed42, không cam kết tiếp tục bit-for-bit.')

config={'kind':'srgan_v1','batch_size':BATCH_SIZE,'lr_patch':24,'scale':4,
    'channels':64,'num_blocks':16,'lr_G':1e-4,'lr_D':1e-4,'betas':[.9,.999],
    'lambda_adv':.001,'dtype':'float32','seed':42,'source_sha256':SOURCE_SHA256,
    'manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),
    'vgg':'VGG19_IMAGENET1K_V1_features[:36]','content_reduction':'mean_BCHW',
    'bn_policy':'D:G.eval,D.train;G:G.train,D.eval;VGG.eval',
    'patience':EARLY_PATIENCE,'min_delta':EARLY_MIN_DELTA,'best':'mean LPIPS minimum'}
assert BATCH_SIZE==32 and EARLY_PATIENCE>0 and EARLY_MIN_DELTA>=0
random.seed(42);np.random.seed(42);torch.manual_seed(42)
G=SRResNet().to(DEVICE)
D=SRGANDiscriminator().to(DEVICE)
VGG=VGG54().to(DEVICE).eval().requires_grad_(False)
optimizer_G=torch.optim.Adam(G.parameters(),lr=1e-4,betas=(.9,.999))
optimizer_D=torch.optim.Adam(D.parameters(),lr=1e-4,betas=(.9,.999))
bce=nn.BCEWithLogitsLoss()
run_id='kaggle_srgan_b32_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
run_dir=ROOT/'outputs/lesson_14_srgan'/run_id
run_dir.mkdir(parents=True,exist_ok=False)
source_candidates=([Path(SOURCE_G_PATH)] if SOURCE_G_PATH else sorted(STATE_ROOT.rglob('*.pt')))
if RESUME_FROM:
    resume_path=Path(RESUME_FROM)
    if not resume_path.is_absolute():resume_path=STATE_ROOT/resume_path
    saved=torch.load(resume_path,map_location='cpu',weights_only=True)
    assert saved['config']==config, 'Config resume khác. Giữ batch/loss/patience/split của lượt cũ.'
    assert saved['kind']=='srgan_checkpoint'
    G.load_state_dict(saved['G'],strict=True);D.load_state_dict(saved['D'],strict=True)
    optimizer_G.load_state_dict(saved['optimizer_G']);optimizer_D.load_state_dict(saved['optimizer_D'])
    epoch=saved['epoch'];history=saved['history'];early=saved['early']
    best_lpips=saved['best_lpips'];best_psnr=saved['best_psnr']
    pending_validation=saved['pending_validation'];pending_train=saved['pending_train']
    assert [r['epoch'] for r in history]==list(range(len(history)))
    assert len(history)==epoch+(0 if pending_validation else 1)
    old_run=resume_path.parent
    for folder in sorted(old_run.iterdir()):
        if folder.is_dir() and (folder.name.startswith('epoch_') or folder.name=='inference_checks'):
            shutil.copytree(folder,run_dir/folder.name,dirs_exist_ok=True)
    source_candidates=[old_run/'source_srresnet.pt']
    for name in ['best_lpips.pt','best_psnr.pt','source_preview.npz']:
        if (old_run/name).is_file():shutil.copy2(old_run/name,run_dir/name)
    if history:
        assert (run_dir/'best_lpips.pt').is_file() and (run_dir/'best_psnr.pt').is_file(), 'Thiếu best cùng run.'
    checkpoint_rng=saved['rng'];del saved
else:
    gan_configs=[p for p in STATE_ROOT.rglob('config.json')
        if json.loads(p.read_text(encoding='utf-8')).get('kind')=='srgan_v1']
    assert not gan_configs, 'Đây là gói kết quả GAN. Đặt RESUME_FROM tới GAN last.pt để nối tiếp, tránh train mới nhầm.'
    epoch=0;history=[];pending_validation=True;pending_train=None
    early={'anchor':None,'bad_epochs':0,'stopped':False}
    best_lpips=float('inf');best_psnr=-float('inf')
    checkpoint_rng=None
matched=[p for p in source_candidates if p.is_file() and sha256(p)==SOURCE_SHA256]
assert matched, 'Chưa có last800 đúng SHA256. Gắn ZIP khởi tạo hoặc chọn SOURCE_G_PATH.'
source_path=matched[0]
shutil.copy2(source_path,run_dir/'source_srresnet.pt')
if not RESUME_FROM:
    source=torch.load(source_path,map_location='cpu',weights_only=True)
    assert source['epoch']==800 and source['config']['batch_size']==32
    G.load_state_dict(source['model_state'],strict=True);del source
G.eval();D.eval();model=G # Alias cho inference/metric đã kiểm tra ở lesson09.
runtime={'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0),
    'device_count':torch.cuda.device_count(),'resume_from':str(RESUME_FROM)}
(run_dir/'div2k_750_50_seed42.json').write_bytes(manifest_bytes)
shutil.copytree(BASELINE_DIR,run_dir/'bicubic_baseline',dirs_exist_ok=True)
write_json_atomic(run_dir/'config.json',config);write_json_atomic(run_dir/'runtime.json',runtime)
if checkpoint_rng is not None:restore_rng(checkpoint_rng)
training_incomplete=False;preflight_ready=False
print('Run:',run_dir,'| SRGAN epoch:',epoch,'| pending validation:',pending_validation)
print('Early stopping:',early,'| Source G: last800, SHA256 đúng.')
''')
add('markdown','## 6. Metric50 ảnh · cùng quy ước PSNR/SSIM/LPIPS của các bài trước')
add('code',old(13))
add('code',old(14))
add('markdown','## 7. Tiled inference và preflight batch32 có phục hồi toàn trạng thái')
add('code',old(16))
add('code','''
def grad_norm_finite(net):
    values=[p.grad for p in net.parameters() if p.grad is not None]
    assert values and all(torch.isfinite(v).all().item() for v in values), 'Gradient NaN/Inf.'
    norm=torch.stack([v.detach().norm() for v in values]).norm().item()
    assert math.isfinite(norm) and norm>0
    return norm

def train_pair(lr,hr):
    # Luôn dùng cùng batch cho D/G; không tái dùng logits D trước update.
    G.eval();D.train();D.requires_grad_(True);VGG.eval()
    optimizer_G.zero_grad(set_to_none=True);optimizer_D.zero_grad(set_to_none=True)
    with torch.no_grad():sr_D=G(lr)
    real=D(hr);fake=D(sr_D.detach())
    loss_D=.5*(bce(real,torch.ones_like(real))+bce(fake,torch.zeros_like(fake)))
    assert torch.isfinite(loss_D)
    loss_D.backward();dn=grad_norm_finite(D);optimizer_D.step()
    loss_d_value=loss_D.item()
    del sr_D,real,fake,loss_D
    optimizer_D.zero_grad(set_to_none=True)
    G.train();D.eval();D.requires_grad_(False)
    try:
        sr=G(lr)
        fs=VGG(sr)
        with torch.no_grad():fh=VGG(hr)
        content=F.mse_loss(fs,fh)
        logits=D(sr);adv=bce(logits,torch.ones_like(logits))
        total=content+.001*adv
        assert all(torch.isfinite(v).item() for v in [content,adv,total])
        total.backward();gn=grad_norm_finite(G)
        assert all(p.grad is None for p in D.parameters())
        assert all(p.grad is None for p in VGG.parameters())
        optimizer_G.step()
        result={'loss_D':loss_d_value,'loss_content':content.item(),
            'loss_adv':adv.item(),'loss_G':total.item(),'D_grad_norm':dn,'G_grad_norm':gn}
    finally:
        D.requires_grad_(True)
        optimizer_G.zero_grad(set_to_none=True);optimizer_D.zero_grad(set_to_none=True)
    return result

def snapshot(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

# Chạy1 cặp optimizer thật để kiểm tra cả allocation của Adam, rồi rollback.
# Không được chạy cell này khi epoch training đang dở.
assert not training_incomplete
preflight_ready=False
before_rng=rng_state()
backup_G,backup_D=snapshot(G),snapshot(D)
backup_og=copy.deepcopy(cpu_tree(optimizer_G.state_dict()))
backup_od=copy.deepcopy(cpu_tree(optimizer_D.state_dict()))
try:
    torch.cuda.reset_peak_memory_stats()
    test=next(iter(train_loader))
    VGG.to(DEVICE)
    values=train_pair(test['lr'].to(DEVICE),test['hr'].to(DEVICE))
    peak=torch.cuda.max_memory_allocated()/2**30
    print('Batch32 preflight:',values,'| peak allocated GiB:',round(peak,2))
finally:
    G.load_state_dict(backup_G);D.load_state_dict(backup_D)
    optimizer_G.load_state_dict(backup_og);optimizer_D.load_state_dict(backup_od)
    optimizer_G.zero_grad(set_to_none=True);optimizer_D.zero_grad(set_to_none=True)
    G.eval();D.eval();D.requires_grad_(True)
    restore_rng(before_rng)
    assert all(torch.equal(v.detach().cpu(),backup_G[k]) for k,v in G.state_dict().items())
    assert all(torch.equal(v.detach().cpu(),backup_D[k]) for k,v in D.state_dict().items())
    del backup_G,backup_D,backup_og,backup_od
    torch.cuda.empty_cache()
preflight_ready=True
print('Preflight rollback xong, epoch/update của lượt train chưa tăng.')
''')
add('markdown','''
## 8. Train đến early stopping / tạm dừng theo ngân sách phiên

Validation toàn50 ảnh sau mỗi epoch, gồm epoch0. LPIPS là tiêu chí dừng/chọn best,
không thay thế việc xem PSNR/SSIM và ảnh. Không suy ra chất lượng từ loss GAN đơn lẻ.
Checkpoint last ghi sau training trước validation, để validation lỗi vẫn resume được.

Chạy lại cell này nếu chỉ lỗi validation. Nếu ngắt giữa training, phải nạp last ở mục5
và chạy6–7 trước khi8. Khi early.stopped=True, cell không tự train thêm/reset patience.
''')
add('code','''
def early_next(previous,value,patience,min_delta):
    assert math.isfinite(value)
    state=dict(previous)
    if state['anchor'] is None or value<state['anchor']-min_delta:
        state['anchor']=value;state['bad_epochs']=0
    else:state['bad_epochs']+=1
    state['stopped']=state['bad_epochs']>=patience
    return state

def save_gan(name,records=None,early_state=None,lp=None,ps=None,pending=None):
    state={'kind':'srgan_checkpoint','config':config,'runtime':runtime,
        'G':G.state_dict(),'D':D.state_dict(),
        'optimizer_G':optimizer_G.state_dict(),'optimizer_D':optimizer_D.state_dict(),
        'epoch':epoch,'history':history if records is None else records,
        'early':early if early_state is None else early_state,
        'best_lpips':best_lpips if lp is None else lp,
        'best_psnr':best_psnr if ps is None else ps,
        'pending_validation':pending_validation if pending is None else pending,
        'pending_train':pending_train,'rng':rng_state()}
    target=run_dir/name;tmp=target.with_name(target.name+'.tmp')
    torch.save(cpu_tree(state),tmp);tmp.replace(target)

def train_epoch():
    global epoch,pending_train,pending_validation,training_incomplete
    assert not pending_validation and not training_incomplete
    training_incomplete=True
    VGG.to(DEVICE)
    started=time.perf_counter();totals={};count=0
    for idx,batch in enumerate(train_loader,start=1):
        lr,hr=batch['lr'].to(DEVICE),batch['hr'].to(DEVICE)
        values=train_pair(lr,hr);n=lr.shape[0];count+=n
        for k,v in values.items():totals[k]=totals.get(k,0.)+v*n
        if idx==1 or idx%5==0 or idx==len(train_loader):
            print(f'Epoch {epoch+1} batch {idx}/24 | '+
                ' | '.join(f'{k}={totals[k]/count:.5f}' for k in ['loss_D','loss_content','loss_adv']),flush=True)
        del lr,hr
    assert count==750
    torch.cuda.synchronize()
    epoch+=1;pending_train={k:v/count for k,v in totals.items()}
    pending_train.update({'train_seconds':time.perf_counter()-started,'images':count,'D_steps':24,'G_steps':24})
    pending_validation=True
    save_gan('last.pt')
    training_incomplete=False

def validate_epoch():
    global history,early,best_lpips,best_psnr,pending_validation
    assert pending_validation
    G.eval();D.eval();VGG.cpu();torch.cuda.empty_cache()
    verify_tiling(G)
    val_dir=run_dir/f'epoch_{epoch:04d}_val_{uuid4().hex[:8]}'
    val_dir.mkdir()
    started=time.perf_counter();rows=[]
    lp_fallback_start=lpips_oom_fallbacks;sr_fallback_start=sr_oom_fallbacks
    for i,image_id in enumerate(val_ids):
        lr_array=read_cached_eval_rgb(LR_DIR/f'{image_id}x4.png')
        hr_array=read_cached_eval_rgb(HR_DIR/f'{image_id}.png')
        lr_cpu=torch.from_numpy(lr_array).permute(2,0,1)[None]
        assert hr_array.shape[:2]==(lr_array.shape[0]*4,lr_array.shape[1]*4)
        sr=(verify_validation_core(G,lr_cpu) if i==0 else infer_validation(G,lr_cpu)).clamp(0,1)
        scores=measure_rgb_full(hr_array,sr)
        assert not np.isnan(scores['PSNR_dB']) and scores['PSNR_dB']!=-np.inf
        assert math.isfinite(scores['LPIPS']) and math.isfinite(scores['SSIM'])
        rows.append({'image_id':image_id,**scores,'clamp_mse':last_clamp_mse})
        if i==0:
            sr_cpu=as_hwc_numpy(sr)
            hh,ww=hr_array.shape[:2];cy,cx=(hh-192)//2,(ww-192)//2
            crop=sr_cpu[cy:cy+192,cx:cx+192].copy()
            hrcrop=hr_array[cy:cy+192,cx:cx+192].copy()
            if epoch==0:np.savez(run_dir/'source_preview.npz',sr=crop,hr=hrcrop,image_id=image_id)
            source_file=run_dir/'source_preview.npz'
            images=[(crop,'G epoch'+str(epoch)),(hrcrop,'HR')]
            if source_file.is_file():
                with np.load(source_file) as source:images.insert(0,(source['sr'].copy(),'G last800 trước GAN'))
            fig,axes=plt.subplots(1,len(images),figsize=(4*len(images),4))
            for ax,(image,title) in zip(axes,images):ax.imshow(image);ax.set_title(title);ax.axis('off')
            fig.tight_layout();fig.savefig(val_dir/'comparison.png',dpi=150);plt.close(fig)
        if (i+1)%10==0:print(f'Validation epoch{epoch}: {i+1}/50',flush=True)
        del lr_array,hr_array,lr_cpu,sr
    assert [r['image_id'] for r in rows]==val_ids
    with (val_dir/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    means={k:float(np.mean([r[k] for r in rows])) for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']}
    record={'epoch':epoch,**means,'training':pending_train,
        'validation_seconds':time.perf_counter()-started,'validation_dir':val_dir.name,
        'validation_core_lr':val_core_in_use,'lpips_cpu_fallbacks':lpips_oom_fallbacks-lp_fallback_start,
        'sr_oom_fallbacks':sr_oom_fallbacks-sr_fallback_start}
    assert [r['epoch'] for r in history]==list(range(epoch))
    next_history=history+[record]
    next_early=early_next(early,means['LPIPS'],EARLY_PATIENCE,EARLY_MIN_DELTA)
    next_lp=min(best_lpips,means['LPIPS']);next_ps=max(best_psnr,means['PSNR_dB'])
    write_json_atomic(val_dir/'summary.json',record)
    if means['LPIPS']<best_lpips:save_gan('best_lpips.pt',next_history,next_early,next_lp,next_ps,False)
    if means['PSNR_dB']>best_psnr:save_gan('best_psnr.pt',next_history,next_early,next_lp,next_ps,False)
    save_gan('last.pt',next_history,next_early,next_lp,next_ps,False)
    # last.pt là nguồn commit. Sau khi lưu thành công mới đổi state trong RAM.
    history=next_history;early=next_early;best_lpips=next_lp;best_psnr=next_ps;pending_validation=False
    write_json_atomic(run_dir/'history.json',history)
    print('Epoch',epoch,means,'| early stopping',early,flush=True)
    print('Bicubic:',baseline_mean,'| Saved:',val_dir)

assert preflight_ready and metrics_setup_ready and inference_setup_ready
assert not training_incomplete, 'RAM đang có epoch dở. Nạp lại last.pt rồi chạy setup6–7.'
if not (run_dir/'last.pt').is_file():save_gan('last.pt')
try:
    if pending_validation:validate_epoch()
    while not early['stopped']:
        elapsed=(time.monotonic()-session_started)/3600
        estimate=(history[-1].get('validation_seconds',0)+
            ((history[-1].get('training') or {}).get('train_seconds',600)))/3600
        if elapsed+estimate+.1>=SESSION_BUDGET_HOURS:
            print('Tạm dừng theo ngân sách phiên. Tải ZIP mục10; resume last.pt ở phiên sau.');break
        train_epoch();validate_epoch()
    if early['stopped']:print('EARLY STOP: validation LPIPS không cải thiện đáng kể',EARLY_PATIENCE,'epoch.')
except BaseException:
    if training_incomplete:print('Training dở: phục hồi last.pt ranh giới epoch; không retry RAM hiện tại.')
    elif pending_validation:print('Validation pending: có thể chạy lại8 cùng kernel; không init5.')
    raise
print('Epoch hiện tại:',epoch,'| best LPIPS:',best_lpips,'| run:',run_dir)
''')
add('markdown','''
## 9. Biểu đồ / xem ảnh đã lưu

RUN không reset khi vẽ. Chọn VIEW_EPOCH rồi chạy lại đúng cell này để xem ảnh full-inference
rồi crop; không đưa patch24 riêng qua G. Ảnh ban đầu lấy đúng last800, không gắn nhãn best.
''')
add('code','''
VIEW_EPOCH=epoch
assert history,'Chưa có validation hoàn tất.'
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,key in zip(axes,['PSNR_dB','SSIM','LPIPS']):
    ax.plot([r['epoch'] for r in history],[r[key] for r in history],marker='o',label='SRGAN')
    ax.axhline(history[0][key],ls=':',label='G pretrained epoch0')
    ax.axhline(baseline_mean[key],ls='--',label='Bicubic')
    ax.set(xlabel='SRGAN epoch',ylabel=key);ax.legend()
fig.tight_layout();fig.savefig(run_dir/'validation_curves.png',dpi=150);plt.show()
record=next(r for r in history if r['epoch']==VIEW_EPOCH)
path=run_dir/record['validation_dir']/'comparison.png'
from IPython.display import display,FileLink
if path.is_file():display(Image.open(path))
else:print('Ảnh thuộc phiên trước, không có trong run mới. Xem ZIP phiên cũ:',record['validation_dir'])
''')
add('markdown','''
## 10. ZIP tải về và resume phiên sau

ZIP gồm checkpoint GAN cùng run, source last800, manifest, baseline, protocol, lịch sử,
early stopping, optimizer/RNG và ảnh. Không đóng gói dataset hoặc VGG tải từ torchvision.
Notebook/ipynb không thay thế ZIP weights. Phiên mới gắn ZIP này, chọn INPUT_STATE_PATH,
RESUME_FROM trỏ GAN last.pt đã giải nén (STATE_ROOT in ở mục1). Chạy1–7 rồi8.
Nếu early stopping đã kích hoạt, resume vẫn giữ trạng thái dừng.
''')
add('code','''
assert (run_dir/'last.pt').is_file(),'Chạy mục8 để có checkpoint đầu tiên.'
if training_incomplete:print('Epoch RAM dở; ZIP chỉ chứa ranh giới epoch đã lưu.')
archive=Path('/kaggle/working')/f'srgan_result_epoch_{epoch}_{run_id}.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for file in sorted(run_dir.rglob('*')):
        if file.is_file() and not file.name.endswith('.tmp'):z.write(file,Path(run_id)/file.relative_to(run_dir))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
from IPython.display import display,FileLink
print('TẢI ZIP:',archive,'| MB:',round(archive.stat().st_size/1e6,1))
display(FileLink(str(archive)))
''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
for c in cells:
    if c['cell_type']=='code':ast.parse(c['source'])
nbformat.validate(nbformat.from_dict(nb))
target=ROOT/'lesson_14_srgan_kaggle_batch32.ipynb'
assert not target.exists()
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')

# Gói khởi tạo đọc từ artifact đã có, không chạy notebook/model.
package=ROOT/'outputs/kaggle_transfer/srgan_start_srresnet_last800_batch32.zip'
assert not package.exists()
source=ROOT/'outputs/kaggle_transfer/batch32_recovery/last.pt'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='29c9407bf777a601bfc89507e6f3a69593f7a46aae48c535f0359b21817389f3'
baseline=ROOT/'outputs/kaggle_transfer/batch32_recovery/bicubic_baseline'
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    z.write(source,'source_srresnet/last.pt')
    z.write(ROOT/'data/splits/div2k_750_50_seed42.json','div2k_750_50_seed42.json')
    for name in ['per_image.csv','protocol.json','summary.json']:
        z.write(baseline/name,'bicubic_baseline/'+name)
with zipfile.ZipFile(package) as z:assert z.testzip() is None
print('Created',target,'cells',len(cells))
print('Package',package,'bytes',package.stat().st_size,'CRC PASS. No model/cells executed.')
