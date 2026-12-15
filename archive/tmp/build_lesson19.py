"""Prepare a paired Kaggle pilot. Does not execute notebook cells or train."""
import ast,copy,hashlib,json,zipfile
from pathlib import Path
from textwrap import dedent
import nbformat

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'lesson_19_srgan_paired_ablation_kaggle_b32.ipynb'
ARCHIVE=ROOT/'outputs/kaggle_transfer/srgan_start_ablation19_best792_b32.zip'
assert not TARGET.exists() and not ARCHIVE.exists(),'Preserve existing artifacts.'
run=ROOT/'outputs/lesson_18_srgan_basicsr_best/kaggle_srgan_basicsr_best_b32_20261031T170354Z_7348d6aa'
calibration_path=ROOT/'outputs/code_audit/lesson19_pixel_calibration.json'
calibration=json.loads(calibration_path.read_text())
assert calibration['optimizer_updates']==0 and calibration['validation_used'] is False
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
old_bundle=json.loads((run/'lesson18_bundle.json').read_text())
files={name:run/name for name in old_bundle['files_sha256']}
files.update({'initial_control.pt':run/'best_psnr.pt','pixel_calibration.json':calibration_path})
bundle={'kind':'srgan_ablation19_input_v1','source_epoch':792,'source_sha256':old_bundle['source_sha256'],
        'reference_commit':old_bundle['reference_commit'],'files_sha256':{k:sha(p) for k,p in files.items()}}
n=copy.deepcopy(json.loads((ROOT/'lesson_18_srgan_basicsr_loss_best_b32.ipynb').read_text(encoding='utf8')))
for i,c in enumerate(n['cells']):
    c['source']=''.join(c['source']);c['id']=f'l19-{i:03d}';c['metadata']={}
    if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
def put(i,s):n['cells'][i]['source']=dedent(s).strip()+'\n'

put(0,r'''
# Lesson19 — A/B: pixel + VGG so với pixel + VGG + GAN

**Mục đích:** sau khi thấy best71 có LPIPS tốt nhưng nhiều mất mát pixel/ô lưới, kiểm chứng ảnh hưởng
của adversarial khi pixel đã có sức neo rõ hơn. Cả hai nhánh bắt đầu từ **SRResNet best792**.

| Nhánh | Loss của G | D |
|---|---|---|
| A | lambda_pixel × pixel L1 + VGG L1 | Không forward/update D |
| B | Như A +0.005 × BCEWithLogits(D(SR),1) | BCE(real,1)+BCE(fake,0), G→D1:1 |

Pixel giữ cấu trúc/màu; VGG so đặc trưng conv5_4 trước ReLU; GAN khuyến khích texture giống ảnh thật.
Giữ chung G có BN, VGG ImageNet frozen/eval, Adam1e-4/betas(0.9,0.99), FP32, batch32,
HR96/LR24, split750/50, augmentation và metric protocol. D được khôi phục từ cùng trạng thái ban đầu.

**Lambda pixel đã đo trước trên3training batches32 từ best792:** median norm(gradVGG)/norm(gradpixel)
≈54.1989. Cố định cả A/B; không đo lại trên Kaggle, không dùng validation để chọn lambda.
Đây là **heuristic cân cỡ gradient lúc khởi tạo, chưa tối ưu**, không phải hệ số paper/BasicSR mới.
Không diễn giải số54 lớn hơn0.01 là một phần trăm ảnh hưởng trực tiếp lên Adam.
Giữ lambda_VGG=1 và lambda_adv_B=0.005; không tự sweep thêm hệ số trong notebook này.

**Đối chứng:** cùng G/D/RNG ban đầu, cùng24Gupdates/epoch và cùng ảnh/crop/flip cho từng batch.
Notebook tự kiểm tra hash trace dữ liệu A/B ở mỗi epoch. Hai nhánh chỉ khác việc dùng/học D và GAN.
So với lesson18 thì đã đổi lambda pixel; vì vậy không dùng lịch sử18 làm đối chứng thay A.

**Thời lượng:** mỗi nhánh tối đa10epoch=240Gupdates; cả hai480Gupdates. Đây là pilot hữu hạn,
không phải hội tụ, không thay yêu cầu early stopping của lần train dài sau này. Giữpatience30 trong
state nhưng cap10 đến trước. Không tự chuyển sang training dài khi xong; xem ảnh và cả3metrics.
Ước tính từ các lượt đã đo: T4 khoảng50–80phút cho hai nhánh, local khoảng2–3giờ; không phải cam kết tốc độ.

**Kaggle:** gắn `srgan_start_ablation19_best792_b32.zip` mới và DIV2K train HR/LR×4, bật GPU/Internet.
Chạy mục1–7 để setup/preflight A; mục8 tự chạy A rồi B (có preflight B), mục9 so sánh, mục10 xuất ZIP.
Gói cũ lesson18/pilot17 không thay được gói này. Không dùng100ảnh final để chọn cấu hình.
Mục5 nạp/reset state: không chạy lại khi training dở. Đọc mục10 nếu cần resume khi phiên bị ngắt.

Trước khi giao, assistant chỉ chạy calibration không updates và kiểm tra riêng; chưa train pilot này.
''')
put(1,'''## 1. Chọn ZIP khởi tạo A/B hoặc ZIP kết quả lesson19

Gắn nhiều ZIP state thì chọn INPUT_STATE_PATH rõ ràng. Fresh giữ RESUME_PAIR=False ở mục3.
''')
put(5,'''## 3. Cấu hình cố định của pilot

10epoch/nhánh, batch32. Kết thúc pilot để đánh giá; không tự thêm epoch dù metric đang cải thiện.
MultiStepLR vẫn theo update như bài18;240updates/nhánh chưa chạm mốc50k nên LR vẫn1e-4.
SESSION_BUDGET_HOURS chỉ là thời lượng phiên để tạm dừng/xuất ZIP, không phải tiêu chí chất lượng.
''')
s=n['cells'][6]['source']
s=s.replace("RESUME_FROM=None  # Resume: STATE_ROOT/'ten_run_lesson18/last.pt'; fresh để None.", 'RESUME_PAIR=False  # Đặt True khi gắn ZIP kết quả lesson19 để chạy tiếp pilot.')
s=s.replace('LAMBDA_PIXEL=0.01','LAMBDA_PIXEL=None  # Mục5 nạp số cố định từ pixel_calibration.json.')
s+='\nPILOT_EPOCHS=10\nARM_ORDER=[\'A\',\'B\']\nPREVIEW_IDS=[\'0007\',\'0518\',\'0575\']\n'
n['cells'][6]['source']=s
put(10,'''## 5. Khởi tạo A/B hoặc resume cùng thiết kế

G/D ban đầu và RNG lấy từ checkpoint0 thật của run18; G đúng best792. Adam chưa có steps.
Chỉ tạo model một lần rồi khôi phục state khi đổi nhánh; mỗi nhánh có optimizer/scheduler riêng.
Mỗi nhánh lưu trong arms/A và arms/B. Chuyển nhánh chỉ khi A hoàn thành10epoch.
''')
helpers=n['cells'][11]['source'].split('bundle_paths=')[0]
setup='''
bundle_paths=sorted(STATE_ROOT.rglob('lesson19_bundle.json'))
assert len(bundle_paths)==1,'Chọn đúng gói ablation19 hoặc ZIP kết quả lesson19.'
BUNDLE_ROOT=bundle_paths[0].parent
bundle=json.loads(bundle_paths[0].read_text())
assert bundle['kind']=='srgan_ablation19_input_v1'
assert bundle['source_sha256']==SOURCE_SHA256 and bundle['source_epoch']==SOURCE_EPOCH
assert bundle['reference_commit']==REFERENCE_COMMIT
for name,expected in bundle['files_sha256'].items():
    p=(BUNDLE_ROOT/name).resolve()
    assert p.is_relative_to(BUNDLE_ROOT.resolve()) and p.is_file() and sha256(p)==expected,name
calibration=json.loads((BUNDLE_ROOT/'pixel_calibration.json').read_text())
assert calibration['source_sha256']==SOURCE_SHA256 and calibration['validation_used'] is False
assert calibration['training_batches']==3 and calibration['batch_size']==32
assert calibration['weights_BN_RNG_restored'] and calibration['optimizer_updates']==0
LAMBDA_PIXEL=float(calibration['lambda_pixel'])
assert math.isfinite(LAMBDA_PIXEL) and LAMBDA_PIXEL>0
assert set(i for row in calibration['rows'] for i in row['image_ids']).issubset(train_ids)
source_metadata=json.loads((BUNDLE_ROOT/'source_metadata.json').read_text())
expected_source_metrics=source_metadata['history_row'][0]
reference_metadata=json.loads((BUNDLE_ROOT/'reference/reference.json').read_text())
initial_control=torch.load(BUNDLE_ROOT/'initial_control.pt',map_location='cpu',weights_only=True)
assert initial_control['epoch']==0 and initial_control['pending_validation'] is False
assert initial_control['config']['kind']=='srgan_basicsr_loss_best_v4'
assert initial_control['config']['source_sha256']==SOURCE_SHA256
assert not initial_control['optimizer_G']['state'] and not initial_control['optimizer_D']['state']
source=torch.load(BUNDLE_ROOT/'source_srresnet.pt',map_location='cpu',weights_only=True)
assert source['epoch']==792 and source['config']['manifest_sha256']==hashlib.sha256(manifest_bytes).hexdigest()
assert all(torch.equal(v,source['model_state'][k]) for k,v in initial_control['G'].items())
del source
assert BATCH_SIZE==32 and PILOT_EPOCHS==10 and ARM_ORDER==['A','B']
assert LAMBDA_CONTENT==1. and LAMBDA_ADV==.005 and ADAM_BETAS==(.9,.99)
assert LR_MILESTONES==initial_control['config']['scheduler']['milestones']
assert LR_GAMMA==initial_control['config']['scheduler']['gamma']
assert EARLY_PATIENCE==30 and EARLY_MIN_DELTA==1e-4
has_results=any((BUNDLE_ROOT/'arms'/arm/'last.pt').is_file() for arm in ARM_ORDER)
assert bool(RESUME_PAIR)==has_results,'Fresh: False; gói kết quả lesson19: RESUME_PAIR=True.'
PAIR_ID='kaggle_srgan_ablation19_b32_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
PAIR_DIR=ROOT/'outputs/lesson_19_srgan_ablation'/PAIR_ID
PAIR_DIR.mkdir(parents=True,exist_ok=False)
for name in list(bundle['files_sha256'])+['lesson19_bundle.json']:
    p=PAIR_DIR/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BUNDLE_ROOT/name,p)
if RESUME_PAIR:
    shutil.copytree(BUNDLE_ROOT/'arms',PAIR_DIR/'arms',dirs_exist_ok=True)
random.seed(42);np.random.seed(42);torch.manual_seed(42)
G=SRResNet().to(DEVICE);D=SRGANDiscriminator().to(DEVICE)
VGG=VGG54().to(DEVICE).eval().requires_grad_(False)
bce=nn.BCEWithLogitsLoss(reduction='mean')
base_config=dict(initial_control['config'])
base_config.update(kind='srgan_ablation19_v1',revision_scope='paired_GAN_ablation_with_training_calibrated_pixel',
    lambda_pixel=LAMBDA_PIXEL,pilot_epochs=PILOT_EPOCHS,
    pixel_calibration_sha256=bundle['files_sha256']['pixel_calibration.json'],
    initial_control_sha256=bundle['files_sha256']['initial_control.pt'],
    D_checkpoint_policy='B full D; A reconstruct inactive D from initial_control',
    data_trace='SHA256 ordered IDs/crop_xy/flip_h/flip_v per epoch',
    best='mean LPIPS minimum; diagnostic pilot requires images and fidelity review')
runtime={'torch':str(torch.__version__),'torchvision':metadata.version('torchvision'),
    'gpu':torch.cuda.get_device_name(0),'device_count':torch.cuda.device_count(),
    'resume_pair':bool(RESUME_PAIR),'reference_commit':REFERENCE_COMMIT,'calibration_runtime':{
        key:calibration[key] for key in ['torch','GPU','device']},'precision':'FP32; no AMP'}
write_json_atomic(PAIR_DIR/'pair_protocol.json',{'config':base_config,'runtime':runtime,'arms':ARM_ORDER,
    'epochs_per_arm':PILOT_EPOCHS,'lambda_pixel_policy':calibration['policy'],
    'training_authorization':'User executes Kaggle pilot; no automatic long training.'})

def activate_arm(name):
    global ARM,config,run_dir,epoch,history,early,best_lpips,best_psnr,pending_validation,pending_train
    global optimizer_G,optimizer_D,scheduler_G,scheduler_D,training_incomplete,preflight_ready,model
    ARM=name;config=dict(base_config,arm=name,lambda_adv=(.005 if name=='B' else 0.))
    run_dir=PAIR_DIR/'arms'/name;run_dir.mkdir(parents=True,exist_ok=True)
    optimizer_G=torch.optim.Adam(G.parameters(),lr=1e-4,betas=ADAM_BETAS)
    optimizer_D=torch.optim.Adam(D.parameters(),lr=1e-4,betas=ADAM_BETAS)
    scheduler_G=torch.optim.lr_scheduler.MultiStepLR(optimizer_G,milestones=LR_MILESTONES,gamma=LR_GAMMA)
    scheduler_D=torch.optim.lr_scheduler.MultiStepLR(optimizer_D,milestones=LR_MILESTONES,gamma=LR_GAMMA)
    p=run_dir/'last.pt'
    if p.is_file():
        saved=torch.load(p,map_location='cpu',weights_only=True)
        assert saved['kind']=='srgan_checkpoint' and saved['config']==config,'Không resume khác thiết kế/nhánh.'
        G.load_state_dict(saved['G'],strict=True)
        D.load_state_dict(initial_control['D'] if saved['D'] is None else saved['D'],strict=True)
        optimizer_G.load_state_dict(saved['optimizer_G']);optimizer_D.load_state_dict(saved['optimizer_D'])
        scheduler_G.load_state_dict(saved['scheduler_G']);scheduler_D.load_state_dict(saved['scheduler_D'])
        epoch=saved['epoch'];history=saved['history'];early=saved['early']
        best_lpips=saved['best_lpips'];best_psnr=saved['best_psnr']
        pending_validation=saved['pending_validation'];pending_train=saved['pending_train']
        restored_rng=saved['rng']
        assert len(history)==epoch+(0 if pending_validation else 1)
        assert scheduler_G.last_epoch==24*epoch
        assert scheduler_D.last_epoch==(24*epoch if name=='B' else 0)
        assert [r['epoch'] for r in history]==list(range(len(history)))
        del saved
    else:
        G.load_state_dict(initial_control['G'],strict=True);D.load_state_dict(initial_control['D'],strict=True)
        epoch=0;history=[];early={'anchor':None,'bad_epochs':0,'stopped':False}
        best_lpips=float('inf');best_psnr=-float('inf');pending_validation=True;pending_train=None
        restored_rng=initial_control['rng']
    assert 0<=epoch<=PILOT_EPOCHS
    G.eval();D.eval();D.requires_grad_(True);model=G
    training_incomplete=False;preflight_ready=False
    write_json_atomic(run_dir/'config.json',config);write_json_atomic(run_dir/'runtime.json',runtime)
    if history:write_json_atomic(run_dir/'history.json',history)
    if 'protocol' in globals():write_json_atomic(run_dir/'evaluation_protocol.json',protocol)
    if 'lpips_backend_checks' in globals():write_json_atomic(run_dir/'lpips_backend_check.json',lpips_backend_checks)
    restore_rng(restored_rng)
    print('Nhánh',ARM,'| epoch',epoch,'| pending validation',pending_validation,'| lambda_pixel',LAMBDA_PIXEL)

activate_arm('A')
print('Pair:',PAIR_DIR,'| Cùng source/RNG, thay duy nhất GAN giữa A/B.')
'''
n['cells'][11]['source']=helpers+dedent(setup).strip()+'\n'

pair='''
def train_pair(lr,hr):
    G.train();D.train();VGG.eval()
    optimizer_G.zero_grad(set_to_none=True);optimizer_D.zero_grad(set_to_none=True)
    D.requires_grad_(False)
    try:
        sr=G(lr)
        with torch.no_grad():features_hr=VGG(hr)
        features_sr=VGG(sr)
        content=F.l1_loss(features_sr,features_hr);pixel=F.l1_loss(sr,hr)
        if ARM=='B':
            fake_for_G=D(sr);adv=bce(fake_for_G,torch.ones_like(fake_for_G))
        else:adv=sr.new_zeros(())
        total=LAMBDA_PIXEL*pixel+LAMBDA_CONTENT*content+config['lambda_adv']*adv
        assert torch.stack([torch.isfinite(v) for v in [pixel,content,adv,total]]).all().item()
        total.backward();gn=grad_norm_finite(G)
        assert all(p.grad is None for p in D.parameters())
        assert all(p.grad is None for p in VGG.parameters())
        optimizer_G.step();scheduler_G.step()
        pv,cv,av,gv=torch.stack((pixel,content,adv,total)).detach().cpu().tolist()
        optimizer_G.zero_grad(set_to_none=True)
        del features_sr,features_hr,pixel,content,adv,total
        real_value=fake_value=real_probability=fake_probability=dn=0.
        if ARM=='B':
            del fake_for_G
            D.requires_grad_(True);optimizer_D.zero_grad(set_to_none=True)
            real=D(hr);loss_real=bce(real,torch.ones_like(real))
            assert torch.isfinite(loss_real);loss_real.backward()
            fake=D(sr.detach());loss_fake=bce(fake,torch.zeros_like(fake))
            assert torch.isfinite(loss_fake);loss_fake.backward()
            dn=grad_norm_finite(D)
            assert all(p.grad is None for p in G.parameters())
            optimizer_D.step();scheduler_D.step()
            real_value,fake_value,real_probability,fake_probability=torch.stack((loss_real.detach(),
                loss_fake.detach(),real.detach().sigmoid().mean(),fake.detach().sigmoid().mean())).cpu().tolist()
        result={'loss_D':real_value+fake_value,'loss_D_real':real_value,'loss_D_fake':fake_value,
            'loss_pixel':pv,'loss_content':cv,'loss_adv':av,'loss_G':gv,
            'weighted_pixel':LAMBDA_PIXEL*pv,'weighted_content':LAMBDA_CONTENT*cv,
            'weighted_adv':config['lambda_adv']*av,'G_grad_norm':gn,'D_grad_norm':dn,
            'D_train_real_probability':real_probability,'D_train_fake_probability':fake_probability}
    finally:
        D.requires_grad_(True)
        optimizer_G.zero_grad(set_to_none=True);optimizer_D.zero_grad(set_to_none=True)
    return result
'''
s=n['cells'][17]['source'];tree=ast.parse(s)
node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='train_pair')
lines=s.splitlines();lines[node.lineno-1:node.end_lineno]=dedent(pair).strip().splitlines();s='\n'.join(lines)+'\n'
start=s.index('# Chạy1 cặp optimizer thật')
prefix=s[:start];preflight=s[start:]
preflight=preflight.replace("print('Preflight rollback xong, epoch/update của lượt train chưa tăng.')", "print('Preflight',ARM,'đạt và rollback; chưa tăng epoch/update.')")
# A performs no D forward/update; B restores its temporary real optimizer update.
preflight=preflight.replace("assert math.isclose(values['loss_D'],values['loss_D_real']+values['loss_D_fake'],rel_tol=1e-6)", "assert math.isclose(values['loss_D'],values['loss_D_real']+values['loss_D_fake'],rel_tol=1e-6)\n    if ARM=='A':assert not optimizer_D.state and values['weighted_adv']==0")
preflight='def preflight_arm():\n    global preflight_ready\n'+''.join('    '+line+'\n' for line in preflight.splitlines())
n['cells'][17]['source']=prefix+preflight+'\npreflight_arm()\n'
put(15,'''## 7. Inference và preflight có rollback

Mục này thử allocation Adam batch32 rồi phục hồi weights/BN/optimizer/scheduler/RNG.
A không forward hay học D; số0 ở các log D của A là placeholder “không dùng”, không phải D hoàn hảo.
Mục8 tự thực hiện cùng kiểm tra cho B sau khi A xong.
''')

s=n['cells'][19]['source'];bottom=s.index('assert preflight_ready and metrics_setup_ready')
functions=s[:bottom]
functions=functions.replace("'G':G.state_dict(),'D':D.state_dict(),", "'G':G.state_dict(),'D':(D.state_dict() if ARM=='B' else None),")
functions=functions.replace('started=time.perf_counter();totals={};count=0','started=time.perf_counter();totals={};count=0;trace=hashlib.sha256()')
needle="    for idx,batch in enumerate(train_loader,start=1):\n"
functions=functions.replace(needle,needle+'''        trace.update(json.dumps({'ids':batch['image_id'],'xy':batch['crop_xy'].tolist(),
            'h':batch['flip_h'].tolist(),'v':batch['flip_v'].tolist()},sort_keys=True).encode('utf8'))
''')
functions=functions.replace('assert scheduler_G.last_epoch==scheduler_D.last_epoch==24*(epoch+1)', '''assert scheduler_G.last_epoch==24*(epoch+1)
    assert scheduler_D.last_epoch==(24*(epoch+1) if ARM=='B' else 0)
    if ARM=='B':
        a_history=json.loads((PAIR_DIR/'arms/A/history.json').read_text())
        assert trace.hexdigest()==a_history[epoch+1]['training']['crop_trace_sha256'],'A/B không cùng ảnh/crop/RNG.' ''')
functions=functions.replace("'D_steps':24,'G_steps':24,", "'D_steps':(24 if ARM=='B' else 0),'G_steps':24,'crop_trace_sha256':trace.hexdigest(),")
functions=functions.replace("if i==0:scores,sr_cpu=", "if image_id in PREVIEW_IDS:scores,sr_cpu=")
functions=functions.replace('        if i==0:\n            hh,ww=', '        if image_id in PREVIEW_IDS:\n            hh,ww=')
functions=functions.replace("np.savez(run_dir/'source_preview.npz'", "np.savez(run_dir/f'source_preview_{image_id}.npz'")
functions=functions.replace("source_file=run_dir/'source_preview.npz'", "source_file=run_dir/f'source_preview_{image_id}.npz'")
functions=functions.replace("(crop,'G epoch'+str(epoch))", "(crop,ARM+' epoch'+str(epoch))")
functions=functions.replace("fig.savefig(val_dir/'comparison.png',dpi=150)", "fig.savefig(val_dir/f'comparison_{image_id}.png',dpi=150)")
functions=functions.replace('if i==0:del sr_cpu,crop,hrcrop,images', 'if image_id in PREVIEW_IDS:del sr_cpu,crop,hrcrop,images')
functions=functions.replace("print('Epoch',epoch,means", "print('Nhánh',ARM,'epoch',epoch,means")
driver='''
assert metrics_setup_ready and inference_setup_ready
assert not training_incomplete,'Training dở: nạp lại gói checkpoint; không retry từ RAM.'
paused=False
try:
    for name in ARM_ORDER:
        if ARM!=name:activate_arm(name)
        if not preflight_ready:preflight_arm()
        assert preflight_ready
        if not (run_dir/'last.pt').is_file():save_gan('last.pt')
        if pending_validation:validate_epoch()
        while epoch<PILOT_EPOCHS and not early['stopped']:
            elapsed=(time.monotonic()-session_started)/3600
            estimate=(history[-1].get('validation_seconds',0)+
                ((history[-1].get('training') or {}).get('train_seconds',600)))/3600
            if elapsed+estimate+.1>=SESSION_BUDGET_HOURS:
                print('Tạm dừng phiên ở nhánh',ARM,'epoch',epoch,'; xuất ZIP mục10 để resume.');paused=True;break
            train_epoch();validate_epoch()
        print('Nhánh',ARM,'đã hoàn tất',epoch,'/',PILOT_EPOCHS,'epoch.')
        if paused:break
        assert epoch==PILOT_EPOCHS,'Pilot dừng sớm: giữ state và kiểm tra trước khi chuyển nhánh.'
    if not paused:print('HOÀN TẤT A/B: so mục9 rồi xuất ZIP. Không tự train dài hoặc chọn thắng chỉ bằng LPIPS.')
except BaseException:
    if training_incomplete:print('Epoch training dở: phục hồi last.pt ranh giới epoch, không retry RAM.')
    elif pending_validation:print('Validation pending: có thể chạy lại mục8 cùng kernel, không init mục5.')
    raise
print('Kết quả A/B:',PAIR_DIR)
'''
# Retrying validation for B must not activate A and discard a pending B epoch.
driver=driver.replace('for name in ARM_ORDER:', "for name in ARM_ORDER[ARM_ORDER.index(ARM):]:")
n['cells'][19]['source']=functions+dedent(driver).strip()+'\n'
put(18,'''## 8. Chạy A rồi B, tối đa10epoch mỗi nhánh

Validation50ảnh mỗi epoch; epoch0 của từng nhánh phải khớp SRResNet best792.
Mỗi nhánh có last/best riêng. Nếu lỗi validation, chạy lại cell này để retry đúng nhánh đang pending.
Nếu ngắt giữa training, phục hồi ZIP/last thay vì tiếp tục weights dở. Khi A chưa xong, B chưa bắt đầu.
''')
put(20,'''## 9. Đối chiếu cùng epoch và ảnh cố định

Chọn VIEW_EPOCH, VIEW_IMAGE_ID rồi chạy lại cell này. Cell chỉ đọc kết quả; không train/reset.
Giữ cả0007vỏcây,0518xe vàng và0575lông động vật để xem texture, vùng trơn và ô lưới.
Biểu đồ/CSV so cùng số Gupdates. Pilot10epoch chưa đủ kết luận chất lượng cuối hoặc lambda tối ưu.
''')
put(21,'''
VIEW_EPOCH=10
VIEW_IMAGE_ID='0518'  # '0007', '0518', '0575'
data={}
for name in ARM_ORDER:
    p=PAIR_DIR/'arms'/name/'history.json'
    if p.is_file():data[name]=json.loads(p.read_text())
assert data,'Chưa có validation hoàn tất.'
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,key in zip(axes,['PSNR_dB','SSIM','LPIPS']):
    for name,records in data.items():
        ax.plot([r['epoch'] for r in records],[r[key] for r in records],marker='o',label=name+(': pixel+VGG' if name=='A' else ': +GAN'))
    ax.axhline(expected_source_metrics[key],ls=':',label='SRResNet best792')
    ax.axhline(baseline_mean[key],ls='--',label='Bicubic')
    ax.set(xlabel='Epoch (24Gupdates/epoch)',ylabel=key);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(PAIR_DIR/'paired_curves.png',dpi=150);plt.show()
if set(data)=={'A','B'}:
    common=sorted(set(r['epoch'] for r in data['A']) & set(r['epoch'] for r in data['B']))
    paired=[]
    for e in common:
        a=next(r for r in data['A'] if r['epoch']==e);b=next(r for r in data['B'] if r['epoch']==e)
        if e:assert a['training']['crop_trace_sha256']==b['training']['crop_trace_sha256']
        paired.append({'epoch':e,**{name+'_'+key:row[key] for name,row in [('A',a),('B',b)] for key in ['PSNR_dB','SSIM','LPIPS']}})
    with (PAIR_DIR/'paired_metrics.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    print('Cùng epoch/update và trace dữ liệu:',json.dumps(paired,indent=2))
from IPython.display import display,FileLink
assert VIEW_IMAGE_ID in PREVIEW_IDS
for name,records in data.items():
    record=next((r for r in records if r['epoch']==VIEW_EPOCH),None)
    if record is None:print(name,'chưa có epoch',VIEW_EPOCH);continue
    p=PAIR_DIR/'arms'/name/record['validation_dir']/f'comparison_{VIEW_IMAGE_ID}.png'
    print('Nhánh',name,'epoch',VIEW_EPOCH,'ảnh',VIEW_IMAGE_ID)
    if p.is_file():display(Image.open(p))
print('Đánh giá cả màu/cấu trúc/ô lưới, PSNR/SSIM/LPIPS; không tự tuyên bố nhánh thắng từ10epoch.')
''')
put(22,'''## 10. Tải ZIP và resume khi phiên bị ngắt

ZIP giữ trạng thái cả A/B, nguồn, calibration và RNG. Nếu A xong/B chưa xong, phiên sau không train A lại.
Gắn ZIP kết quả này +DIV2K, đặt INPUT_STATE_PATH ở mục1 và RESUME_PAIR=True ở mục3;
chạy1–7 rồi8. Không tự tăng PILOT_EPOCHS=10 khi resume. Run hoàn tất sẽ giữ trạng thái hoàn tất.
Nếu chỉ lỗi validation cùng kernel: chạy lại mục8. Nếu training dở: phục hồi từ ZIP/last.
''')
put(23,'''
assert any((PAIR_DIR/'arms'/name/'last.pt').is_file() for name in ARM_ORDER),'Chạy mục8 để có checkpoint.'
if training_incomplete:print('Epoch RAM dở; ZIP chỉ giữ ranh giới epoch đã lưu.')
archive=Path('/kaggle/working')/f'srgan_result_ablation19_{PAIR_ID}.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in sorted(PAIR_DIR.rglob('*')):
        if p.is_file() and not p.name.endswith('.tmp'):z.write(p,Path(PAIR_ID)/p.relative_to(PAIR_DIR))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
from IPython.display import display,FileLink
print('TẢI ZIP:',archive,'| MB:',round(archive.stat().st_size/1e6,1))
display(FileLink(str(archive)))
''')
n['cells'][24]['source']+='''

### Phạm vi riêng của lesson19

Kế thừa định nghĩa loss/VGG, kiến trúc và nguồn tham chiếu đã ghi ở lesson18; bộ hệ số0.01/1/0.005
trong bảng trên là **của lesson18/BasicSR**, không phải hệ số mới của bài19.
Bài19 thay lambda_pixel bằng median gradient ratio đo trên training để kiểm chứng khả năng neo pixel.
A dùng lambda_adv=0 và D không hoạt động; B dùng0.005 với D mới từ cùng trạng thái khởi tạo.
Không EMA, không học kiến trúc noBN mới, không dùng checkpoint71/101 để nối training.
Calibration local torch2.9/RTX2050; chạy Kaggle có thể khác môi trường, không cam kết bitwise weights.
Cùng trace ảnh/crop giúp đối chứng dữ liệu; không biến kết quả một seed/10epoch thành kết luận tổng quát.
'''
n['cells'][24]['source']='## 11. Nguồn tham chiếu và các điều chỉnh của bài19\n\nBasicSR commit `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a` đã lưu kèm source/license/checksums.\n[Config Modified SRGAN](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml),\n[loss/VGG](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/losses/basic_loss.py),\n[training loop](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/models/srgan_model.py).\nĐây là code framework BasicSR; bài19 là thí nghiệm riêng của project.\n\n| Thành phần | BasicSR Modified | Bài19 |\n|---|---|---|\n| Pixel L1 mean |0.01|54.1989321402, cố định cùng A/B, đo training-only|\n| VGG conv5_4 trước ReLU, L1 mean |1|1, frozen/eval, ImageNet mean/std|\n| Vanilla GAN G |0.005|A=0 và không Dforward; B=0.005|\n| D loss |BCE real + fake|A không dùng; B cùng định nghĩa|\n| Adam G/D |1e-4, betas0.9/0.99|Cùng cấu hình; D chỉ học ở B|\n| G/D |MSRResNet noBN / D128|Giữ G BN/PReLU/Conv9 best792 / D96|\n| EMA |0.999|Không EMA; metric trực tiếp G|\n| Batch/patch |16/HR128|32/HR96 như project|\n| Scheduler |MultiStep50k/100k/200k/300k updates, gamma0.5|Giữ mốc,240updates/nhánh chưa giảmLR|\n| Thời lượng |400k updates|Pilot10epoch/nhánh, không tự mở training dài|\n| Validation |Set14 RGB crop4|FullRGB clampSR,50ảnh internal, như project|\n\nBộ hệ số54.2/1/0.005 **không phải bộ tham số công bố**, không phải lambda tối ưu được chứng minh.\nCalibration torch2.9/RTX2050 mất khoảng22giây,3batch training32, không optimizer update,\nphục hồi weights/BN/RNG. Báo cáo pixel_calibration.json giữ từng ID/crop/norm và điều kiện đo.\nKhác môi trường Kaggle không bảo đảm bitwise weights; cùng trace dữ liệu giúp đối chứng A/B.\nMỗi nhánh dùng cùng G/D/RNG checkpoint0 thật, không nối weights71/101. Một seed/10epoch\nchưa đủ kết luận chất lượng cuối hoặc A/B luôn tốt hơn trên mọi loại ảnh.\n'
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code':ast.parse(c['source'],filename=f'lesson19-cell{i}')
nbformat.validate(nbformat.from_dict(n))
with zipfile.ZipFile(ARCHIVE,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for name,p in files.items():z.write(p,'srgan_ablation19_start/'+name)
    z.writestr('srgan_ablation19_start/lesson19_bundle.json',json.dumps(bundle,indent=2))
with zipfile.ZipFile(ARCHIVE) as z:assert z.testzip() is None
TARGET.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf8')
print('Created',TARGET,'| ZIP bytes',ARCHIVE.stat().st_size,'| fixed lambda',calibration['lambda_pixel'],flush=True)
