import ast
import copy
import hashlib
import json
import zipfile
from pathlib import Path
from textwrap import dedent

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'lesson_18_srgan_basicsr_loss_best_b32.ipynb'
ARCHIVE = ROOT / 'outputs/kaggle_transfer/srgan_start_best792_basicsr_b32.zip'
assert not TARGET.exists(), 'Preserve existing user notebook.'
assert not ARCHIVE.exists(), 'Preserve existing transfer archive.'
source_dir = ROOT / 'outputs/kaggle_transfer/batch32_recovery'
reference_dir = ROOT / 'outputs/code_audit/lesson18_reference'
reference = json.loads((reference_dir / 'reference.json').read_text())
source_meta = json.loads((ROOT / 'outputs/code_audit/lesson18_best_source.json').read_text(encoding='utf8'))
SHA = source_meta['source_sha256']
COMMIT = reference['commit']
assert source_meta['epoch'] == 792 and source_meta['finite']

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

files = {
    'source_srresnet.pt': source_dir / 'best.pt',
    'source_metadata.json': ROOT / 'outputs/code_audit/lesson18_best_source.json',
    'div2k_750_50_seed42.json': source_dir / 'div2k_750_50_seed42.json',
}
for p in (source_dir / 'bicubic_baseline').iterdir():
    if p.is_file():
        files['bicubic_baseline/' + p.name] = p
for p in reference_dir.rglob('*'):
    if p.is_file():
        files['reference/' + p.relative_to(reference_dir).as_posix()] = p
bundle = {'kind': 'srgan_best792_basicsr_input_v1', 'source_epoch': 792,
          'source_sha256': SHA, 'reference_commit': COMMIT,
          'files_sha256': {name: sha(path) for name, path in files.items()}}
assert bundle['files_sha256']['source_srresnet.pt'] == SHA

n = copy.deepcopy(json.loads((ROOT / 'lesson_16_srgan_kaggle_batch32_bnfix.ipynb').read_text(encoding='utf8')))
for i, c in enumerate(n['cells']):
    c['source'] = ''.join(c['source'])
    c['id'] = f'l18-{i:03d}'
    c['metadata'] = {}
    if c['cell_type'] == 'code':
        c.update(outputs=[], execution_count=None)

def put(i, text):
    n['cells'][i]['source'] = dedent(text).strip() + '\n'

put(0, r'''
# Lesson18 — SRGAN từ SRResNet best, bộ loss tham chiếu BasicSR

**Mục đích:** kiểm chứng một bộ loss đã được triển khai công khai, thay vì chọn riêng từng lambda.
Pixel loss giữ ảnh gần HR; VGG loss so sánh đặc trưng; adversarial loss khuyến khích ảnh giống ảnh thật.
Pilot17 hạn chế mất fidelity nhưng chưa vượt G800. Bài này là một thí nghiệm mới, không nối weights GAN cũ.

G khởi tạo từ **SRResNet best theo PSNR, epoch792**, batch32: PSNR27.596301,
SSIM0.793342, LPIPS0.286067 trên50ảnh internal validation. Epoch0 của GAN sẽ đo lại đủ50ảnh,
kiểm tra khớp các số nguồn rồi mới train. Không sử dụng100ảnh final evaluation để chọn tham số.

\[
L_G=0.01\,\operatorname{mean}|SR-HR|
 +\operatorname{mean}|\phi(SR)-\phi(HR)|
 +0.005\,\operatorname{BCEWithLogits}(D(SR),1).
\]

Phi là VGG19 ImageNet **conv5_4 trước ReLU**, torchvision `features[:35]`, không phải `[:36]` của bài17.
LR/HR RGB float32 [0,1]; G có đầu ra tuyến tính. D và các loss nhận SR thô, **không clamp khi học**.
VGG dùng cùng ImageNet mean/std cho SR và HR; không rescale feature thêm.
VGG frozen/eval, nhánh SR vẫn giữ gradient về G; nhánh HR no_grad.

D học BCE(real,1) **cộng** BCE(fake,0), mỗi nhánh mean; không nhân0.005 hoặc0.5.
G rồi D, cùng một SR forward; D nhận SR.detach ở lượt D. G/D train trong cả hai lượt;
khóa parameters D khi học G nhưng BN buffers D vẫn cập nhật. Tỷ lệ1 G update /1 D update.

**Kaggle:** bật GPU và Internet; gắn DIV2K training HR/LR×4 và gói
`srgan_start_best792_basicsr_b32.zip` được giao kèm bài này. Không dùng ZIP khởi tạo last800/pilot17.
Nếu có nhiều ZIP state, chọn INPUT_STATE_PATH ở mục1. Chạy mục1–7 để setup/preflight,
mục8 để train, mục9 xem ảnh/metric, mục10 tải ZIP để resume. Cell mục5 khởi tạo lại model;
không chạy lại khi đang train. Notebook giữ batch32, FP32, HR96/LR24,750/50,24batch/epoch.

**Dừng:** validation mỗi epoch; LPIPS min_delta1e-4, patience30 như đã thống nhất.
Không giới hạn5/10epoch. Ngân sách10giờ/phiên chỉ tạm dừng ở ranh giới epoch, cần tải ZIP/resume.
Lưu last, best LPIPS và best PSNR riêng; best có thể vẫn là epoch0. LPIPS giảm không đủ kết luận ảnh đẹp.

Đây là **áp dụng bộ loss/optimizer/loop của BasicSR vào kiến trúc hiện tại**, không phải reproduction toàn bộ.
So với pilot17, đổi cả nguồn G, VGG loss, hệ số, Adam beta2 và D reduction; kết quả mới không phải
ablation chỉ thay một lambda. Bảng tham chiếu ở cuối notebook ghi rõ các khác biệt.
Assistant chỉ kiểm tra file/checkpoint, cấu trúc và cú pháp trước giao; chưa chạy cell hoặc training bài18.
''')
put(1, '''
## 1. Chọn gói best792 hoặc gói kết quả lesson18

Gói khởi tạo chứa checkpoint best, split, Bicubic baseline và bản mã tham chiếu đã cố định phiên bản.
Nếu gắn nhiều ZIP, đặt INPUT_STATE_PATH rõ ràng. Không tự chọn run mới nhất.
''')
put(5, '''
## 3. Cấu hình loss, Adam và điều kiện dừng

Batch32, FP32, Adam G/D lr1e-4, betas(0.9,0.99), không weight decay theo tham chiếu.
MultiStepLR giảm LR còn0.5 ở50k/100k/200k/300k **optimizer updates**, không phải epoch.
Với24updates/epoch, mốc đầu ở khoảng2084epoch; early stopping có thể đến trước nhiều.
Không bắt chạy đủ400k updates như thí nghiệm nguồn; không EMA ở bài này (đánh giá trực tiếp G có BN).
Ngân sách10giờ/phiên là tạm dừng để xuất ZIP; không bảo đảm tránh mọi timeout bên ngoài.
''')
s = n['cells'][6]['source']
s = s.replace("SOURCE_SHA256='29c9407bf777a601bfc89507e6f3a69593f7a46aae48c535f0359b21817389f3'", f"SOURCE_SHA256='{SHA}'")
s += f"\nSOURCE_EPOCH=792\nREFERENCE_COMMIT='{COMMIT}'\nLAMBDA_PIXEL=0.01\nLAMBDA_CONTENT=1.0\nLAMBDA_ADV=0.005\nADAM_BETAS=(0.9,0.99)\nLR_MILESTONES=[50000,100000,200000,300000]\nLR_GAMMA=0.5\n"
s = s.replace("RESUME_FROM=None  # Ví dụ: STATE_ROOT/'.../last.pt' của SRGAN; không phải SRResNet.", "RESUME_FROM=None  # Resume: STATE_ROOT/'ten_run_lesson18/last.pt'; fresh để None.")
n['cells'][6]['source'] = s
put(7, '''
## 4. G/D hiện tại và VGG trước ReLU

Giữ nguyên G có BN/PReLU để nạp đúng toàn bộ225state tensors từ best792. D vẫn nhận HR/SR96,
trả logits[B,1], không sigmoid trước BCE. Chỉ đổi bộ trích đặc trưng sang conv5_4 trước ReLU:
ảnh[B,3,96,96] → feature[B,512,6,6]. VGG không phải mạng được train trong bài này.
''')
s = n['cells'][8]['source']
s = s.replace('self.features = backbone.features[:36]', '''# Index34 is conv5_4. Stop before ReLU at index35.
        assert isinstance(backbone.features[34], nn.Conv2d)
        assert isinstance(backbone.features[35], nn.ReLU)
        self.features = backbone.features[:35]''')
n['cells'][8]['source'] = s
put(10, '''
## 5. Khởi tạo G từ best792 / resume lesson18

Fresh chỉ nạp model_state của SRResNet best; D và Adam mới, không mang optimizer SRResNet sang GAN.
Kiểm tra SHA256, epoch792, split và225state tensors. Resume chỉ nhận checkpoint cùng config lesson18,
bao gồm G/D, Adam, scheduler, RNG, history và early stopping; giữ nguyên patience đang có.
''')
helpers = n['cells'][11]['source'].split("config={'kind'")[0]
setup = '''
bundle_paths=sorted(STATE_ROOT.rglob('lesson18_bundle.json'))
assert len(bundle_paths)==1, 'Gắn đúng ZIP best792/lesson18 hoặc chọn INPUT_STATE_PATH.'
BUNDLE_ROOT=bundle_paths[0].parent
bundle=json.loads(bundle_paths[0].read_text(encoding='utf8'))
assert bundle['kind']=='srgan_best792_basicsr_input_v1'
assert bundle['source_sha256']==SOURCE_SHA256 and bundle['source_epoch']==SOURCE_EPOCH
assert bundle['reference_commit']==REFERENCE_COMMIT
for name,expected in bundle['files_sha256'].items():
    candidate=(BUNDLE_ROOT/name).resolve()
    assert candidate.is_relative_to(BUNDLE_ROOT.resolve())
    assert candidate.is_file() and sha256(candidate)==expected, name
source_metadata=json.loads((BUNDLE_ROOT/'source_metadata.json').read_text(encoding='utf8'))
expected_source_metrics=source_metadata['history_row'][0]
reference_metadata=json.loads((BUNDLE_ROOT/'reference/reference.json').read_text())
assert reference_metadata['commit']==REFERENCE_COMMIT
config={'kind':'srgan_basicsr_loss_best_v4','batch_size':BATCH_SIZE,'lr_patch':24,'scale':4,
    'channels':64,'num_blocks':16,'lr_G':1e-4,'lr_D':1e-4,'betas':list(ADAM_BETAS),
    'lambda_pixel':LAMBDA_PIXEL,'lambda_content':LAMBDA_CONTENT,'lambda_adv':LAMBDA_ADV,
    'pixel_criterion':'L1_mean_BCHW','content_criterion':'L1_mean_BCHW',
    'gan_criterion':'BCEWithLogits_mean','D_reduction':'sum_real_fake_means',
    'dtype':'float32','seed':42,'source_sha256':SOURCE_SHA256,'source_epoch':SOURCE_EPOCH,
    'source_selection':'best internal validation PSNR',
    'manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),
    'vgg':'VGG19_IMAGENET1K_V1_features[:35]_conv5_4_preReLU',
    'vgg_input_norm':'ImageNet_mean_std_RGB_0_1;range_norm=False;raw_SR',
    'bn_policy':'G.train,D.train in both phases;freeze D parameters for G;VGG.eval',
    'update_order':'G_then_D_shared_SR','reference_commit':REFERENCE_COMMIT,
    'reference_files':reference_metadata['files'],
    'scheduler':{'kind':'MultiStepLR_per_optimizer_update','milestones':LR_MILESTONES,'gamma':LR_GAMMA},
    'ema_decay':0.0,'revision_scope':'reference_loss_optimizer_loop_on_existing_G_BN_D96',
    'patience':EARLY_PATIENCE,'min_delta':EARLY_MIN_DELTA,'best':'mean LPIPS minimum'}
assert BATCH_SIZE==32 and EARLY_PATIENCE>0 and EARLY_MIN_DELTA>=0
assert (LAMBDA_PIXEL,LAMBDA_CONTENT,LAMBDA_ADV)==(.01,1.,.005)
assert source_metadata['config']['manifest_sha256']==config['manifest_sha256']
random.seed(42);np.random.seed(42);torch.manual_seed(42)
G=SRResNet().to(DEVICE);D=SRGANDiscriminator().to(DEVICE)
VGG=VGG54().to(DEVICE).eval().requires_grad_(False)
optimizer_G=torch.optim.Adam(G.parameters(),lr=1e-4,betas=ADAM_BETAS)
optimizer_D=torch.optim.Adam(D.parameters(),lr=1e-4,betas=ADAM_BETAS)
scheduler_G=torch.optim.lr_scheduler.MultiStepLR(optimizer_G,milestones=LR_MILESTONES,gamma=LR_GAMMA)
scheduler_D=torch.optim.lr_scheduler.MultiStepLR(optimizer_D,milestones=LR_MILESTONES,gamma=LR_GAMMA)
bce=nn.BCEWithLogitsLoss(reduction='mean')
resume_path=None
if RESUME_FROM:
    resume_path=Path(RESUME_FROM)
    if not resume_path.is_absolute():resume_path=STATE_ROOT/resume_path
    saved=torch.load(resume_path,map_location='cpu',weights_only=True)
    assert saved['kind']=='srgan_checkpoint' and saved['config']==config, 'Chỉ resume cùng config lesson18.'
    G.load_state_dict(saved['G'],strict=True);D.load_state_dict(saved['D'],strict=True)
    optimizer_G.load_state_dict(saved['optimizer_G']);optimizer_D.load_state_dict(saved['optimizer_D'])
    scheduler_G.load_state_dict(saved['scheduler_G']);scheduler_D.load_state_dict(saved['scheduler_D'])
    epoch=saved['epoch'];history=saved['history'];early=saved['early']
    best_lpips=saved['best_lpips'];best_psnr=saved['best_psnr']
    pending_validation=saved['pending_validation'];pending_train=saved['pending_train']
    assert [r['epoch'] for r in history]==list(range(len(history)))
    assert len(history)==epoch+(0 if pending_validation else 1)
    assert scheduler_G.last_epoch==scheduler_D.last_epoch==24*epoch
    checkpoint_rng=saved['rng'];del saved
else:
    gan_configs=[p for p in STATE_ROOT.rglob('config.json')
        if json.loads(p.read_text(encoding='utf8')).get('kind','').startswith('srgan_')]
    assert not gan_configs, 'Gói kết quả GAN: đặt RESUME_FROM tới last.pt lesson18.'
    epoch=0;history=[];pending_validation=True;pending_train=None
    early={'anchor':None,'bad_epochs':0,'stopped':False}
    best_lpips=float('inf');best_psnr=-float('inf');checkpoint_rng=None
source_path=Path(SOURCE_G_PATH) if SOURCE_G_PATH else BUNDLE_ROOT/'source_srresnet.pt'
assert source_path.is_file() and sha256(source_path)==SOURCE_SHA256, 'Cần best792 đúng SHA256, không phải last800.'
source=torch.load(source_path,map_location='cpu',weights_only=True)
assert source['epoch']==SOURCE_EPOCH and source['config']['batch_size']==32
assert source['config']['manifest_sha256']==config['manifest_sha256']
assert len(source['model_state'])==225
assert all(torch.isfinite(v).all().item() for v in source['model_state'].values())
if not resume_path:
    G.load_state_dict(source['model_state'],strict=True)
    assert all(torch.equal(v.detach().cpu(),source['model_state'][k]) for k,v in G.state_dict().items())
    assert not optimizer_G.state and not optimizer_D.state
del source
run_id='kaggle_srgan_basicsr_best_b32_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
run_dir=ROOT/'outputs/lesson_18_srgan_basicsr_best'/run_id
run_dir.mkdir(parents=True,exist_ok=False)
# Bundle remains self-contained in every exported result.
for name in list(bundle['files_sha256'])+['lesson18_bundle.json']:
    destination=run_dir/name;destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(BUNDLE_ROOT/name,destination)
if resume_path:
    old_run=resume_path.parent
    for folder in old_run.iterdir():
        if folder.is_dir() and (folder.name.startswith('epoch_') or folder.name=='inference_checks'):
            shutil.copytree(folder,run_dir/folder.name,dirs_exist_ok=True)
    for name in ['best_lpips.pt','best_psnr.pt','source_preview.npz','source_epoch0_check.json']:
        if (old_run/name).is_file():shutil.copy2(old_run/name,run_dir/name)
    assert not history or all((run_dir/name).is_file() for name in ['best_lpips.pt','best_psnr.pt'])
G.eval();D.eval();model=G
runtime={'torch':str(torch.__version__),'torchvision':metadata.version('torchvision'),
    'gpu':torch.cuda.get_device_name(0),'device_count':torch.cuda.device_count(),
    'resume_from':str(RESUME_FROM),'reference_commit':REFERENCE_COMMIT,
    'source_checkpoint_epoch':SOURCE_EPOCH,'precision':'FP32; no AMP'}
write_json_atomic(run_dir/'config.json',config);write_json_atomic(run_dir/'runtime.json',runtime)
if history:write_json_atomic(run_dir/'history.json',history)
if checkpoint_rng is not None:restore_rng(checkpoint_rng)
training_incomplete=False;preflight_ready=False
print('Run:',run_dir,'| SRGAN epoch:',epoch,'| pending validation:',pending_validation)
print('G nguồn: best PSNR epoch792 | SHA256:',SOURCE_SHA256)
print('Loss weights pixel/VGG/adv:',LAMBDA_PIXEL,LAMBDA_CONTENT,LAMBDA_ADV,'| Adam betas:',ADAM_BETAS)
print('Early stopping:',early)
'''
n['cells'][11]['source'] = helpers + dedent(setup).strip() + '\n'

s = n['cells'][17]['source']
s = s.replace('# Training-loop semantics adapted from BasicSR v1.4.2 SRGANModel.\n    # Keep existing architecture/loss/Adam settings as a controlled mode-policy fix.',
              '# Loss and optimization semantics from the pinned BasicSR source.\n    # Existing G with BN and D96 are retained; no EMA.')
s = s.replace('content=F.mse_loss(features_sr,features_hr)', 'content=F.l1_loss(features_sr,features_hr)\n        pixel=F.l1_loss(sr,hr)')
s = s.replace('total=content+.001*adv', 'total=LAMBDA_PIXEL*pixel+LAMBDA_CONTENT*content+LAMBDA_ADV*adv')
s = s.replace('[content,adv,total]', '[pixel,content,adv,total]')
s = s.replace('content_value,adv_value,total_value=torch.stack((content,adv,total))',
              'pixel_value,content_value,adv_value,total_value=torch.stack((pixel,content,adv,total))')
s = s.replace('fake_for_G,content,adv,total', 'fake_for_G,pixel,content,adv,total')
s = s.replace('(.5*loss_real).backward()', 'loss_real.backward()')
s = s.replace('(.5*loss_fake).backward()', 'loss_fake.backward()')
s = s.replace("'loss_D':.5*(real_value+fake_value)", "'loss_D':real_value+fake_value")
s = s.replace("'loss_content':content_value,'loss_adv':adv_value,'loss_G':total_value,", "'loss_pixel':pixel_value,'loss_content':content_value,'loss_adv':adv_value,'loss_G':total_value,\n            'weighted_pixel':LAMBDA_PIXEL*pixel_value,'weighted_content':LAMBDA_CONTENT*content_value,\n            'weighted_adv':LAMBDA_ADV*adv_value,")
s = s.replace('optimizer_D.step()\n', 'optimizer_D.step()\n        scheduler_G.step();scheduler_D.step()\n')
s = s.replace("backup_od=copy.deepcopy(cpu_tree(optimizer_D.state_dict()))", "backup_od=copy.deepcopy(cpu_tree(optimizer_D.state_dict()))\nbackup_sg=copy.deepcopy(scheduler_G.state_dict());backup_sd=copy.deepcopy(scheduler_D.state_dict())")
s = s.replace("peak=torch.cuda.max_memory_allocated()/2**30", "assert math.isclose(values['loss_G'],sum(values[k] for k in ['weighted_pixel','weighted_content','weighted_adv']),rel_tol=1e-5,abs_tol=1e-6)\n    assert math.isclose(values['loss_D'],values['loss_D_real']+values['loss_D_fake'],rel_tol=1e-6)\n    peak=torch.cuda.max_memory_allocated()/2**30")
s = s.replace('optimizer_G.load_state_dict(backup_og);optimizer_D.load_state_dict(backup_od)',
              'optimizer_G.load_state_dict(backup_og);optimizer_D.load_state_dict(backup_od)\n    scheduler_G.load_state_dict(backup_sg);scheduler_D.load_state_dict(backup_sd)')
s = s.replace('del backup_G,backup_D,backup_og,backup_od', 'assert scheduler_G.state_dict()==backup_sg and scheduler_D.state_dict()==backup_sd\n    del backup_G,backup_D,backup_og,backup_od,backup_sg,backup_sd')
n['cells'][17]['source'] = s

s = n['cells'][19]['source']
s = s.replace("'optimizer_G':optimizer_G.state_dict(),'optimizer_D':optimizer_D.state_dict(),", "'optimizer_G':optimizer_G.state_dict(),'optimizer_D':optimizer_D.state_dict(),\n        'scheduler_G':scheduler_G.state_dict(),'scheduler_D':scheduler_D.state_dict(),")
s = s.replace("['loss_D','loss_content','loss_adv']", "['loss_D','weighted_pixel','weighted_content','weighted_adv']")
s = s.replace('epoch+=1;pending_train=', 'assert scheduler_G.last_epoch==scheduler_D.last_epoch==24*(epoch+1)\n    epoch+=1;pending_train=')
s = s.replace("'D_steps':24,'G_steps':24}", "'D_steps':24,'G_steps':24,\n        'optimizer_updates_total':24*epoch,'next_lr_G':optimizer_G.param_groups[0]['lr'],\n        'next_lr_D':optimizer_D.param_groups[0]['lr']}")
s = s.replace("'G last800 trước GAN'", "'SRResNet best792 (G epoch0)'")
gate = '''
    if epoch==0:
        tolerances={'PSNR_dB':1e-3,'SSIM':1e-5,'LPIPS':1e-4}
        check={'source_epoch':SOURCE_EPOCH,'source_sha256':SOURCE_SHA256,'images':len(rows),
            'actual':{k:means[k] for k in tolerances},
            'expected':{k:expected_source_metrics[k] for k in tolerances},'absolute_tolerances':tolerances}
        check['passed']=all(abs(means[k]-expected_source_metrics[k])<=tol for k,tol in tolerances.items())
        write_json_atomic(run_dir/'source_epoch0_check.json',check)
        assert check['passed'], 'Epoch0 không khớp SRResNet best. Dừng trước training; xem source_epoch0_check.json.'
        print('Epoch0 khớp SRResNet best792 trên đủ50ảnh; đã lưu nguồn baseline.')
'''
needle="    record={'epoch':epoch,**means,'training':pending_train,"
assert needle in s
s = s.replace(needle, gate.rstrip()+'\n'+needle)
n['cells'][19]['source'] = s
put(20, '''
## 9. So với SRResNet best792 và Bicubic

Chọn VIEW_EPOCH ở cell dưới; chỉ xem ảnh/metric đã lưu, không reset hay train lại G.
Ảnh cùng crop từ full-image inference. Epoch0 là SRResNet best792, không phải last800.
Xem cả PSNR/SSIM/LPIPS và hạt/hoa văn giả. Best LPIPS có thể khác last và best PSNR.
''')
s = n['cells'][21]['source']
s = s.replace("label='G pretrained epoch0'", "label='SRResNet best792'")
s += "\nprint('Best LPIPS epoch:',min(history,key=lambda r:r['LPIPS'])['epoch'])\nprint('Best PSNR epoch:',max(history,key=lambda r:r['PSNR_dB'])['epoch'])\nprint('Last epoch:',epoch,'| epoch0 là G best792 chưa fine-tune GAN.')\n"
n['cells'][21]['source'] = s
put(22, '''
## 10. Tải ZIP và resume phiên Kaggle sau

ZIP chứa best/last GAN, source best792, manifest/Bicubic, code tham chiếu, config,
history/ảnh, optimizer/scheduler/RNG và early stopping. Không chứa dataset hoặc VGG weights.
Tải ZIP trước khi hết phiên; lưu ipynb không thay thế lưu weights.

Phiên sau gắn ZIP kết quả này +DIV2K. Ở mục1 đặt INPUT_STATE_PATH tới ZIP;
chạy mục1 để giải nén/in STATE_ROOT. Ở mục3 đặt RESUME_FROM=STATE_ROOT/'ten_run/last.pt'.
Sau đó chạy mục2–7 và8. Resume không reset patience; run đã early stop sẽ giữ trạng thái dừng.
Nếu validation lỗi, last có pending_validation=True: chỉ làm lại validation, không train trùng epoch.
Nếu ngắt giữa training, nạp lại last ranh giới epoch; không tiếp tục từ weights dở trong RAM.
''')

table = f'''
## 11. Nguồn tham chiếu và phạm vi áp dụng

BasicSR commit **`{COMMIT}`**; đã lưu bản nguồn và SHA256 trong gói input/result.
[Config Modified SRGAN](https://github.com/XPixelGroup/BasicSR/blob/{COMMIT}/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml),
[losses](https://github.com/XPixelGroup/BasicSR/blob/{COMMIT}/basicsr/losses/basic_loss.py),
[GANLoss](https://github.com/XPixelGroup/BasicSR/blob/{COMMIT}/basicsr/losses/gan_loss.py),
[VGG](https://github.com/XPixelGroup/BasicSR/blob/{COMMIT}/basicsr/archs/vgg_arch.py),
[training loop](https://github.com/XPixelGroup/BasicSR/blob/{COMMIT}/basicsr/models/srgan_model.py).
Đây là implementation của framework BasicSR, không phải code chính thức của tác giả SRGAN.

| Hạng mục | BasicSR Modified SRGAN | Lesson18 |
|---|---|---|
| Pixel / VGG / GAN | L1 0.01 / conv5_4 trước ReLU L1 1 / vanilla BCE 0.005 | Khớp định nghĩa/reduction/hệ số |
| VGG input | RGB [0,1], ImageNet mean/std, range_norm=False | Khớp; SR thô không clamp trước loss |
| G | MSRResNet không BN, LeakyReLU | Giữ SRResNet BN/PReLU/Conv9, nạp strict best792 |
| D / patch | VGGStyleD128, HR128 | D96 hiện tại, HR96; không đổi shape/kiến trúc |
| D loss / update | BCE real + fake, G→D 1:1, SR.detach | Khớp; không dùng0.5 của bài16/17 |
| Adam | lr1e-4, betas(0.9,0.99) | Khớp G và D, optimizer mới |
| Scheduler | MultiStep50k/100k/200k/300k, gamma0.5 | Cùng mốc, đếm optimizer updates sau mỗi cặp G/D |
| EMA | 0.999, G tham chiếu không BN | Không dùng EMA; metric/checkpoint trực tiếp G có BN |
| Data / batch | DIV2K, HR128, batch16, enlarge100 | Split750/50, HR96, batch32,24batch/epoch |
| Thời lượng | 400k iterations | Early stopping LPIPS30, không buộc400k; pause10h/phiên |
| Validation | Set14, RGB crop4 cho PSNR | Giữ full RGB clampSR của project;50ảnh,3metrics |

Nguồn SRResNet: `best.pt`, epoch792, SHA256 `{SHA}`.
Mốc loss/scheduler đã có tiền lệ, **chưa chứng minh tối ưu cho G/dataset hiện tại**.
Không so trực tiếp điểm published với điểm project vì protocol khác nhau.
'''
n['cells'].append({'cell_type':'markdown','id':'l18-reference','metadata':{},'source':table.strip()+'\n'})

for i, c in enumerate(n['cells']):
    if c['cell_type'] == 'code':
        ast.parse(c['source'], filename=f'lesson18-cell-{i}')
nbformat.validate(nbformat.from_dict(n))

with zipfile.ZipFile(ARCHIVE, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for name, p in files.items():
        z.write(p, 'srgan_best792_basicsr_start/' + name)
    z.writestr('srgan_best792_basicsr_start/lesson18_bundle.json', json.dumps(bundle, ensure_ascii=False, indent=2))
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
TARGET.write_text(json.dumps(n, ensure_ascii=False, indent=1), encoding='utf8')
print('Created:', TARGET)
print('Input:', ARCHIVE, ARCHIVE.stat().st_size, 'bytes')
print('Syntax/schema/ZIP CRC PASS. No notebook cells executed.')
