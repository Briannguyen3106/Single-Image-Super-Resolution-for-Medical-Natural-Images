import ast,copy,hashlib,json,zipfile
from pathlib import Path
from textwrap import dedent
import nbformat
ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/lesson_16_srgan_bnfix/kaggle_srgan_bnfix_b32_20261030T100437Z_c9e07b38'
target=ROOT/'lesson_17_srgan_pixel_anchor_pilot.ipynb'
assert not target.exists(),'Preserve existing notebook; inspect before updating.'
history=json.loads((run/'history.json').read_text())[:6]
def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
files={
 'initial_control.pt':run/'best_psnr.pt','source_srresnet.pt':run/'source_srresnet.pt',
 'div2k_750_50_seed42.json':run/'div2k_750_50_seed42.json',
 'control_config.json':run/'config.json','control_runtime.json':run/'runtime.json'}
for p in (run/'bicubic_baseline').iterdir():
    if p.is_file():files['bicubic_baseline/'+p.name]=p
for row in history:
    for name in ['per_image.csv','comparison.png','summary.json']:
        p=run/row['validation_dir']/name
        assert p.is_file();files['control/'+row['validation_dir']+'/'+name]=p
control_bytes=json.dumps(history,ensure_ascii=False,indent=2).encode('utf8')
bundle={'kind':'pixel_anchor_pilot_input_v1','control_run':run.name,'control_epochs':list(range(6)),
    'files_sha256':{name:sha(p) for name,p in files.items()}}
bundle['files_sha256']['control_history.json']=hashlib.sha256(control_bytes).hexdigest()
archive=ROOT/'outputs/kaggle_transfer/srgan_start_pixel_anchor_pilot_b32.zip'
assert not archive.exists(),'Preserve existing archive.'
print('Packaging paired initial state and existing control0..5...',flush=True)
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for name,p in files.items():z.write(p,'pixel_anchor_pilot_start/'+name)
    z.writestr('pixel_anchor_pilot_start/control_history.json',control_bytes)
    z.writestr('pixel_anchor_pilot_start/pilot_bundle.json',json.dumps(bundle,indent=2))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
n=json.loads((ROOT/'lesson_16_srgan_kaggle_batch32_bnfix.ipynb').read_text(encoding='utf8'))
for i,c in enumerate(n['cells']):
    c['source']=''.join(c['source']);c['id']=f'l17-{i:03}'
    c['metadata']={}
    if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
n['cells'][0]['source']=dedent('''
# Lesson17 — Kiểm chứng pixel anchor trước khi train SRGAN dài

**Mục đích:** giữ cấu trúc/màu bằng ràng buộc pixel, đồng thời giữ VGG và GAN để học texture.
Run16 cho thấy VGG/LPIPS tốt hơn nhưng pixel fidelity suy giảm. Bài này kiểm tra một thay đổi loss,
chưa khẳng định đây là công thức tốt nhất hoặc sẽ đạt chất lượng mong muốn.

Nhánh A đã có: lesson16 epoch0..5. Nhánh B chạy mới **tối đa5epoch**, cùng G800, cùng D ban đầu,
cùng Adam/RNG khởi đầu, batch32, LR1e-4, kiến trúc/BN/augmentation/FP32 và50ảnh validation.
Không cần train lại A; không nối weights148/178. Khoảng5epoch chỉ phát hiện suy giảm sớm,
không đủ đánh giá hội tụ hay chất lượng cuối của GAN.

\[L_B=L_{VGG}+0.001L_{adv}+\lambda_{pixel}\operatorname{mean}|SR-HR|.\]

Pixel L1 yêu cầu SR gần đúng HR ở từng vị trí. Giữ nguyên VGG54 **sau ReLU, MSE** như A để
đối chiếu riêng việc thêm pixel term. Không clamp SR trong loss.

Không sao chép hệ số khác scale từ framework: lambda_pixel được đo **một lần trên3batch training32**,
lấy median norm(grad VGG)/norm(grad pixel L1) trên toàn G, để hai thành phần có cùng cỡ gradient
ở điểm khởi tạo. Chụp/phục hồi BN và RNG, không cập nhật weights khi đo. Sau đó lambda cố định.
Đây là heuristic cho pilot, không phải hệ số được paper chứng minh tối ưu; không dùng validation để chọn lambda.

Tham khảo: [BasicSR Modified SRGAN](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml)
có pixel L1 + perceptual + GAN. Bài này là ablation trên G có BN hiện tại, **không tái hiện recipe Modified**
(recipe đó khác kiến trúc, feature trước ReLU, criterion, weights và schedule). Mode policy tiếp tục dùng
BasicSR v1.4.2 commit651835a như lesson16.

**Kaggle:** gắn ZIP `srgan_start_pixel_anchor_pilot_b32.zip` và DIV2K training. Thay gói khởi tạo cũ;
nếu gắn nhiều ZIP state, chọn INPUT_STATE_PATH ở mục1. GPU/Internet như lesson16.
Chạy mục1–7 để setup/calibration/preflight, mục8 để chạy pilot, mục9 đối chiếu cùng epoch, mục10 xuất ZIP.
Cell mục5 reset model khi chạy lại; không chạy khi đang train. Resume chỉ last.pt của chính lesson17.

Checkpoint best LPIPS/best PSNR vẫn lưu riêng, nhưng **không tự quyết định train dài từ LPIPS**.
Xem cả PSNR/SSIM/LPIPS và ảnh trước khi chọn bước tiếp. Không dùng100ảnh final evaluation.
''').strip()+'\n'
n['cells'][1]['source']='## 1. Input gói pilot có checkpoint0 và đối chứng0..5\n\nGói này giữ đúng cả G/D/Adam/RNG ban đầu của run16; không phải checkpoint148/178.\n'
n['cells'][5]['source']='## 3. Cấu hình pilot: tối đa5epoch, batch32 như cũ\n\nLambda pixel đo trên training; không dùng ảnh validation để chọn hệ số.\n'
n['cells'][6]['source']+='\nPILOT_EPOCHS=5\nCALIBRATION_BATCHES=3\n'
n['cells'][10]['source']='## 5. Nạp trạng thái ban đầu đối chứng / resume lesson17\n\nFresh nạp đúng checkpoint0 của run16, gồm D/Adam/RNG; G bằng nguồn last800.\n'
helpers=n['cells'][11]['source'].split("config={'kind'")[0]
n['cells'][11]['source']=helpers+dedent('''
bundle_paths=sorted(STATE_ROOT.rglob('pilot_bundle.json'))
assert len(bundle_paths)==1,'Chọn đúng ZIP pixel-anchor pilot hoặc ZIP kết quả lesson17.'
BUNDLE_ROOT=bundle_paths[0].parent
bundle=json.loads(bundle_paths[0].read_text(encoding='utf8'))
assert bundle['kind']=='pixel_anchor_pilot_input_v1'
for name,expected in bundle['files_sha256'].items():
    candidate=(BUNDLE_ROOT/name).resolve()
    assert candidate.is_relative_to(BUNDLE_ROOT.resolve())
    assert candidate.is_file() and sha256(candidate)==expected,name
control_history=json.loads((BUNDLE_ROOT/'control_history.json').read_text())
control_config=json.loads((BUNDLE_ROOT/'control_config.json').read_text())
control_runtime=json.loads((BUNDLE_ROOT/'control_runtime.json').read_text())
assert [r['epoch'] for r in control_history]==list(range(PILOT_EPOCHS+1))
assert control_config['kind']=='srgan_bn_consistent_v2'
assert BATCH_SIZE==control_config['batch_size']==32
assert PILOT_EPOCHS==5 and CALIBRATION_BATCHES==3,'Giữ thiết kế pilot trước khi mở thí nghiệm khác.'
assert EARLY_PATIENCE==control_config['patience'] and EARLY_MIN_DELTA==control_config['min_delta']
assert control_config['source_sha256']==SOURCE_SHA256
assert control_config['manifest_sha256']==hashlib.sha256(manifest_bytes).hexdigest()
assert sha256(BUNDLE_ROOT/'source_srresnet.pt')==SOURCE_SHA256
random.seed(42);np.random.seed(42);torch.manual_seed(42)
G=SRResNet().to(DEVICE);D=SRGANDiscriminator().to(DEVICE)
VGG=VGG54().to(DEVICE).eval().requires_grad_(False)
optimizer_G=torch.optim.Adam(G.parameters(),lr=1e-4,betas=(.9,.999))
optimizer_D=torch.optim.Adam(D.parameters(),lr=1e-4,betas=(.9,.999))
bce=nn.BCEWithLogitsLoss()
resume_path=None
if RESUME_FROM:
    resume_path=Path(RESUME_FROM)
    if not resume_path.is_absolute():resume_path=STATE_ROOT/resume_path
    saved=torch.load(resume_path,map_location='cpu',weights_only=True)
    assert saved['kind']=='srgan_checkpoint' and saved['config']['kind']=='srgan_pixel_anchor_pilot_v3'
    pixel_weight=saved['config']['lambda_pixel']
    assert isinstance(pixel_weight,(int,float)) and math.isfinite(pixel_weight) and pixel_weight>0
else:
    assert not list(STATE_ROOT.rglob('config.json')),'Gói kết quả: đặt RESUME_FROM tới last.pt lesson17.'
    saved=torch.load(BUNDLE_ROOT/'initial_control.pt',map_location='cpu',weights_only=True)
    assert saved['epoch']==0 and saved['pending_validation'] is False
    assert saved['config']==control_config and len(saved['history'])==1
    assert not saved['optimizer_G']['state'] and not saved['optimizer_D']['state']
    pixel_weight=None
config=dict(control_config)
config.update(kind='srgan_pixel_anchor_pilot_v3',revision_scope='add_pixel_L1_only',
    pilot_epochs=PILOT_EPOCHS,pixel_criterion='L1_mean_BCHW',lambda_pixel=pixel_weight,
    lambda_pixel_policy='median_VGG_to_L1_full_G_gradient_norm_3_training_batches32',
    calibration_batches=CALIBRATION_BATCHES,control_initial_sha256=bundle['files_sha256']['initial_control.pt'])
if resume_path:assert saved['config']==config,'Config resume khác pilot.'
G.load_state_dict(saved['G'],strict=True);D.load_state_dict(saved['D'],strict=True)
optimizer_G.load_state_dict(saved['optimizer_G']);optimizer_D.load_state_dict(saved['optimizer_D'])
checkpoint_rng=saved['rng']
if resume_path:
    epoch=saved['epoch'];history=saved['history'];early=saved['early']
    best_lpips=saved['best_lpips'];best_psnr=saved['best_psnr']
    pending_validation=saved['pending_validation'];pending_train=saved['pending_train']
    assert len(history)==epoch+(0 if pending_validation else 1)
else:
    epoch=0;history=[];pending_validation=True;pending_train=None
    early={'anchor':None,'bad_epochs':0,'stopped':False}
    best_lpips=float('inf');best_psnr=-float('inf')
assert [r['epoch'] for r in history]==list(range(len(history)))
assert 0<=epoch<=PILOT_EPOCHS
del saved
run_id='kaggle_srgan_anchor_pilot_b32_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
run_dir=ROOT/'outputs/lesson_17_srgan_pixel_anchor'/run_id
run_dir.mkdir(parents=True,exist_ok=False)
# Keep paired input/provenance inside exported results for self-contained resume.
for name in list(bundle['files_sha256'])+['pilot_bundle.json']:
    source=BUNDLE_ROOT/name;destination=run_dir/name
    destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
if resume_path:
    old_run=resume_path.parent
    for folder in old_run.iterdir():
        if folder.is_dir() and (folder.name.startswith('epoch_') or folder.name=='inference_checks'):
            shutil.copytree(folder,run_dir/folder.name,dirs_exist_ok=True)
    for name in ['best_lpips.pt','best_psnr.pt','source_preview.npz','pixel_calibration.json','control_epoch0_check.json']:
        if (old_run/name).is_file():shutil.copy2(old_run/name,run_dir/name)
    assert not history or all((run_dir/name).is_file() for name in ['best_lpips.pt','best_psnr.pt'])
G.eval();D.eval();model=G
runtime={'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0),
    'device_count':torch.cuda.device_count(),'resume_from':str(RESUME_FROM),
    'control_runtime':control_runtime,'paired_environment_match':str(torch.__version__)==control_runtime['torch'] and torch.cuda.get_device_name(0)==control_runtime['gpu']}
write_json_atomic(run_dir/'config.json',config);write_json_atomic(run_dir/'runtime.json',runtime)
restore_rng(checkpoint_rng)
training_incomplete=False;preflight_ready=False
print('Run:',run_dir,'| epoch:',epoch,'| pending:',pending_validation,'| lambda_pixel:',pixel_weight)
print('Cùng G/D/Adam/RNG ban đầu run16. Runtime match:',runtime['paired_environment_match'])
''').strip()+'\n'
s=n['cells'][17]['source']
s=s.replace('total=content+.001*adv','pixel=F.l1_loss(sr,hr)\n        total=content+.001*adv+pixel_weight*pixel')
s=s.replace('[content,adv,total]','[content,adv,pixel,total]')
s=s.replace('content_value,adv_value,total_value=torch.stack((content,adv,total))','content_value,adv_value,pixel_value,total_value=torch.stack((content,adv,pixel,total))')
s=s.replace('fake_for_G,content,adv,total','fake_for_G,content,adv,pixel,total')
s=s.replace("'loss_content':content_value,'loss_adv':adv_value,'loss_G':total_value,", "'loss_content':content_value,'loss_adv':adv_value,'loss_pixel':pixel_value,\n            'weighted_pixel':pixel_weight*pixel_value,'loss_G':total_value,")
calibration=dedent('''
def calibrate_pixel_weight():
    # Training-only measurement; no optimizer update, and restore RNG/BN even on error.
    import itertools
    before_rng=rng_state();buffers={k:v.detach().clone() for k,v in G.named_buffers()}
    modes={name:module.training for name,module in G.named_modules()}
    parameters=list(G.parameters());rows=[]
    assert all(p.requires_grad for p in parameters)
    try:
        G.train();VGG.eval()
        for index,batch in enumerate(itertools.islice(train_loader,CALIBRATION_BATCHES),start=1):
            lr=batch['lr'].to(DEVICE,non_blocking=True);hr=batch['hr'].to(DEVICE,non_blocking=True)
            sr=G(lr)
            with torch.no_grad():target=VGG(hr)
            content=F.mse_loss(VGG(sr),target);pixel=F.l1_loss(sr,hr)
            gc=torch.autograd.grad(content,parameters,retain_graph=True)
            gp=torch.autograd.grad(pixel,parameters)
            norms=torch.stack((torch.stack([g.detach().norm() for g in gc]).norm(),
                               torch.stack([g.detach().norm() for g in gp]).norm()))
            assert torch.isfinite(norms).all().item() and (norms>0).all().item()
            content_norm,pixel_norm=norms.cpu().tolist()
            rows.append({'batch':index,'images':len(lr),'content_grad_norm':content_norm,
                'pixel_L1_grad_norm':pixel_norm,'ratio':content_norm/pixel_norm})
            print('Training-only calibration:',rows[-1],flush=True)
            del lr,hr,sr,target,content,pixel,gc,gp,norms
        assert len(rows)==CALIBRATION_BATCHES
        assert all(p.grad is None for p in parameters)
    finally:
        with torch.no_grad():
            for k,v in G.named_buffers():v.copy_(buffers[k])
        for name,module in G.named_modules():module.training=modes[name]
        restore_rng(before_rng)
    return rows

if pixel_weight is None:
    from statistics import median
    calibration_rows=calibrate_pixel_weight()
    pixel_weight=float(median(row['ratio'] for row in calibration_rows))
    assert math.isfinite(pixel_weight) and pixel_weight>0
    config['lambda_pixel']=pixel_weight
    write_json_atomic(run_dir/'pixel_calibration.json',{'policy':config['lambda_pixel_policy'],
        'rows':calibration_rows,'lambda_pixel':pixel_weight,'optimizer_updates':0,
        'BN_and_RNG_restored':True,'validation_used':False})
    write_json_atomic(run_dir/'config.json',config)
else:
    assert (run_dir/'pixel_calibration.json').is_file(),'Resume cần báo cáo calibration cùng run.'
print('Lambda pixel cố định cho pilot:',pixel_weight)

''')
s=s.replace('# Chạy1 cặp optimizer thật',calibration+'# Chạy1 cặp optimizer thật')
n['cells'][17]['source']=s
n['cells'][15]['source']='## 7. Inference parity, đo lambda pixel trên training, preflight batch32\n\nCalibration không update weights và phục hồi BN/RNG. Preflight kiểm tra allocation Adam rồi rollback như lesson16.\n'
n['cells'][18]['source']='## 8. Pilot tối đa5epoch và đối chiếu epoch0 trước khi train\n\nValidation50ảnh mỗi epoch. Không tự nối thành training dài. Epoch0 phải khớp đối chứng trong tolerance đã ghi; không nới ngưỡng để cho qua.\n'
s=n['cells'][19]['source']
s=s.replace("['loss_D','loss_content','loss_adv']","['loss_D','loss_content','loss_pixel','loss_adv']")
check=dedent('''
def verify_control_epoch0():
    assert history and history[0]['epoch']==0
    paths=[run_dir/'control'/control_history[0]['validation_dir']/'per_image.csv',
           run_dir/history[0]['validation_dir']/'per_image.csv']
    values=[]
    for path in paths:
        with path.open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
        assert [r['image_id'] for r in rows]==val_ids
        values.append(rows)
    checks={}
    for key,atol,rtol in [('PSNR_dB',1e-3,0),('SSIM',1e-5,0),('LPIPS',1e-4,1e-3)]:
        a=np.array([float(r[key]) for r in values[0]]);b=np.array([float(r[key]) for r in values[1]])
        matched=bool(np.allclose(a,b,atol=atol,rtol=rtol))
        checks[key]={'atol':atol,'rtol':rtol,'max_abs_error':float(np.max(np.abs(a-b))),'matched':matched}
    write_json_atomic(run_dir/'control_epoch0_check.json',checks)
    assert all(r['matched'] for r in checks.values()),'Epoch0 khác đối chứng: kiểm tra môi trường/protocol trước, không nới ngưỡng.'
    if epoch==0:
        initial=torch.load(run_dir/'initial_control.pt',map_location='cpu',weights_only=True)
        now=rng_state();original=initial['rng']
        assert torch.equal(now['cpu'],original['cpu']) and now['python']==original['python'] and now['numpy']==original['numpy'],'RNG dữ liệu khác đối chứng.'
        del initial
    print('Epoch0 parity đạt trên50ảnh; pixel term là thay đổi loss của pilot.',flush=True)

''')
s=s.replace("assert preflight_ready and metrics_setup_ready",check+'assert preflight_ready and metrics_setup_ready')
s=s.replace('if pending_validation:validate_epoch()\n    while not early', 'if pending_validation:validate_epoch()\n    verify_control_epoch0()\n    while epoch<PILOT_EPOCHS and not early')
s=s.replace("print('Epoch hiện tại:'", "if epoch>=PILOT_EPOCHS:print('PILOT HOÀN TẤT: đối chiếu mục9, không tự train dài. Đây chưa phải hội tụ.')\nprint('Epoch hiện tại:'")
n['cells'][19]['source']=s
n['cells'][20]['source']='## 9. So nhánh A đã có và nhánh B ở cùng số epoch/update\n\nA dùng dữ liệu run16 đã lưu; không train lại. B là pilot thêm pixel L1. Mean metrics50ảnh, ảnh preview cố định cùng crop. Chọn VIEW_EPOCH tại đây rồi chạy lại cell này.\n'
n['cells'][21]['source']=dedent('''
VIEW_EPOCH=epoch
assert history,'Chưa có validation hoàn tất.'
common=sorted(set(r['epoch'] for r in history)&set(r['epoch'] for r in control_history))
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,key in zip(axes,['PSNR_dB','SSIM','LPIPS']):
    for data,label in [(control_history,'A: VGG+GAN (đã có)'),(history,'B: thêm pixel L1')]:
        selected=[r for r in data if r['epoch'] in common]
        ax.plot([r['epoch'] for r in selected],[r[key] for r in selected],marker='o',label=label)
    ax.axhline(control_history[0][key],ls=':',label='G800')
    ax.axhline(baseline_mean[key],ls='--',label='Bicubic')
    ax.set(xlabel='Epoch, 24updates/epoch',ylabel=key);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(run_dir/'paired_pilot_curves.png',dpi=150);plt.show()
paired=[]
for e in common:
    a=next(r for r in control_history if r['epoch']==e);b=next(r for r in history if r['epoch']==e)
    paired.append({'epoch':e,**{prefix+'_'+k:data[k] for prefix,data in [('A',a),('B',b)] for k in ['PSNR_dB','SSIM','LPIPS']}})
with (run_dir/'paired_pilot.csv').open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
print('Mỗi dòng so cùng số updates:',json.dumps(paired,indent=2))
from IPython.display import display,FileLink
for data,base,label in [(control_history,run_dir/'control','A: loss cũ'),(history,run_dir,'B: thêm pixel')]:
    selected=next(r for r in data if r['epoch']==VIEW_EPOCH)
    print(label,'epoch',VIEW_EPOCH)
    display(Image.open(base/selected['validation_dir']/'comparison.png'))
print('So cả độ chính xác, LPIPS và artifact; không tự chọn thắng chỉ từ một metric hoặc5epoch.')
''').strip()+'\n'
n['cells'][22]['source']='## 10. Xuất ZIP kết quả pilot\n\nGiữ last/best, calibration, đối chứng, config/RNG và ảnh. Resume chỉ lesson17 để hoàn tất pilot nếu phiên bị ngắt; không tự nâng giới hạn5epoch.\n'
for c in n['cells']:
    if c['cell_type']=='code':ast.parse(c['source'])
nbformat.validate(nbformat.from_dict(n))
target.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf8')
report={'notebook':str(target),'input_zip':str(archive),'input_zip_bytes':archive.stat().st_size,
    'input_zip_CRC':'PASS','control_initial_sha256':bundle['files_sha256']['initial_control.pt'],
    'pilot_epochs':5,'historical_control_epochs':[0,1,2,3,4,5],
    'syntax_schema':'PASS','notebook_cells_or_training_executed':False}
(ROOT/'outputs/code_audit/lesson17_build_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2),flush=True)
