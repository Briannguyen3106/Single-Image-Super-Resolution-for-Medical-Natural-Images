"""Prepare continuation from audited lesson19; no checkpoint mutations or training."""
import ast,copy,hashlib,json
from pathlib import Path
from textwrap import dedent
import nbformat

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'lesson_20_srgan_paired_continue_to30_kaggle_b32.ipynb'
assert not TARGET.exists(),'Preserve existing user notebook.'
parent=ROOT/'outputs/lesson_19_srgan_ablation/kaggle_srgan_ablation19_b32_20261105T034354Z_e3d97774'
configs={a:json.loads((parent/'arms'/a/'config.json').read_text()) for a in ['A','B']}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
hashes={a:{name:sha(parent/'arms'/a/name) for name in ['last.pt','best_lpips.pt','best_psnr.pt']} for a in ['A','B']}
for a in ['A','B']:
    h=json.loads((parent/'arms'/a/'history.json').read_text())
    assert h[-1]['epoch']==10 and len(h)==11 and configs[a]['pilot_epochs']==10
n=copy.deepcopy(json.loads((ROOT/'lesson_19_srgan_paired_ablation_kaggle_b32.ipynb').read_text(encoding='utf8')))
for i,c in enumerate(n['cells']):
    c['source']=''.join(c['source']);c['id']=f'l20-{i:03d}';c['metadata']={}
    if c['cell_type']=='code':c.update(execution_count=None,outputs=[])
def put(i,s):n['cells'][i]['source']=dedent(s).strip()+'\n'
put(0,r'''
# Lesson20 — Tiếp tục đối chứng A/B từ epoch10 đến mốc30

**Mục đích:** xem GAN có đem lại lợi ích thêm khi học lâu hơn, trong khi pixel anchor đã giữ được fidelity.
Pilot19: A10 và B10 đều PSNR≈27.31dB, LPIPS≈0.2675; chênh lệch A/B còn rất nhỏ.

Ta **nối tiếp last epoch10 của cả A và B**, gồm G/D, Adam, scheduler, BN, RNG, lịch sử,
best checkpoints và early stopping. A vẫn pixel+VGG; B thêm GAN0.005.
Giữ lambda_pixel54.198932140226525, lambda_VGG1, batch32/FP32 và toàn bộ recipe/data/metric.
Không đo lại lambda, không khởi tạo optimizer/D mới để học tiếp. VGG là mạng frozen/eval như trước.

**Thời lượng:** A chạy epoch11–30 rồi B chạy11–30, thêm480Gupdates/nhánh,960Gupdates tổng.
Ước tính từ run19 thực tế: khoảng2–2.5giờ trên T4 gồm setup/export, tùy I/O/môi trường.
Mốc30 là điểm đánh giá đối chứng, chưa phải kết luận hội tụ hoặc bộ tham số tối ưu.
Patience30/min_delta1e-4 vàbest/last được giữ; không reset patience khi resume.

**Input duy nhất cần thêm ngoài DIV2K:** dùng lại ZIP kết quả19 bạn vừa xuất:
`srgan_result_ablation19_kaggle_srgan_ablation19_b32_20261105T034354Z_e3d97774.zip`.
Không cần ZIP khởi tạo mới. Bật GPU và Internet. Để RESUME_PAIR=True (đã đặt sẵn).
Chạy1–7 để nạp state/preflight,8 để nối A/B,9 xem số liệu/ảnh,10 xuất ZIP mới.
Nếu gắn nhiều ZIP kết quả, chọn INPUT_STATE_PATH ở mục1 để tránh nạp nhầm run.

**Giữ đối chứng:** mỗi epoch của B phải khớp hash thứ tự ảnh/crop/flip của A tại cùng epoch.
Epoch0..10 và ảnh cũ giữ trong kết quả; biểu đồ tiếp tục đến30. A/B còn dùng cùng50ảnh internal val,
không đụng100ảnh final evaluation. Preview cố định0007/0518/0575.

Notebook chỉ chấp nhận đúng run19 đã audit hoặc kết quả lesson20 cùng thiết kế để resume.
Khi chuyển metadata19→20, model/optimizer/RNG/history được giữ nguyên; chỉ đổi định danh và
mốc thực nghiệm từ10→30, có ghi nguồn/checksums. Gói đầu vào và notebook19 không bị ghi đè.
Assistant chưa chạy các cell/training lesson20; các phép kiểm tra riêng không cập nhật optimizer weights.
''')
put(1,'''## 1. Chọn ZIP kết quả đã có

Lần đầu dùng ZIP result19 của run e3d97774; các lần sau dùng ZIP result20 để resume.
Gói này giữ metadata gốc lesson19_bundle.json và cả hai arms; notebook20 có chủ đích đọc metadata đó.
Nếu gắn nhiều gói, đặt INPUT_STATE_PATH tới đúng ZIP cần dùng.
''')
s=n['cells'][2]['source']
s=s.replace("state_zips = sorted(set(INPUT_ROOT.rglob('srgan_start_*.zip')) |\n                        set(INPUT_ROOT.rglob('srgan_result_*.zip')))","state_zips = sorted(INPUT_ROOT.rglob('srgan_result_*.zip'))")
n['cells'][2]['source']=s
put(5,'''## 3. Cấu hình tiếp nối: đích30, batch32, resume bắt buộc

Giữ nguyên loss/LR/Adam/scheduler và patience của run19. Đích30 không phải thêm30epoch:
mỗi nhánh đã có10, chỉ học thêm20. Scheduler đếm tổngupdates từ đầu, không reset ở epoch10.
SESSION_BUDGET_HOURS là ngân sách phiên; nếu tạm dừng, xuất ZIP mục10 và resume.
''')
s=n['cells'][6]['source']
s=s.replace('RESUME_PAIR=False  # Đặt True khi gắn ZIP kết quả lesson19 để chạy tiếp pilot.',
            'RESUME_PAIR=True  # Lesson20 luôn nối checkpoint đã có; giữ True.')
s=s.replace('PILOT_EPOCHS=10','PILOT_EPOCHS=30\nCONTINUE_FROM_EPOCH=10')
n['cells'][6]['source']=s
put(10,'''## 5. Nạp last của cả A/B và giữ đầy đủ trạng thái

Lần đầu đối chiếu SHA256 của6checkpoints run19, chuyển metadata vào thư mục output mới.
G/D/Adam/scheduler/RNG/BN/history không đổi trong bước này. Lần sau chỉ nhận cùng config20.
Cell này không có nhánh tạo training mới từ epoch0; thiếu last của một nhánh sẽ dừng để kiểm tra.
''')
s=n['cells'][11]['source']
s=s.replace("assert len(bundle_paths)==1,'Chọn đúng gói ablation19 hoặc ZIP kết quả lesson19.'",
            "assert len(bundle_paths)==1,'Chọn ZIP kết quả19 e3d97774 hoặc kết quả20, không dùng gói khởi tạo.'")
s=s.replace("assert BATCH_SIZE==32 and PILOT_EPOCHS==10 and ARM_ORDER==['A','B']",
            "assert BATCH_SIZE==32 and PILOT_EPOCHS==30 and CONTINUE_FROM_EPOCH==10 and ARM_ORDER==['A','B']")
start=s.index('has_results=')
end=s.index('random.seed(42);',start)
continuation='''
assert RESUME_PAIR is True,'Lesson20 chỉ resume; giữ RESUME_PAIR=True.'
assert all((BUNDLE_ROOT/'arms'/a/'last.pt').is_file() for a in ARM_ORDER),'Cần đủ last.pt của A và B.'
PARENT_PAIR_ID=__PARENT_ID__
PARENT_CONFIGS=__PARENT_CONFIGS__
PARENT_CHECKPOINT_SHA256=__PARENT_HASHES__

def expected_arm_config(name):
    cfg=dict(PARENT_CONFIGS[name])
    cfg.update(kind='srgan_ablation20_extension_v1',pilot_epochs=PILOT_EPOCHS,
        revision_scope='continue_paired19_same_recipe_epoch10_to30',
        extension_parent_pair=PARENT_PAIR_ID,extension_start_epoch=CONTINUE_FROM_EPOCH,
        extension_parent_last_sha256={a:PARENT_CHECKPOINT_SHA256[a]['last.pt'] for a in ARM_ORDER})
    return cfg

def migrate_parent_payload(saved,name,filename,source_hash):
    assert saved['kind']=='srgan_checkpoint' and saved['config']==PARENT_CONFIGS[name]
    assert source_hash==PARENT_CHECKPOINT_SHA256[name][filename],'Sai checkpoint nguồn19.'
    expected_epoch={'last.pt':10,'best_psnr.pt':0,'best_lpips.pt':10 if name=='A' else 9}[filename]
    assert saved['epoch']==expected_epoch and saved['pending_validation'] is False
    assert len(saved['history'])==expected_epoch+1
    assert saved['scheduler_G']['last_epoch']==24*expected_epoch
    assert saved['scheduler_D']['last_epoch']==(24*expected_epoch if name=='B' else 0)
    changed=dict(saved)  # Shallow metadata copy: tensor/optimizer/history/RNG objects are retained.
    changed['config']=expected_arm_config(name)
    changed['extension_migration']={'from_kind':saved['config']['kind'],'from_pair':PARENT_PAIR_ID,
        'source_file':filename,'source_sha256':source_hash,'epoch_at_migration':expected_epoch,
        'metadata_only':True}
    return changed

marker_path=BUNDLE_ROOT/'lesson20_extension.json'
expected_marker={'kind':'lesson20_extension_v1','parent_pair':PARENT_PAIR_ID,
    'start_epoch':CONTINUE_FROM_EPOCH,'target_epoch':PILOT_EPOCHS,
    'parent_checkpoint_sha256':PARENT_CHECKPOINT_SHA256}
is_parent19=not marker_path.is_file()
if is_parent19:
    for a in ARM_ORDER:
        for filename,expected in PARENT_CHECKPOINT_SHA256[a].items():
            assert sha256(BUNDLE_ROOT/'arms'/a/filename)==expected, (a,filename,'Cần đúng gói run19 đã audit.')
else:
    assert json.loads(marker_path.read_text())==expected_marker,'Không resume khác nguồn/mốc thiết kế20.'

PAIR_ID='kaggle_srgan_ablation20_b32_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
PAIR_DIR=ROOT/'outputs/lesson_20_srgan_ablation_extension'/PAIR_ID
PAIR_DIR.mkdir(parents=True,exist_ok=False)
for name in list(bundle['files_sha256'])+['lesson19_bundle.json']:
    p=PAIR_DIR/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BUNDLE_ROOT/name,p)
shutil.copytree(BUNDLE_ROOT/'arms',PAIR_DIR/'arms',dirs_exist_ok=True)
if is_parent19:
    for a in ARM_ORDER:
        for filename,expected in PARENT_CHECKPOINT_SHA256[a].items():
            original=BUNDLE_ROOT/'arms'/a/filename
            saved=torch.load(original,map_location='cpu',weights_only=True)
            changed=migrate_parent_payload(saved,a,filename,expected)
            target=PAIR_DIR/'arms'/a/filename;tmp=target.with_name(target.name+'.tmp')
            torch.save(changed,tmp);tmp.replace(target)
            del saved,changed
        write_json_atomic(PAIR_DIR/'arms'/a/'config.json',expected_arm_config(a))
write_json_atomic(PAIR_DIR/'lesson20_extension.json',expected_marker)
'''
continuation=dedent(continuation).strip()+'\n'
continuation=continuation.replace('__PARENT_ID__',repr(parent.name)).replace('__PARENT_CONFIGS__',repr(configs)).replace('__PARENT_HASHES__',repr(hashes))
s=s[:start]+continuation+s[end:]
start=s.index("base_config=dict(initial_control['config'])")
end=s.index("runtime={'torch'",start)
s=s[:start]+"base_config=expected_arm_config('A')\n"+s[end:]
s=s.replace("'training_authorization':'User executes Kaggle pilot; no automatic long training.'",
            "'training_authorization':'Continue existing A/B from10 through30 on Kaggle; no automatic extension beyond30.'")
s=s.replace("ARM=name;config=dict(base_config,arm=name,lambda_adv=(.005 if name=='B' else 0.))",'ARM=name;config=expected_arm_config(name)')
start=s.index("    else:\n        G.load_state_dict(initial_control['G']",s.index('def activate_arm'))
end=s.index('    assert 0<=epoch<=PILOT_EPOCHS',start)
s=s[:start]+"    else:\n        raise AssertionError('Thiếu last.pt cùng nhánh; không khởi tạo lại từ epoch0.')\n"+s[end:]
s=s.replace('assert 0<=epoch<=PILOT_EPOCHS','assert CONTINUE_FROM_EPOCH<=epoch<=PILOT_EPOCHS')
s=s.replace("print('Pair:',PAIR_DIR,'| Cùng source/RNG, thay duy nhất GAN giữa A/B.')",
            "print('Tiếp tục pair:',PAIR_DIR,'| Đích30, mỗi nhánh bắt đầu từ last đã lưu; không train lại0..10.')")
n['cells'][11]['source']=s
put(18,'''## 8. Tiếp tục A rồi B đến mốc30

A bắt đầu từ last10 (hoặc epoch đã lưu nếu resume20), rồi B tiếp tục tương ứng.
Mỗi epoch mới240→720Gupdates tổng/nhánh, giữ trace đối chứng. Không lặp epoch0..10.
Nếu lỗi validation, chạy lại cell8; nếu ngắt giữa training, phục hồi ZIP/last trước khi tiếp tục.
Mốc30 để đánh giá; notebook không tự train tiếp sau mốc này.
''')
put(20,'''## 9. Đối chiếu toàn lịch sử0..30

Chọn VIEW_EPOCH=30 hoặc một epoch đã có (10/20/30), VIEW_IMAGE_ID rồi chạy lại cell này.
So cùng epoch và xem ảnh/metrics; best LPIPS có thể thuộc9/10 hoặc epoch mới. BestPSNR có thể vẫn0.
''')
n['cells'][21]['source']=n['cells'][21]['source'].replace('VIEW_EPOCH=10','VIEW_EPOCH=30').replace('từ10epoch.','từmột seed/30epoch.')
put(22,'''## 10. Xuất ZIP20 và resume phiên sau

Tải ZIP ở cell dưới để giữ cả A/B, best/last, optimizer/scheduler/RNG, lịch sử và nguồn.
Phiên sau gắn ZIP result20 +DIV2K, giữ RESUME_PAIR=True rồi chạy từ1–8.
Nếu A đã xong30 và B chưa xong, A được giữ, chỉ B học các epoch còn thiếu.
ZIP gốc19 và các kết quả cũ không bị ghi đè. Không tự đổi đích30 hoặc hệ số khi resume.
''')
n['cells'][23]['source']=n['cells'][23]['source'].replace('srgan_result_ablation19_','srgan_result_ablation20_')
n['cells'][24]['source']+='''

### Phạm vi lesson20

Đây là continuation của19, cùng định nghĩa loss/VGG/architecture/optimizer/scheduler/precision,
chỉ mở mốc đánh giá đến30. Không calibration lại hay tuning lambda. Metadata mới ghi nguồn19;
weights/BN/Adam/RNG/best/history của6checkpoint cha được giữ khi chuyển metadata.
Ước lượng2–2.5giờ T4 dựa trên khoảng66.5phút train+val của19, không bảo đảm runtime.
Chưa có bằng chứng GAN thắngA hay hội tụ từpilot10; phải xem kết quả tiếp nối ở cùngupdates.
'''
n['cells'][24]['source']='## 11. Nguồn tham chiếu và các điều chỉnh của bài20\n\nBasicSR commit `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a` đã lưu kèm source/license/checksums.\n[Config Modified SRGAN](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml),\n[loss/VGG](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/losses/basic_loss.py),\n[training loop](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/models/srgan_model.py).\nĐây là code framework BasicSR; bài19 là thí nghiệm riêng của project.\n\n| Thành phần | BasicSR Modified | Bài20 |\n|---|---|---|\n| Pixel L1 mean |0.01|54.1989321402, cố định cùng A/B, đo training-only|\n| VGG conv5_4 trước ReLU, L1 mean |1|1, frozen/eval, ImageNet mean/std|\n| Vanilla GAN G |0.005|A=0 và không Dforward; B=0.005|\n| D loss |BCE real + fake|A không dùng; B cùng định nghĩa|\n| Adam G/D |1e-4, betas0.9/0.99|Cùng cấu hình; D chỉ học ở B|\n| G/D |MSRResNet noBN / D128|Giữ G BN/PReLU/Conv9 best792 / D96|\n| EMA |0.999|Không EMA; metric trực tiếp G|\n| Batch/patch |16/HR128|32/HR96 như project|\n| Scheduler |MultiStep50k/100k/200k/300k updates, gamma0.5|Giữ mốc,240updates/nhánh chưa giảmLR|\n| Thời lượng |400k updates|Tiếp tục10→30epoch/nhánh, đánh giá tại30|\n| Validation |Set14 RGB crop4|FullRGB clampSR,50ảnh internal, như project|\n\nBộ hệ số54.2/1/0.005 **không phải bộ tham số công bố**, không phải lambda tối ưu được chứng minh.\nCalibration torch2.9/RTX2050 mất khoảng22giây,3batch training32, không optimizer update,\nphục hồi weights/BN/RNG. Báo cáo pixel_calibration.json giữ từng ID/crop/norm và điều kiện đo.\nKhác môi trường Kaggle không bảo đảm bitwise weights; cùng trace dữ liệu giúp đối chứng A/B.\nMỗi nhánh dùng cùng G/D/RNG checkpoint0 thật, không nối weights71/101. Một seed/mốc30epoch\nchưa đủ kết luận chất lượng cuối hoặc A/B luôn tốt hơn trên mọi loại ảnh.\n\n\n### Phạm vi lesson20\n\nĐây là continuation của19, cùng định nghĩa loss/VGG/architecture/optimizer/scheduler/precision,\nchỉ mở mốc đánh giá đến30. Không calibration lại hay tuning lambda. Metadata mới ghi nguồn19;\nweights/BN/Adam/RNG/best/history của6checkpoint cha được giữ khi chuyển metadata.\nƯớc lượng2–2.5giờ T4 dựa trên khoảng66.5phút train+val của19, không bảo đảm runtime.\nChưa có bằng chứng GAN thắngA hay hội tụ từpilot10; phải xem kết quả tiếp nối ở cùngupdates.\n'
n['cells'][18]['source']='## 8. Tiếp tục A rồi B đến mốc30\n\nA bắt đầu từ last10 (hoặc epoch đã lưu nếu resume20), rồi B tiếp tục tương ứng.\nCác epoch mới đưa tổng Gupdates từ240→720 mỗi nhánh, giữ trace đối chứng. Không lặp epoch0..10.\nNếu lỗi validation, chạy lại cell8; nếu ngắt giữa training, phục hồi ZIP/last trước khi tiếp tục.\nMốc30 để đánh giá; notebook không tự train tiếp sau mốc này.\n'
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code':ast.parse(c['source'],filename=f'lesson20-cell{i}')
nbformat.validate(nbformat.from_dict(n))
TARGET.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf8')
provenance={'notebook':str(TARGET),'parent_run':str(parent),'target_epoch':30,'start_epoch':10,
            'parent_configs':configs,'parent_checkpoint_sha256':hashes,
            'input_zip':r'F:\Downloads\srgan_result_ablation19_kaggle_srgan_ablation19_b32_20261105T034354Z_e3d97774.zip',
            'training_executed':False}
(ROOT/'outputs/code_audit/lesson20_parent_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
print('Created',TARGET,'Uses existing result19 ZIP; no new input archive or training.',flush=True)
