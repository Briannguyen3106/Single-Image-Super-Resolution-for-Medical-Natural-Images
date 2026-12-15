import ast
import json
from pathlib import Path
from textwrap import dedent
import nbformat

ROOT = Path(__file__).resolve().parents[1]
source = json.loads((ROOT/'lesson_11_srgan_loss_gradient_check.ipynb').read_text(encoding='utf-8'))
cells=[]
def add(kind,text):
    c={'cell_type':kind,'metadata':{},'source':dedent(text).strip()+'\n','id':f'l12-{len(cells):03}'}
    if kind=='code': c.update(execution_count=None,outputs=[])
    cells.append(c)
def old(i): return ''.join(source['cells'][i]['source'])

add('markdown','''
# Lesson 12 — Một lượt cập nhật thật D → G

**Mục tiêu:** cùng một patch training, cập nhật D đúng một lần, rồi cập nhật G
đúng một lần qua **D vừa cập nhật**. Xác nhận đúng mạng đổi trọng số.

Bạn tự chạy mục1–6. Nên dùng kernel mới để giải phóng graph/model của lesson11.
Notebook này nạp G từ last.pt batch32/epoch800, khởi tạo D và hai Adam mới;
không dùng optimizer SRResNet. Không sửa notebook11 hoặc checkpoint nguồn.

Batch kiểm tra1, không phải đổi batch32 của lượt SRResNet. Chưa phải training nhiều ảnh.
Không dùng final evaluation. Mục2 là **khởi tạo lại**, tạo thư mục kết quả mới mỗi lần chạy.
Mục5/6 có chặn chạy lặp: lỗi sau khi bắt đầu một bước thì khởi tạo lại từ mục2,
chạy lại3–6 để có lượt kiểm tra sạch; không retry mù một optimizer step.
''')
add('markdown','## 1. Import, đường dẫn và kiến trúc giữ nguyên từ lesson11')
add('code',old(1))
add('code',old(3))
add('code',old(6).replace("VGG = VGG54().to(DEVICE).eval()",'# VGG được tạo ở mục2 để mỗi lần khởi tạo có trạng thái rõ ràng.\n# Định nghĩa class ở đây; chưa tạo model.')
    .replace('assert not any(p.requires_grad for p in VGG.parameters())','')
    .replace('assert isinstance(VGG.features[-1], nn.ReLU)','')
    .replace('bce = nn.BCEWithLogitsLoss()',''))
add('markdown','''
## 2. Khởi tạo G/D/VGG và hai optimizer mới

Adam G và Adam D: lr1e-4, betas(0.9,0.999), fp32. Đây là cấu hình kiểm tra một lượt,
chưa chọn lịch training dài. Content MSE mean BCHW; lambda_adv1e-3 như lesson11.

Lượt D: G.eval + no_grad tạo SR; D.train học thật/giả, BN của D được cập nhật.
Lượt G: G.train; D.eval và đóng băng parameters để cả BN của D giữ nguyên.
VGG.eval, đóng băng luôn. eval không tự tắt gradient.

Đây là lựa chọn chế độ BN được ghi rõ cho bài thực hành này, không mặc định mọi
implementation SRGAN dùng cùng chính sách. Các kiểm tra phân biệt parameters và buffers.
''')
add('code',old(4)+'''

assert checkpoint_sha256 == '29c9407bf777a601bfc89507e6f3a69593f7a46aae48c535f0359b21817389f3', (
    'Checkpoint nguồn đã đổi so với lesson11; kiểm tra lại trước khi tiếp tục.')
VGG = VGG54().to(DEVICE).eval()
VGG.requires_grad_(False)
bce = nn.BCEWithLogitsLoss()
optimizer_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.9,0.999))
optimizer_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.9,0.999))
run_dir = ROOT/'outputs/lesson_12_srgan_one_update'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
run_dir.mkdir(parents=True,exist_ok=False)
pair_status = 'needs_data'
d_updates = g_updates = 0
report = {}
print('Lượt mới:',run_dir)
print('Adam G/D mới; chưa cập nhật. Chạy tiếp mục3→4→5→6.')
''')
add('markdown','''
## 3. Cùng một cặp patch training và công cụ kiểm tra

Giữ center crop LR24/HR96 ảnh0001 như lesson11. Snapshot CPU dùng để đối chiếu
chính xác weights và BN buffers, không nạp lại vào mạng trong bước cập nhật.
''')
data_code=old(8).split('def snapshot(module):')[0]
add('code',data_code+'''

def state_snapshot(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}

def state_delta(module, before):
    params = set(dict(module.named_parameters()))
    changes = {'changed_parameters':0,'changed_buffers':0,'max_abs_parameter_change':0.0}
    for name,value in module.state_dict().items():
        now = value.detach().cpu()
        assert torch.isfinite(now).all(), f'Nonfinite state: {name}'
        if not torch.equal(now,before[name]):
            key = 'changed_parameters' if name in params else 'changed_buffers'
            changes[key] += 1
            if name in params:
                changes['max_abs_parameter_change'] = max(
                    changes['max_abs_parameter_change'],float((now-before[name]).abs().max()))
    return changes

def unchanged(module,before):
    delta=state_delta(module,before)
    assert delta['changed_parameters']==delta['changed_buffers']==0, delta
    return delta

def finite_grad_norm(module):
    total=0.0
    for p in module.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), 'Gradient NaN/Inf; không step.'
            total += float(p.grad.detach().double().square().sum())
    norm=math.sqrt(total)
    assert norm>0 and math.isfinite(norm), norm
    return norm

def no_grads(module):
    return all(p.grad is None for p in module.parameters())

def to_cpu(value):
    if torch.is_tensor(value): return value.detach().cpu()
    if isinstance(value,dict): return {k:to_cpu(v) for k,v in value.items()}
    if isinstance(value,list): return [to_cpu(v) for v in value]
    if isinstance(value,tuple): return tuple(to_cpu(v) for v in value)
    return value

def save_state(filename,phase):
    payload={'phase':phase,'d_updates':d_updates,'g_updates':g_updates,
        'source_checkpoint':str(CHECKPOINT),'source_sha256':checkpoint_sha256,
        'source_config':source_config,'source_epoch':800,
        'G':G.state_dict(),'D':D.state_dict(),
        'optimizer_G':optimizer_G.state_dict(),'optimizer_D':optimizer_D.state_dict(),
        'config':{'lr_G':1e-4,'lr_D':1e-4,'betas':[.9,.999],
          'lambda_adv':LAMBDA_ADV,'batch_probe':1,'seed':42,
          'content_reduction':'mean_BCHW','raw_sr_loss':True,
          'vgg':'VGG19_IMAGENET1K_V1_features[:36]',
          'bn_policy':'D step: G.eval/D.train; G step: G.train/D.eval; VGG.eval'},
        'image_id':image_id,'crop_xy':[x,y],
        'manifest_sha256':hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        'rng_cpu':torch.get_rng_state(),
        'rng_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'torch_version':str(torch.__version__),'report':report}
    destination=run_dir/filename
    temporary=run_dir/(filename+'.tmp')
    torch.save(to_cpu(payload),temporary)
    temporary.replace(destination)
    return destination

print('Dữ liệu sẵn sàng; chạy mục4 để chụp trạng thái ban đầu.')
''')
add('markdown','''
## 4. Lưu điểm đầu riêng của bài kiểm tra

initial.pt chứa G/D và hai optimizer chưa step. after_pair.pt sẽ chứa trạng thái sau
đúng một cặp D→G. Đây là checkpoint bài kiểm tra; notebook này chưa có chức năng resume
training dài. Không lưu đè last.pt SRResNet. Không cần lưu lại VGG vì nó cố định;
checkpoint ghi rõ định danh pretrained.
''')
add('code','''
assert pair_status=='needs_data', 'Đã khởi động lượt này; không ghi lại điểm đầu. Khởi tạo mục2 để tạo lượt mới.'
before_G=state_snapshot(G)
before_D=state_snapshot(D)
before_VGG=state_snapshot(VGG)
save_state('initial.pt','before_D')
pair_status='ready_D'
print('Đã lưu initial.pt. Sẵn sàng cập nhật D một lần.')
''')
add('markdown','''
## 5. Cập nhật D đúng một lần

G giữ weights/BN; D nhận HR nhãn1 và SR nhãn0. SR được tạo không graph và detach
để nhấn mạnh đường ngắt về G. Kiểm tra gradient trước khi Adam D step.
Sau step, D parameters phải đổi; toàn bộ state của G/VGG phải giữ nguyên.
''')
add('code','''
assert pair_status=='ready_D', f'Trạng thái {pair_status}; không chạy D lặp. Xem hướng dẫn đầu notebook.'
pair_status='D_in_progress'
try:
    G.eval(); D.train(); D.requires_grad_(True); VGG.eval()
    optimizer_G.zero_grad(set_to_none=True)
    optimizer_D.zero_grad(set_to_none=True)
    with torch.no_grad():
        sr_for_D=G(lr)
    logits_real=D(hr)
    logits_fake=D(sr_for_D.detach())
    loss_D=.5*(bce(logits_real,torch.ones_like(logits_real))+
                bce(logits_fake,torch.zeros_like(logits_fake)))
    assert torch.isfinite(loss_D)
    loss_D.backward()
    norm_D=finite_grad_norm(D)
    assert no_grads(G) and no_grads(VGG)
    optimizer_D.step()
    d_updates+=1
    delta_D=state_delta(D,before_D)
    assert delta_D['changed_parameters']>0
    unchanged(G,before_G); unchanged(VGG,before_VGG)
    report['D_step']={'loss_D':loss_D.item(),'gradient_norm':norm_D,
        'D_change':delta_D,'G_state_unchanged':True,'VGG_state_unchanged':True,
        'D_train':D.training,'G_train':G.training,'d_updates':d_updates}
    after_D=state_snapshot(D)
    optimizer_D.zero_grad(set_to_none=True)
    pair_status='ready_G'
    print(json.dumps(report['D_step'],indent=2))
    print('PASS bước D: D đổi parameters; G/VGG không đổi. Chạy mục6, không chạy lại mục5.')
finally:
    if pair_status=='D_in_progress':
        pair_status='interrupted_D_reinitialize'
''')
add('markdown','''
## 6. Cập nhật G đúng một lần qua D mới

Tính SR mới với graph; tính lại D(SR) sau khi Adam D đã step. Không dùng lại logits
của mục5. D.eval và requires_grad=False nhưng không no_grad quanh D(SR).
Chỉ nhánh HR của VGG dùng no_grad. G.train được phép đổi cả weights lẫn BN buffers.

PASS chỉ xác nhận đúng cơ chế cập nhật, chưa chứng minh ảnh tốt hơn hoặc GAN ổn định.
Không so loss D train-mode với D eval-mode để kết luận tiến bộ.
''')
add('code','''
assert pair_status=='ready_G', f'Trạng thái {pair_status}; cần bước D thành công đúng một lần.'
pair_status='G_in_progress'
try:
    G.train(); D.eval(); D.requires_grad_(False); VGG.eval()
    optimizer_G.zero_grad(set_to_none=True)
    optimizer_D.zero_grad(set_to_none=True)
    sr_for_G=G(lr)
    features_sr=VGG(sr_for_G)
    with torch.no_grad():
        features_hr=VGG(hr)
    loss_content=F.mse_loss(features_sr,features_hr)
    logits_for_G=D(sr_for_G)
    loss_adv=bce(logits_for_G,torch.ones_like(logits_for_G))
    loss_G=loss_content+LAMBDA_ADV*loss_adv
    assert all(torch.isfinite(v).item() for v in [loss_content,loss_adv,loss_G])
    loss_G.backward()
    norm_G=finite_grad_norm(G)
    assert no_grads(D) and no_grads(VGG)
    optimizer_G.step()
    g_updates+=1
    delta_G=state_delta(G,before_G)
    assert delta_G['changed_parameters']>0
    unchanged(D,after_D); unchanged(VGG,before_VGG)
    assert d_updates==g_updates==1
    report['G_step']={'loss_content':loss_content.item(),'loss_adv':loss_adv.item(),
        'loss_G':loss_G.item(),'gradient_norm':norm_G,'G_change':delta_G,
        'D_state_unchanged_since_D_step':True,'VGG_state_unchanged':True,
        'G_train':G.training,'D_train':D.training,'g_updates':g_updates}
    report.update({'image_id':image_id,'source_sha256':checkpoint_sha256,
        'source_epoch':800,'source_batch':32,'probe_batch':1,
        'lambda_adv':LAMBDA_ADV,'device':str(DEVICE),
        'd_updates':d_updates,'g_updates':g_updates,'checks_passed':True})
    # Kiểm tra nguồn vẫn nguyên nội dung sau cả cặp cập nhật.
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==checkpoint_sha256
    report['source_checkpoint_unchanged']=True
    optimizer_G.zero_grad(set_to_none=True)
    D.requires_grad_(True)
    final_checkpoint=save_state('after_pair.pt','after_G_pair_complete')
    (run_dir/'update_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    pair_status='complete'
    print(json.dumps(report,indent=2))
    print('PASS: đúng một D step và một G step. Kết quả:',run_dir)
    print('Checkpoint:',final_checkpoint)
finally:
    D.requires_grad_(True)
    optimizer_G.zero_grad(set_to_none=True)
    optimizer_D.zero_grad(set_to_none=True)
    if pair_status=='G_in_progress':
        pair_status='interrupted_G_reinitialize'
''')
add('markdown','''
## Gửi kết quả

Gửi output mục5–6, đặc biệt changed_parameters/changed_buffers và số update1/1.
Buffers BN của mạng đang train có thể đổi, đó là hành vi dự kiến.
Nếu lỗi/OOM, gửi traceback; chưa tiếp tục training dài.

Khi kiểm tra này đạt, bước tiếp mới là Dataset/DataLoader, nhiều batch,
validation và checkpoint/resume cho training SRGAN. Không chạy lại mục5/6 để tự tăng số bước.
''')
nb={'cells':cells,'metadata':source['metadata'],'nbformat':4,'nbformat_minor':5}
for c in cells:
    if c['cell_type']=='code': ast.parse(c['source'])
nbformat.validate(nbformat.from_dict(nb))
# Đối chiếu các class G/D/VGG theo AST, không import torch hay thực thi cell.
def class_asts(notebook):
    return {n.name:ast.dump(n,include_attributes=False) for c in notebook['cells']
        if c['cell_type']=='code' for n in ast.parse(''.join(c['source'])).body if isinstance(n,ast.ClassDef)}
assert class_asts(source)==class_asts(nb)
path=ROOT/'lesson_12_srgan_one_update.ipynb'
assert not path.exists()
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('PASS syntax/schema/class AST. Created',path,'cells',len(cells),'No cells executed.')
