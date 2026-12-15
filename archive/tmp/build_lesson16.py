import ast,copy,json
from pathlib import Path
from textwrap import dedent
import nbformat
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'lesson_14_srgan_kaggle_batch32.ipynb'
n=copy.deepcopy(json.loads(src.read_text(encoding='utf-8')))
reference='https://github.com/XPixelGroup/BasicSR/blob/651835a1b9d38dbbdaf45750f56906be2364f01a/basicsr/models/srgan_model.py'
new_pair=dedent('''
def train_pair(lr,hr):
    # Training-loop semantics adapted from BasicSR v1.4.2 SRGANModel.
    # Keep existing architecture/loss/Adam settings as a controlled mode-policy fix.
    # G/D stay train throughout; only D parameters are frozen in the G phase.
    G.train();D.train();VGG.eval()
    optimizer_G.zero_grad(set_to_none=True)
    optimizer_D.zero_grad(set_to_none=True)
    D.requires_grad_(False)
    try:
        sr=G(lr)  # Single G forward, shared with D after detach.
        features_sr=VGG(sr)
        with torch.no_grad():features_hr=VGG(hr)
        content=F.mse_loss(features_sr,features_hr)
        fake_for_G=D(sr)
        adv=bce(fake_for_G,torch.ones_like(fake_for_G))
        total=content+.001*adv
        assert all(torch.isfinite(v).item() for v in [content,adv,total])
        total.backward();gn=grad_norm_finite(G)
        assert all(p.grad is None for p in D.parameters())
        assert all(p.grad is None for p in VGG.parameters())
        optimizer_G.step()
        content_value,adv_value,total_value=content.item(),adv.item(),total.item()
        optimizer_G.zero_grad(set_to_none=True)
        del features_sr,features_hr,fake_for_G,content,adv,total
        # Use the same generated SR values, detached, as the reference does.
        D.requires_grad_(True)
        optimizer_D.zero_grad(set_to_none=True)
        real=D(hr)
        loss_real=bce(real,torch.ones_like(real))
        assert torch.isfinite(loss_real)
        (.5*loss_real).backward()
        fake=D(sr.detach())
        loss_fake=bce(fake,torch.zeros_like(fake))
        assert torch.isfinite(loss_fake)
        (.5*loss_fake).backward()
        dn=grad_norm_finite(D)
        assert all(p.grad is None for p in G.parameters())
        optimizer_D.step()
        result={'loss_D':.5*(loss_real.item()+loss_fake.item()),
            'loss_D_real':loss_real.item(),'loss_D_fake':loss_fake.item(),
            'loss_content':content_value,'loss_adv':adv_value,'loss_G':total_value,
            'D_grad_norm':dn,'G_grad_norm':gn,
            'D_train_real_probability':real.detach().sigmoid().mean().item(),
            'D_train_fake_probability':fake.detach().sigmoid().mean().item()}
    finally:
        D.requires_grad_(True)
        optimizer_G.zero_grad(set_to_none=True);optimizer_D.zero_grad(set_to_none=True)
    return result
''').strip()
for i,c in enumerate(n['cells']):
    c['source']=''.join(c['source']);c['id']=f'l16-{i:03}'
    c['metadata']={}
    if c['cell_type']=='code':c.update(execution_count=None,outputs=[])
    c['source']=c['source'].replace('D→G','G→D')
    if c['cell_type']=='code':
        s=c['source'];lines=s.splitlines()
        for node in ast.parse(s).body:
            if isinstance(node,ast.FunctionDef) and node.name=='train_pair':
                lines[node.lineno-1:node.end_lineno]=new_pair.splitlines()
                s='\n'.join(lines)+'\n';break
        s=s.replace("'kind':'srgan_v1'","'kind':'srgan_bn_consistent_v2'")
        s=s.replace("'bn_policy':'D:G.eval,D.train;G:G.train,D.eval;VGG.eval',", "'bn_policy':'G.train,D.train in both phases;freeze D parameters for G;VGG.eval',\n    'update_order':'G_then_D_shared_SR',\n    'reference':"+repr(reference)+",\n    'revision_scope':'mode_policy_and_loop_order_only',")
        s=s.replace(".get('kind')=='srgan_v1'", ".get('kind','').startswith('srgan_')")
        s=s.replace("'outputs/lesson_14_srgan'", "'outputs/lesson_16_srgan_bnfix'")
        s=s.replace("'kaggle_srgan_b32_'", "'kaggle_srgan_bnfix_b32_'")
        c['source']=s
n['cells'][0]['source']=dedent('''
# Lesson16 — SRGAN batch32: sửa tính nhất quán train/eval

G/D cùng train mode trong toàn batch; VGG eval/frozen. Học **G trước, D sau**, dùng
cùng một SR forward, detach khi họcD, theo vòng tối ưu BasicSR v1.4.2.
Nguồn: [SRGANModel tại commit651835a](https://github.com/XPixelGroup/BasicSR/blob/651835a1b9d38dbbdaf45750f56906be2364f01a/basicsr/models/srgan_model.py).

Đây là **bản sửa kiểm chứng riêng mode/loop**, không phải tái hiện trọn config Modified SRGAN:
giữ kiến trúc G có BN/PReLU đã train, D96, VGG54 postReLU MSE meanBCHW+0.001BCE,
lr1e-4/betas0.9,0.999 và D loss trung bình0.5 như bài14 để hạn chế thay nhiều yếu tố cùng lúc.
Không đổi sang MSRResNet khôngBN, không thêm pixelL1/EMA/scheduler hoặc đổi loss ở lượt này.

Giữ batch32,750/50,24cặp/epoch, batch cuối14. Early stopping mean LPIPS, patience30,
min_delta1e-4 như đã chốt; không giới hạn10/100epoch. SourceG vẫn **SRResNet last800**.
Lượt mới phải bắt đầu từ G nguồn đó và D/Adam mới, **không resume checkpoint lỗi epoch63**.
Nếu resume chỉ dùng last.pt của chính revision16/config tương ứng.

**Freeze parameters khác eval:** lượtG giữ nguyên parametersD nhưng BN buffersD vẫn
cập nhật vì D.train. Không dùng lại tiêu chí cũ "toàn stateD bất biến" khi kiểm tra freeze.
Validation G.eval, không cập nhật weights. Có best_lpips/best_psnr/last và epoch0 baseline.

Kaggle: dùng lại ZIP srgan_start_srresnet_last800_batch32.zip và dataset DIV2K, GPU/Internet.
Chạy1–7 setup/preflight rồi8 để train. Mục5 nạp lại model/optimizer, không chạy khi đang học.
Mục10 xuất ZIP để giữ trạng thái và resume. Ngân sách phiên10h là tạm dừng, không phải early stop.

Assistant chỉ chạy chẩn đoán và test không cập nhật weights trước khi giao bản này;
chưa có kết quả train thật của revision16. Sửa mode không bảo đảm tự giải quyết toàn bộ
tradeoff mất fidelity do mục tiêuVGG; cần xem curves và ảnh epoch đầu trước khi kết luận.
''').strip()+'\n'
# Replace mode explanation in section5, keeping setup/resume machinery intact.
for c in n['cells']:
    if c['cell_type']=='markdown' and c['source'].startswith('## 5.'):
        c['source']='''## 5. Khởi tạo / resume đúng revision16

Fresh: G last800 + D/Adam mới. Không resume last.pt của bài14/run63 vì config khác.
Resume revision16 giữ epoch, optimizer/RNG, pending validation và patience.
G/D train trong cả hai pha tối ưu; khóa parametersD khi họcG, không chuyển D.eval.
'''
for c in n['cells']:
    if c['cell_type']=='code':ast.parse(c['source'])
nbformat.validate(nbformat.from_dict(n))
target=ROOT/'lesson_16_srgan_kaggle_batch32_bnfix.ipynb'
assert not target.exists()
target.write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8')
print('Created',target,'syntax/schema PASS; no notebook cells executed.')
