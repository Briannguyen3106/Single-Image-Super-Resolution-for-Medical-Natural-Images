import ast,json
from pathlib import Path
from textwrap import dedent
import nbformat

ROOT=Path(__file__).resolve().parents[1]
old=json.loads((ROOT/'lesson_12_srgan_one_update.ipynb').read_text(encoding='utf-8'))
n09=json.loads((ROOT/'lesson_09_srresnet_kaggle_batch32.ipynb').read_text(encoding='utf-8'))
def src(i):return ''.join(old['cells'][i]['source'])
def class_source(name,nb):
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        s=''.join(c['source']);lines=s.splitlines()
        for node in ast.parse(s).body:
            if isinstance(node,ast.ClassDef) and node.name==name:
                return '\n'.join(lines[node.lineno-1:node.end_lineno])
    raise KeyError(name)
cells=[]
def add(kind,s):
    c={'id':f'l13-{len(cells):03}','cell_type':kind,'metadata':{},'source':dedent(s).strip()+'\n'}
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)

add('markdown','''
# Lesson 13 — Kiểm tra SRGAN qua 8 batch từ nhiều ảnh

Mục tiêu: xem vòng D→G có chạy qua nhiều paired crops, gradient có hữu hạn,
đúng mạng được cập nhật và checkpoint có được lưu ở ranh giới cặp cập nhật.
**8 batch ×2 ảnh =16 ảnh training**, chưa phải một epoch hoặc bằng chứng GAN ổn định.

Bạn tự chạy mục1–6 trong kernel mới. G bắt đầu lại từ SRResNet batch32/epoch800 đã chọn;
D và optimizer mới để lượt kiểm tra có điểm đầu rõ ràng. Không nối bước thử riêng lesson12.
Kiến trúc, loss, lr/BN policy giữ như lesson12; không tuning hoặc dùng100 ảnh final.

Mục2 khởi tạo lại model/optimizer và tạo run mới. Mục5 chỉ chạy một lần.
Nếu ngắt/lỗi giữa một cặp D/G, last.pt chỉ chứa cặp hoàn tất trước đó; không retry cell5
trên trạng thái đang dở. Bài ngắn này chưa cung cấp resume giữa lượt; gửi traceback nếu lỗi.
''')
add('markdown','## 1. Import và các class giữ nguyên')
add('code',src(2)+'''

import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
BATCH_SIZE = 2
NUM_BATCHES = 8
SEED = 42
''')
add('code',src(3)+'\n\n'+class_source('DIV2KPatchDataset',n09))
add('code',src(4))
add('markdown','''
## 2. Khởi tạo riêng cho lượt kiểm tra

G từ cùng last.pt/SHA256 của lesson11–12. Adam G/D lr1e-4, betas(0.9,0.999), fp32,
lambda_adv0.001. Batch2 chỉ là kích thước lượt thử SRGAN, không đổi lượt SRResNet batch32.

Mỗi batch: G.eval/no_grad → D.train và AdamD.step; sau đó G.train → D.eval/frozen
và AdamG.step. VGG luôn eval/frozen. Trong lượt G không no_grad nhánh SR qua D/VGG.
''')
add('code',src(6).split('run_dir =')[0]+'''
run_dir=ROOT/'outputs/lesson_13_srgan_few_batches'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
run_dir.mkdir(parents=True,exist_ok=False)
status='initialized'
history=[]
print('Run mới:',run_dir)
''')
add('markdown','''
## 3. Chọn16 ảnh từ training split, paired crop/flip như lesson09

Chọn ngẫu nhiên16 ID không lặp, seed42; thứ tự chọn được lưu. Dataset crop LR24/HR96
ngẫu nhiên và lật đồng bộ; num_workers0. Mỗi ảnh chỉ xuất hiện một lần trong lượt này.
Không đưa ảnh validation/final vào loader. Cùng lr/hr được dùng cho cả D và G của một batch.
''')
add('code','''
assert status=='initialized', 'Khởi tạo mục2 để tạo lượt mới.'
split=json.loads(MANIFEST.read_text(encoding='utf-8'))
train_ids=split['train_ids']
assert len(train_ids)==750 and len(set(train_ids))==750
selection_generator=torch.Generator().manual_seed(SEED)
order=torch.randperm(len(train_ids),generator=selection_generator)[:NUM_BATCHES*BATCH_SIZE].tolist()
selected_ids=[train_ids[i] for i in order]
assert len(selected_ids)==NUM_BATCHES*BATCH_SIZE and len(set(selected_ids))==len(selected_ids)
assert not set(selected_ids)&set(split.get('val_ids',[]))
dataset=DIV2KPatchDataset(selected_ids,
    DATA_ROOT/'DIV2K_train_HR',DATA_ROOT/'DIV2K_train_LR_bicubic/X4',
    lr_patch=24,scale=4,training=True,augment=True)
loader_generator=torch.Generator().manual_seed(SEED+1)
loader=DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=False,num_workers=0,
                  generator=loader_generator,drop_last=False)
assert len(loader)==NUM_BATCHES
config={'seed':SEED,'batch_size':BATCH_SIZE,'num_batches':NUM_BATCHES,
    'selected_train_ids':selected_ids,'source_checkpoint':str(CHECKPOINT),
    'source_sha256':checkpoint_sha256,'source_epoch':800,'source_batch':32,
    'manifest_sha256':hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
    'lr_G':1e-4,'lr_D':1e-4,'betas':[.9,.999],'lambda_adv':LAMBDA_ADV,
    'loss_reduction':'content mean BCHW; BCE mean batch',
    'raw_sr_loss':True,'vgg':'VGG19_IMAGENET1K_V1_features[:36]',
    'bn_policy':'D step: G.eval/D.train; G step: G.train/D.eval; VGG.eval',
    'device':str(DEVICE),'torch_version':str(torch.__version__)}
(run_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
status='data_ready'
print('Ảnh theo thứ tự:',selected_ids)
print('Batches:',len(loader),'| Batch:',BATCH_SIZE)
''')
add('markdown','''
## 4. Công cụ kiểm tra, checkpoint và patch quan sát cố định

initial.pt lưu điểm đầu; last.pt ghi đè trong run riêng sau mỗi cặp D→G hoàn tất.
Checkpoint chứa G/D, optimizer, config, history và RNG, ghi tệp tạm rồi thay thế.
Không có best.pt vì chưa validation/chọn checkpoint. Nếu history.json lệch do lỗi ghi,
history bên trong last.pt là trạng thái đã lưu cùng model.

Ảnh0001 center patch training chỉ để so trước/sau trên đúng một đầu vào cố định;
không dùng hình này để kết luận generalization. Việc clamp chỉ dành cho hiển thị.
''')
helpers=src(8).split('def state_snapshot(module):')[1].split('def save_state(')[0]
add('code','def state_snapshot(module):'+helpers+'''

def atomic_json(path,value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)

def save_checkpoint(name,records,phase):
    destination=run_dir/name
    temporary=destination.with_name(destination.name+'.tmp')
    payload={'phase':phase,'completed_pairs':len(records),
        'G':G.state_dict(),'D':D.state_dict(),
        'optimizer_G':optimizer_G.state_dict(),'optimizer_D':optimizer_D.state_dict(),
        'config':config,'history':records,
        'rng_cpu':torch.get_rng_state(),
        'rng_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'loader_generator':loader_generator.get_state()}
    torch.save(to_cpu(payload),temporary)
    temporary.replace(destination)

assert status=='data_ready', 'Không tạo lại initial sau khi đã bắt đầu; khởi tạo run mới ở mục2.'
probe_id=train_ids[0]
fixed_dataset=DIV2KPatchDataset([probe_id],DATA_ROOT/'DIV2K_train_HR',
    DATA_ROOT/'DIV2K_train_LR_bicubic/X4',training=False,augment=False)
fixed=fixed_dataset[0]
probe_lr=fixed['lr'][None].to(DEVICE)
probe_hr=fixed['hr'][None].cpu()
G.eval()
with torch.inference_mode():
    probe_before=G(probe_lr).clamp(0,1).cpu()
vgg_before=state_snapshot(VGG)
save_checkpoint('initial.pt',[],'initial')
status='ready'
print('Đã lưu initial.pt; patch quan sát:',probe_id,'| Chưa train.')
''')
add('markdown','''
## 5. Chạy8 cặp D→G

Mỗi dòng là một batch khác, nên loss dao động không chứng minh overfit hay hội tụ.
Log D_real/D_fake là điểm sigmoid **D.train trước D step**; không so trực tiếp với D.eval
của lượt G. Mỗi bước kiểm tra gradient finite/nonzero và đúng mạng đổi/giữ state.
Nếu có lỗi, dừng để xem traceback; không tự bỏ batch hoặc đổi hyperparameter.
''')
add('code','''
assert status=='ready', f'Trạng thái {status}; cell này chỉ chạy một lần mỗi run.'
status='running'
try:
    for batch_index,batch_data in enumerate(loader,start=1):
        lr=batch_data['lr'].to(DEVICE)
        hr=batch_data['hr'].to(DEVICE)
        assert tuple(lr.shape)==(BATCH_SIZE,3,24,24)
        assert tuple(hr.shape)==(BATCH_SIZE,3,96,96)
        before_G=state_snapshot(G)
        before_D=state_snapshot(D)
        # 1) Học D. G/BN giữ nguyên.
        G.eval(); D.train(); D.requires_grad_(True); VGG.eval()
        optimizer_G.zero_grad(set_to_none=True)
        optimizer_D.zero_grad(set_to_none=True)
        with torch.no_grad():
            sr_D=G(lr)
        real_logits=D(hr)
        fake_logits=D(sr_D.detach())
        loss_D=.5*(bce(real_logits,torch.ones_like(real_logits))+
                    bce(fake_logits,torch.zeros_like(fake_logits)))
        assert torch.isfinite(loss_D)
        loss_D.backward()
        norm_D=finite_grad_norm(D)
        assert no_grads(G) and no_grads(VGG)
        optimizer_D.step()
        change_D=state_delta(D,before_D)
        assert change_D['changed_parameters']>0
        unchanged(G,before_G)
        after_D=state_snapshot(D)
        score_real=real_logits.detach().sigmoid().mean().item()
        score_fake=fake_logits.detach().sigmoid().mean().item()
        # 2) Học G qua D vừa cập nhật. Tính graph/logits mới.
        optimizer_D.zero_grad(set_to_none=True)
        optimizer_G.zero_grad(set_to_none=True)
        G.train(); D.eval(); D.requires_grad_(False)
        sr_G=G(lr)
        features_sr=VGG(sr_G)
        with torch.no_grad():
            features_hr=VGG(hr)
        loss_content=F.mse_loss(features_sr,features_hr)
        new_logits=D(sr_G)
        loss_adv=bce(new_logits,torch.ones_like(new_logits))
        loss_G=loss_content+LAMBDA_ADV*loss_adv
        assert all(torch.isfinite(v).item() for v in [loss_content,loss_adv,loss_G])
        loss_G.backward()
        norm_G=finite_grad_norm(G)
        assert no_grads(D) and no_grads(VGG)
        optimizer_G.step()
        change_G=state_delta(G,before_G)
        assert change_G['changed_parameters']>0
        unchanged(D,after_D)
        row={'batch':batch_index,'image_ids':list(batch_data['image_id']),
            'crop_xy':batch_data['crop_xy'].tolist(),
            'flip_h':batch_data['flip_h'].tolist(),'flip_v':batch_data['flip_v'].tolist(),
            'loss_D':loss_D.item(),'loss_content':loss_content.item(),
            'loss_adv':loss_adv.item(),'weighted_adv':LAMBDA_ADV*loss_adv.item(),
            'loss_G':loss_G.item(),'D_grad_norm':norm_D,'G_grad_norm':norm_G,
            'D_real_train_before_step':score_real,'D_fake_train_before_step':score_fake,
            'D_changed_parameter_tensors':change_D['changed_parameters'],
            'G_changed_parameter_tensors':change_G['changed_parameters'],
            'G_unchanged_in_D_step':True,'D_unchanged_in_G_step':True}
        D.requires_grad_(True)
        optimizer_G.zero_grad(set_to_none=True)
        optimizer_D.zero_grad(set_to_none=True)
        candidate=history+[row]
        save_checkpoint('last.pt',candidate,'complete_pair')
        history=candidate
        atomic_json(run_dir/'history.json',history)
        print(f"{batch_index}/{NUM_BATCHES} | D={row['loss_D']:.5f} | "
              f"content={row['loss_content']:.5f} | adv={row['loss_adv']:.5f} | "
              f"G={row['loss_G']:.5f} | IDs={row['image_ids']}")
        del sr_D,sr_G,real_logits,fake_logits,new_logits,features_sr,features_hr
        del loss_D,loss_G,loss_content,loss_adv,before_G,before_D,after_D
    unchanged(VGG,vgg_before)
    assert len(history)==NUM_BATCHES
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==checkpoint_sha256
    result={'checks_passed':True,'completed_pairs':len(history),
        'D_updates':len(history),'G_updates':len(history),'images_seen':len(selected_ids),
        'VGG_state_unchanged':True,'source_checkpoint_unchanged':True,
        'not_full_epoch':True,'run_dir':str(run_dir)}
    atomic_json(run_dir/'summary.json',result)
    status='complete'
    print('PASS:',json.dumps(result,ensure_ascii=False))
finally:
    D.requires_grad_(True)
    optimizer_G.zero_grad(set_to_none=True)
    optimizer_D.zero_grad(set_to_none=True)
    if status=='running':
        status='interrupted_reinitialize'
        print('Dừng lượt thử. last.pt chỉ chứa cặp đã lưu hoàn tất; gửi traceback trước khi tiếp tục.')
''')
add('markdown','''
## 6. Đồ thị loss và cùng patch trước/sau

Ba biểu đồ là ba đại lượng khác nhau, không chung thang đo. Đường nối chỉ để nhìn
diễn biến8 batch; không phải validation curve. Không kỳ vọng8 bước luôn làm ảnh đẹp hơn.
Ảnh trước/sau đều G.eval, cùng LR/crop, hiển thị clamp[0,1].
''')
add('code','''
assert status=='complete', 'Cần mục5 hoàn tất; nếu lỗi hãy gửi traceback.'
xs=[r['batch'] for r in history]
fig,axes=plt.subplots(1,3,figsize=(13,3.6))
for ax,key,label in zip(axes,['loss_D','loss_content','loss_adv'],
                       ['D loss','VGG content loss','G adversarial loss']):
    ax.plot(xs,[r[key] for r in history],marker='o')
    ax.set(xlabel='Batch (ảnh khác nhau)',ylabel='Loss',title=label)
    ax.set_xticks(xs); ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(run_dir/'losses.png',dpi=160);plt.show()

G.eval()
with torch.inference_mode():
    probe_after=G(probe_lr).clamp(0,1).cpu()
def as_image(t):
    return t[0].permute(1,2,0).numpy()
fig,axes=plt.subplots(1,4,figsize=(12,3.8))
for ax,value,title in zip(axes,[fixed['lr'][None],probe_before,probe_after,probe_hr],
    ['LR 24×24',f'G trước · {probe_id}',f'G sau8 bước · {probe_id}','HR 96×96']):
    ax.imshow(as_image(value),vmin=0,vmax=1,interpolation='nearest')
    ax.set_title(title);ax.axis('off')
fig.tight_layout();fig.savefig(run_dir/'fixed_patch_comparison.png',dpi=180);plt.show()
for name,value in [('probe_before.png',probe_before),('probe_after.png',probe_after)]:
    Image.fromarray(np.rint(as_image(value)*255).astype(np.uint8)).save(run_dir/name)
print('Gửi output mục5 và hình mục6. Kết quả:',run_dir)
''')
nb={'cells':cells,'metadata':old['metadata'],'nbformat':4,'nbformat_minor':5}
for c in cells:
    if c['cell_type']=='code':ast.parse(c['source'])
nbformat.validate(nbformat.from_dict(nb))
def classes(nb):return {n.name:ast.dump(n,include_attributes=False) for c in nb['cells']
    if c['cell_type']=='code' for n in ast.parse(''.join(c['source'])).body if isinstance(n,ast.ClassDef)}
new=classes(nb);prior=classes(old)
assert all(new[k]==v for k,v in prior.items())
assert new['DIV2KPatchDataset']==classes(n09)['DIV2KPatchDataset']
out=ROOT/'lesson_13_srgan_few_batches.ipynb'
assert not out.exists()
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('PASS syntax/schema; G/D/VGG/Dataset AST unchanged. Created',out,'No cells executed.')
