from pathlib import Path


def select_resume_source(value, input_root):
    """Select one existing resume file by name; never inspect checkpoint contents."""
    if value is None:
        raise ValueError('RESUME_FROM=None chỉ dùng cho phiên fresh; caller phải xử lý riêng.')
    if value != 'auto':
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f'Không thấy file resume: {source}. Kiểm tra đường dẫn RESUME_FROM.')
        return source

    root = Path(input_root)
    candidates = sorted(
        (path for path in root.rglob('*')
         if (path.name == 'last.pt' or path.match('lesson24_*_u[0-9]*_*.zip'))
         and path.is_file()),
        key=str,
    )
    listing = '\n'.join(f'- {path}' for path in candidates) or '- (không có)'
    if not candidates:
        raise FileNotFoundError(
            f'Không tìm thấy Output Lesson24 trong {root}. '
            'Gắn gói Output có last.pt hoặc lesson24_*_u[0-9]*_*.zip vào Input, '
            f'hoặc đặt RESUME_FROM thành đường dẫn file cụ thể. Ứng viên:\n{listing}'
        )
    if len(candidates) != 1:
        raise ValueError(
            'Có nhiều file resume Lesson24. Đặt RESUME_FROM thành đường dẫn file cần nối; '
            f'không tự chọn và không chạy fresh. Ứng viên:\n{listing}'
        )
    return candidates[0]


def training_loader_options(num_workers, seed, prefetch_factor=2):
    """Keep DataLoader iterator seeds separate from the main Torch CPU RNG."""
    import torch

    if num_workers < 0:
        raise ValueError('num_workers phải không âm.')
    if prefetch_factor <= 0:
        raise ValueError('prefetch_factor phải dương.')
    options = dict(num_workers=num_workers, pin_memory=True, persistent_workers=False,
                   generator=torch.Generator(device='cpu').manual_seed(seed))
    if num_workers > 0:
        options['prefetch_factor'] = prefetch_factor
    return options

CURRENT_CORE = TILE_CORE
ASSEMBLE_ON_GPU = True
LPIPS_FALLBACKS = 0
VAL_IMAGES = ImageCache(VAL_CACHE_MB)
LP_GPU = None  # chỉ nạp khi thực sự chấm validation
LP_CPU = None  # chỉ tạo khi thực sự cần fallback
if 'CPU_METRIC_POOL' in globals():
    CPU_METRIC_POOL.shutdown(wait=True)
CPU_METRIC_POOL = ThreadPoolExecutor(max_workers=1)

@torch.inference_mode()
def tiled(network,lr,core=None,assemble_on_gpu=None):
    core = CURRENT_CORE if core is None else core
    assemble_on_gpu = ASSEMBLE_ON_GPU if assemble_on_gpu is None else assemble_on_gpu
    H,W = lr.shape[-2:]
    source = lr.to(DEVICE)
    result = torch.empty((1,3,H*4,W*4),dtype=torch.float32,
                         device=DEVICE if assemble_on_gpu else 'cpu')
    for y in range(0,H,core):
        for x in range(0,W,core):
            ye,xe = min(y+core,H),min(x+core,W)
            y0,x0 = max(0,y-48),max(0,x-48)
            y1,x1 = min(H,ye+48),min(W,xe+48)
            patch = network(source[:,:,y0:y1,x0:x1])
            crop = patch[:,:,4*(y-y0):4*(ye-y0),4*(x-x0):4*(xe-x0)]
            result[:,:,y*4:ye*4,x*4:xe*4].copy_(crop if assemble_on_gpu else crop.cpu())
    return result  # một lần chuyển ảnh SR hoàn chỉnh khi ghép trên GPU

def tiled_with_fallback(network,lr):
    global CURRENT_CORE, ASSEMBLE_ON_GPU
    try:
        return tiled(network,lr)
    except torch.cuda.OutOfMemoryError:
        if CURRENT_CORE==64 and not ASSEMBLE_ON_GPU:
            raise
    torch.cuda.empty_cache()
    CURRENT_CORE, ASSEMBLE_ON_GPU = 64, False
    print('Inference thiếu VRAM: core64 và ghépCPU; giữ nguyên batch training.', flush=True)
    return tiled(network,lr)

def bchw(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).unsqueeze(0).float()

def read_pair(image_id):
    lr = VAL_IMAGES.get(LR_DIR/f'{image_id}x4.png').astype(np.float32)/255
    hr = VAL_IMAGES.get(HR_DIR/f'{image_id}.png').astype(np.float32)/255
    return lr,hr

def bicubic_for(image_id,hr):
    image = Image.fromarray(VAL_IMAGES.get(LR_DIR/f'{image_id}x4.png'))
    return np.asarray(image.resize((hr.shape[1],hr.shape[0]),Image.Resampling.BICUBIC),dtype=np.float32)/255

@torch.inference_mode()
def lp_distance_on(network,hr,sr,sr_tensor=None):
    device = next(network.parameters()).device
    prediction = (sr_tensor if sr_tensor is not None and sr_tensor.device==device
                  else bchw(sr).to(device))
    return float(network(bchw(hr).to(device)*2-1,prediction*2-1).item())

def lp_distance(hr,sr,sr_tensor=None):
    global LPIPS_FALLBACKS, LP_CPU, LP_GPU
    try:
        if LP_GPU is None:
            LP_GPU = lpips.LPIPS(net='alex',version='0.1').eval().requires_grad_(False).to(DEVICE)
        return lp_distance_on(LP_GPU,hr,sr,sr_tensor)
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    LPIPS_FALLBACKS += 1
    if LP_CPU is None:
        LP_CPU = lpips.LPIPS(net='alex',version='0.1').eval().requires_grad_(False)
    return lp_distance_on(LP_CPU,hr,sr,sr_tensor)

def psnr(hr,sr,data_range=1.):
    mse = float(np.mean((hr.astype(np.float64)-sr.astype(np.float64))**2))
    return float('inf') if mse==0 else float(10*math.log10(data_range**2/mse))

def cpu_image_metrics(hr,sr):
    _,mapping = structural_similarity(hr,sr,data_range=1.,channel_axis=-1,gaussian_weights=True,
        sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)
    h8,s8 = np.rint(hr*255).astype(np.uint8),np.rint(sr*255).astype(np.uint8)
    return {'PSNR_dB':psnr(hr,sr),'SSIM':float(np.mean(mapping,dtype=np.float64)),
            'PSNR_RGB_u8_crop4_dB':psnr(h8[4:-4,4:-4],s8[4:-4,4:-4],255.)}

def image_metrics(hr,sr):
    future = CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)
    lp = lp_distance(hr,sr)
    cpu = future.result()
    return {'PSNR_dB':cpu['PSNR_dB'],'SSIM':cpu['SSIM'],'LPIPS':lp,
            'PSNR_RGB_u8_crop4_dB':cpu['PSNR_RGB_u8_crop4_dB']}

print('Inference và metric đã sẵn sàng; không chạy bài kiểm tra trước training.', flush=True)

def save_preview(image_id,hr,sr,bic,folder):
    if image_id in PREVIEW_CROPS_HR: x,y,w,h=PREVIEW_CROPS_HR[image_id]
    else:
        h=w=192;x=(hr.shape[1]-w)//2;y=(hr.shape[0]-h)//2
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,(label,img) in zip(axes,[('Bicubic',bic),('MSRResNet',sr),('HR',hr)]):
        ax.imshow(img[y:y+h,x:x+w],interpolation='nearest');ax.set_title(label);ax.axis('off')
    fig.suptitle(image_id);fig.tight_layout()
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f'{image_id}.png',dpi=120);plt.close(fig)

def finish_validation_row(item):
    image_id, lp, extra, future = item
    cpu = future.result()
    row = {'image_id':image_id,'PSNR_dB':cpu['PSNR_dB'],'SSIM':cpu['SSIM'],'LPIPS':lp,
           'PSNR_RGB_u8_crop4_dB':cpu['PSNR_RGB_u8_crop4_dB'],**extra}
    if not all(math.isfinite(row[k]) for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']):
        raise RuntimeError(f'Metric không hữu hạn tại {image_id}; chưa commit validation.')
    return row

def evaluate_validation():
    if not STATE['pending_validation']:
        return
    require_time(900)
    step=STATE['step']
    folder=RUN/'metrics'/f'update_{step:07d}_{uuid4().hex[:8]}'
    folder.mkdir(parents=True,exist_ok=False)
    rows=[];bic_rows=[]
    cached_bic=RUN/'audits/bicubic.json'
    need_bic=not cached_bic.is_file()
    if not need_bic:
        cache=json.loads(cached_bic.read_text())
        assert cache['manifest_sha256']==MANIFEST_SHA and cache['catalog_sha256']==CATALOG_SHA
        assert cache['config_protocol']==CONFIG['primary_protocol']
    started=time.perf_counter();was_training=G.training
    pending=None
    print('Validation update',step,'| Bicubic:', 'tính lần đầu' if need_bic else 'dùng kết quả đã lưu',flush=True)
    try:
        G.eval()
        for image_id in SPLIT['val_ids']:
            require_time(120)
            lr,hr=read_pair(image_id)
            raw=tiled_with_fallback(G,bchw(lr))
            with torch.inference_mode():
                sr_tensor=raw.clamp_(0,1)
                sr=sr_tensor[0].permute(1,2,0).cpu().numpy()
            lp=lp_distance(hr,sr,sr_tensor)
            del raw,sr_tensor
            future=CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)
            extra={'tile_core':CURRENT_CORE}
            bic=None
            if need_bic or image_id in PREVIEW_IDS:
                bic=bicubic_for(image_id,hr)
            if need_bic:
                bic_rows.append({'image_id':image_id,**image_metrics(hr,bic)})
            if image_id in PREVIEW_IDS:
                save_preview(image_id,hr,sr,bic,RUN/'previews'/folder.name)
            # CPU chấm ảnh trước trong khi GPU suy luận ảnh hiện tại; chỉ giữ tối đa hai ảnh.
            if pending is not None:
                rows.append(finish_validation_row(pending))
                print(f"{len(rows):02d}/50 {rows[-1]['image_id']}: PSNR={rows[-1]['PSNR_dB']:.4f} LPIPS={rows[-1]['LPIPS']:.5f}",flush=True)
            pending=(image_id,lp,extra,future)
        if pending is not None:
            rows.append(finish_validation_row(pending))
            print(f"{len(rows):02d}/50 {rows[-1]['image_id']}: PSNR={rows[-1]['PSNR_dB']:.4f} LPIPS={rows[-1]['LPIPS']:.5f}",flush=True)
        assert [r['image_id'] for r in rows]==SPLIT['val_ids']
        with (folder/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        means={k:float(np.mean([r[k] for r in rows],dtype=np.float64))
               for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']}
        record={'step':step,**means,'validation_seconds':time.perf_counter()-started,
                'metrics_dir':folder.relative_to(RUN).as_posix(),'LPIPS_fallbacks_total':LPIPS_FALLBACKS,
                'training_seconds_total':STATE['train_seconds'],
                'mean_train_L1_since_validation':None if not STATE['training_loss_count'] else
                     STATE['training_loss_sum']/STATE['training_loss_count'],
                'next_lr':OPT.param_groups[0]['lr']}
        if need_bic:
            json_write(cached_bic,{'config_protocol':CONFIG['primary_protocol'],'manifest_sha256':MANIFEST_SHA,
                'catalog_sha256':CATALOG_SHA,'rows':bic_rows,
                'mean':{k:float(np.mean([r[k] for r in bic_rows])) for k in means}})
        best=STATE['best']
        if best is None or means['PSNR_dB']>best['metrics']['PSNR_dB']:
            best={'step':step,'metrics':means,'model':cpu_state(G)}
        proposed={**STATE,'history':STATE['history']+[record],'best':best,'pending_validation':False,
                  'training_loss_sum':0.,'training_loss_count':0}
        save_last(proposed)
        STATE.update(proposed)
        sync_metadata()
        print('Validation đã lưu:',record,'| best tại',STATE['best']['step'],flush=True)
        return record
    finally:
        G.train(was_training)

if STATE['pending_validation']:
    evaluate_validation()
else:
    print('Nối phiên tại update',STATE['step'],'; không chạy lại validation đã hoàn tất.')

def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('RAM có update dở; nạp last.pt đã lưu trước khi tiếp tục.')
    if STATE['pending_validation']:
        evaluate_validation()
    if STATE['step']==TOTAL:
        print('Đã đủ1Mupdate.');return
    loader=DataLoader(TRAIN_DATA,batch_sampler=UpdateBatches(STATE['step'],TOTAL),
        **training_loader_options(NUM_WORKERS,CONFIG['seed']))
    G.train()
    print(f"Training GPU0 từ update {STATE['step']+1:,}; ảnh mới gặp sẽ lưu cache theo nhu cầu.",flush=True)
    waiting_started=time.perf_counter()
    window_wait=0.;window_updates=0;window_reads={key:0. for key in READER_FIELDS}
    first_update=True
    try:
        for batch in loader:
            wait=time.perf_counter()-waiting_started
            require_time(180)
            started=time.perf_counter()
            TRAINING_DIRTY=True
            lr=batch['lr'].to(DEVICE,non_blocking=True)
            hr=batch['hr'].to(DEVICE,non_blocking=True)
            OPT.zero_grad(set_to_none=True)
            sr=G(lr)
            loss=F.l1_loss(sr,hr,reduction='mean')
            loss.backward()
            OPT.step();SCHEDULER.step()
            profile=batch['input_profile'].sum(dim=0).tolist()
            value=float(loss.detach())
            if not math.isfinite(value):
                raise RuntimeError('Loss không hữu hạn; nạp lại last.pt đã lưu.')
            STATE['step']+=1
            STATE['training_loss_sum']+=value
            STATE['training_loss_count']+=1
            STATE['train_seconds']+=time.perf_counter()-started
            STATE['data_wait_seconds']=STATE.get('data_wait_seconds',0.)+wait
            for key,amount in zip(READER_FIELDS,profile):
                SESSION_INPUT_TOTALS[key]+=amount;window_reads[key]+=amount
            window_wait+=wait;window_updates+=1
            TRAINING_DIRTY=False
            step=STATE['step']
            del lr,hr,sr,loss
            if first_update or step%100==0:
                hits=window_reads['disk_cache_reads']+window_reads['memory_hits']
                reads=hits+window_reads['png_decodes']
                hit_pct=100*hits/reads if reads else 0.
                print(f"update {step:,}/{TOTAL:,} | L1={value:.6f} | LR={OPT.param_groups[0]['lr']:.8g} "
                      f"| chờ batch TB {window_wait/window_updates:.3f}s | dùng cache {hit_pct:.1f}% "
                      f"| giải mã PNG {int(window_reads['png_decodes'])} "
                      f"| bỏ ghi cache {int(window_reads['cache_write_skips'])} "
                      f"| lỗi cache {int(window_reads['cache_errors'])}",flush=True)
                first_update=False
                window_wait=0.;window_updates=0;window_reads={key:0. for key in READER_FIELDS}
            if step%VAL_EVERY==0 or step==TOTAL:
                STATE['pending_validation']=True
                save_last()
                evaluate_validation()
                if step%250000==0:
                    atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/f'G_cycle_{step:07d}.pt')
            elif step%SAVE_EVERY==0:
                save_last()
            waiting_started=time.perf_counter()
    except SessionBudgetReached as error:
        assert not TRAINING_DIRTY
        save_last();sync_metadata()
        print(error,'| đã lưu update',STATE['step'],'| pending',STATE['pending_validation'])
    except BaseException:
        TRAINING_DIRTY=True
        print('Đã ngắt; tiếp tục từ last.pt đã lưu, không ghi trạng thái RAM dở đè checkpoint.')
        raise
    else:
        save_last();sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True ở cell này để bắt đầu/tiếp tục training.')
