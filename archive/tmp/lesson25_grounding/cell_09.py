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

def session_counter_baseline(state):
    return {'step': state['step'], 'pending_validation': state['pending_validation'],
            'train_seconds': state['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.)}

def session_counter_snapshot(state, baseline, input_totals):
    return {'start_step': baseline['step'],
            'start_validation_pending': baseline['pending_validation'],
            'updates': state['step'] - baseline['step'],
            'training_seconds': state['train_seconds'] - baseline['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.) - baseline['data_wait_seconds'],
            'input_pipeline_worker_totals': dict(input_totals)}

def pack_rng():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1],dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state['cuda'])
    else:
        torch.cuda.manual_seed_all(CONFIG['seed'])
        print('Số GPU đổi: CUDA RNG reseed; sampler không đổi, không hứa bitwise giữa môi trường.')

def cpu_state(network):
    return {k:v.detach().cpu().clone() for k,v in network.state_dict().items()}

def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp, path)

def resolve_resume(path):
    path = select_resume_source(path,Path('/kaggle/input'))
    if path.suffix.lower() != '.zip':
        return path
    dest = TEMP/('resume_'+uuid4().hex[:8])
    dest.mkdir()
    with zipfile.ZipFile(path) as z:
        for member in z.infolist():
            rel = Path(member.filename.replace('\\','/'))
            assert not rel.is_absolute() and '..' not in rel.parts and ':' not in str(rel)
            assert not stat.S_ISLNK(member.external_attr >> 16)
            target = dest/rel
            if member.is_dir(): target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src, target.open('wb') as out:
                shutil.copyfileobj(src,out)
    candidates = list(dest.rglob('last.pt'))
    assert len(candidates)==1, 'ZIP phải chứa đúng một last.pt của Lesson24.'
    return candidates[0]

def make_training_objects():
    network = MSRResNet().to(DEVICE)
    opt = torch.optim.Adam(network.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']),
                           eps=CONFIG['eps'], weight_decay=CONFIG['weight_decay'])
    sch = CosineAnnealingRestartLR(opt, **CONFIG['scheduler'])
    return network,opt,sch

random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])
G, OPT, SCHEDULER = make_training_objects()
STATE = {'step':0, 'pending_validation':True, 'history':[], 'best':None,
         'logical_run_id':uuid4().hex, 'resume_chain':[], 'train_seconds':0., 'training_loss_sum':0.,
         'training_loss_count':0}
resume_path = None
if RESUME_FROM is not None:
    resume_path = resolve_resume(SELECTED_RESUME_SOURCE)
    saved = torch.load(resume_path,map_location='cpu',weights_only=True)
    assert saved['kind']==CONFIG['kind'] and saved['config']==CONFIG, 'Không resume khác recipe.'
    assert saved['catalog_sha256']==CATALOG_SHA, 'Catalog ảnh khác nguồn; kiểm tra dataset.'
    assert saved['next_sample_index']==saved['state']['step']*16
    if EXPECTED_RUN_ID is not None and saved['state']['logical_run_id'] != EXPECTED_RUN_ID:
        raise ValueError('Checkpoint thuộc lượt train khác; chọn Output của logical run đã chốt.')
    G.load_state_dict(saved['model'],strict=True)
    OPT.load_state_dict(saved['optimizer']);SCHEDULER.load_state_dict(saved['scheduler'])
    STATE = saved['state']
    restore_rng(saved['rng'])
    STATE['resume_chain'].append({'source':str(resume_path),'sha256':hashlib.sha256(resume_path.read_bytes()).hexdigest(),
                                  'step':STATE['step']})
    if saved['runtime']['torch'] != str(torch.__version__):
        print('Phiên bản PyTorch khác nguồn; ghi lại, không hứa bitwise qua môi trường.')
    del saved
assert 0 <= STATE['step'] <= TOTAL and SCHEDULER.last_epoch==STATE['step']
RUN = ROOT/'outputs/lesson_24_msrresnet'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
RUN.mkdir(parents=True,exist_ok=False)
if resume_path is not None:
    for folder in ['metrics','previews','audits']:
        if (resume_path.parent/folder).is_dir():
            shutil.copytree(resume_path.parent/folder,RUN/folder)
RUNTIME = {'torch':str(torch.__version__),'torchvision':metadata.version('torchvision'),
           'gpu':torch.cuda.get_device_name(0),'device_count':torch.cuda.device_count(),
           'packages':{p:metadata.version(p) for p in ['numpy','Pillow','scikit-image','lpips']},
           'session_started_utc':datetime.now(timezone.utc).isoformat()}
SESSION_COUNTER_START = session_counter_baseline(STATE)
SESSION_INPUT_TOTALS = {key:0. for key in READER_FIELDS}
TRAINING_DIRTY = False
BEST_FILE_STEP = None

def checkpoint_payload(state=None):
    current = STATE if state is None else state
    return {'kind':CONFIG['kind'],'config':CONFIG,'catalog_sha256':CATALOG_SHA,
        'reference':REFERENCE,'model':cpu_state(G),'optimizer':OPT.state_dict(),
        'scheduler':SCHEDULER.state_dict(),'rng':pack_rng(),
        'state':current, 'session_wall_seconds':time.monotonic()-SESSION_START,
        'next_sample_index':current['step']*16,'runtime':RUNTIME,
        'session_counters':session_counter_snapshot(current,SESSION_COUNTER_START,SESSION_INPUT_TOTALS)}

def save_last(state=None):
    assert not TRAINING_DIRTY, 'RAM có update dở: nạp lại last, không lưu đè checkpoint tốt.'
    assert SCHEDULER.last_epoch == STATE['step']
    atomic_torch_save(checkpoint_payload(state),RUN/'last.pt')

def sync_metadata():
    global BEST_FILE_STEP
    json_write(RUN/'history.json',STATE['history'])
    json_write(RUN/'status.json',{'step':STATE['step'],'pending_validation':STATE['pending_validation'],
                                'logical_run_id':STATE['logical_run_id']})
    if STATE['best'] is not None and (BEST_FILE_STEP != STATE['best']['step'] or not (RUN/'best.pt').is_file()):
        atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,**STATE['best']},RUN/'best.pt')
        BEST_FILE_STEP = STATE['best']['step']

json_write(RUN/'config.json',CONFIG);json_write(RUN/'reference.json',REFERENCE)
RUNTIME['execution_revision']='2026-11-20-kaggle-session-resume'
RUNTIME['training_reader']='uint8_npy_mmap_on_demand_v1'
RUNTIME['num_workers']=NUM_WORKERS
RUNTIME['reader_max_open']=TRAIN_MEMMAP_OPEN;RUNTIME['reader_fallback_MB']=TRAIN_FALLBACK_MB
RUNTIME['reader_reserve_MB']=CACHE_RESERVE_MB;RUNTIME['validation_cache_MB']=VAL_CACHE_MB
RUNTIME['reader_profile_fields']=list(READER_FIELDS)
RUNTIME['reader_source_sha256']=hashlib.sha256(TRAINING_READER_SOURCE.encode()).hexdigest()
(RUN/'source_training_reader.py').write_text(TRAINING_READER_SOURCE,encoding='utf-8')
EXECUTION_SOURCE = 'from pathlib import Path\n\n\ndef select_resume_source(value, input_root):\n    """Select one existing resume file by name; never inspect checkpoint contents."""\n    if value is None:\n        raise ValueError(\'RESUME_FROM=None chỉ dùng cho phiên fresh; caller phải xử lý riêng.\')\n    if value != \'auto\':\n        source = Path(value)\n        if not source.is_file():\n            raise FileNotFoundError(f\'Không thấy file resume: {source}. Kiểm tra đường dẫn RESUME_FROM.\')\n        return source\n\n    root = Path(input_root)\n    candidates = sorted(\n        (path for path in root.rglob(\'*\')\n         if (path.name == \'last.pt\' or path.match(\'lesson24_*_u[0-9]*_*.zip\'))\n         and path.is_file()),\n        key=str,\n    )\n    listing = \'\\n\'.join(f\'- {path}\' for path in candidates) or \'- (không có)\'\n    if not candidates:\n        raise FileNotFoundError(\n            f\'Không tìm thấy Output Lesson24 trong {root}. \'\n            \'Gắn gói Output có last.pt hoặc lesson24_*_u[0-9]*_*.zip vào Input, \'\n            f\'hoặc đặt RESUME_FROM thành đường dẫn file cụ thể. Ứng viên:\\n{listing}\'\n        )\n    if len(candidates) != 1:\n        raise ValueError(\n            \'Có nhiều file resume Lesson24. Đặt RESUME_FROM thành đường dẫn file cần nối; \'\n            f\'không tự chọn và không chạy fresh. Ứng viên:\\n{listing}\'\n        )\n    return candidates[0]\n\n\ndef training_loader_options(num_workers, seed, prefetch_factor=2):\n    """Keep DataLoader iterator seeds separate from the main Torch CPU RNG."""\n    import torch\n\n    if num_workers < 0:\n        raise ValueError(\'num_workers phải không âm.\')\n    if prefetch_factor <= 0:\n        raise ValueError(\'prefetch_factor phải dương.\')\n    options = dict(num_workers=num_workers, pin_memory=True, persistent_workers=False,\n                   generator=torch.Generator(device=\'cpu\').manual_seed(seed))\n    if num_workers > 0:\n        options[\'prefetch_factor\'] = prefetch_factor\n    return options\n\nCURRENT_CORE = TILE_CORE\nASSEMBLE_ON_GPU = True\nLPIPS_FALLBACKS = 0\nVAL_IMAGES = ImageCache(VAL_CACHE_MB)\nLP_GPU = None  # chỉ nạp khi thực sự chấm validation\nLP_CPU = None  # chỉ tạo khi thực sự cần fallback\nif \'CPU_METRIC_POOL\' in globals():\n    CPU_METRIC_POOL.shutdown(wait=True)\nCPU_METRIC_POOL = ThreadPoolExecutor(max_workers=1)\n\n@torch.inference_mode()\ndef tiled(network,lr,core=None,assemble_on_gpu=None):\n    core = CURRENT_CORE if core is None else core\n    assemble_on_gpu = ASSEMBLE_ON_GPU if assemble_on_gpu is None else assemble_on_gpu\n    H,W = lr.shape[-2:]\n    source = lr.to(DEVICE)\n    result = torch.empty((1,3,H*4,W*4),dtype=torch.float32,\n                         device=DEVICE if assemble_on_gpu else \'cpu\')\n    for y in range(0,H,core):\n        for x in range(0,W,core):\n            ye,xe = min(y+core,H),min(x+core,W)\n            y0,x0 = max(0,y-48),max(0,x-48)\n            y1,x1 = min(H,ye+48),min(W,xe+48)\n            patch = network(source[:,:,y0:y1,x0:x1])\n            crop = patch[:,:,4*(y-y0):4*(ye-y0),4*(x-x0):4*(xe-x0)]\n            result[:,:,y*4:ye*4,x*4:xe*4].copy_(crop if assemble_on_gpu else crop.cpu())\n    return result  # một lần chuyển ảnh SR hoàn chỉnh khi ghép trên GPU\n\ndef tiled_with_fallback(network,lr):\n    global CURRENT_CORE, ASSEMBLE_ON_GPU\n    try:\n        return tiled(network,lr)\n    except torch.cuda.OutOfMemoryError:\n        if CURRENT_CORE==64 and not ASSEMBLE_ON_GPU:\n            raise\n    torch.cuda.empty_cache()\n    CURRENT_CORE, ASSEMBLE_ON_GPU = 64, False\n    print(\'Inference thiếu VRAM: core64 và ghépCPU; giữ nguyên batch training.\', flush=True)\n    return tiled(network,lr)\n\ndef bchw(rgb):\n    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).unsqueeze(0).float()\n\ndef read_pair(image_id):\n    lr = VAL_IMAGES.get(LR_DIR/f\'{image_id}x4.png\').astype(np.float32)/255\n    hr = VAL_IMAGES.get(HR_DIR/f\'{image_id}.png\').astype(np.float32)/255\n    return lr,hr\n\ndef bicubic_for(image_id,hr):\n    image = Image.fromarray(VAL_IMAGES.get(LR_DIR/f\'{image_id}x4.png\'))\n    return np.asarray(image.resize((hr.shape[1],hr.shape[0]),Image.Resampling.BICUBIC),dtype=np.float32)/255\n\n@torch.inference_mode()\ndef lp_distance_on(network,hr,sr,sr_tensor=None):\n    device = next(network.parameters()).device\n    prediction = (sr_tensor if sr_tensor is not None and sr_tensor.device==device\n                  else bchw(sr).to(device))\n    return float(network(bchw(hr).to(device)*2-1,prediction*2-1).item())\n\ndef lp_distance(hr,sr,sr_tensor=None):\n    global LPIPS_FALLBACKS, LP_CPU, LP_GPU\n    try:\n        if LP_GPU is None:\n            LP_GPU = lpips.LPIPS(net=\'alex\',version=\'0.1\').eval().requires_grad_(False).to(DEVICE)\n        return lp_distance_on(LP_GPU,hr,sr,sr_tensor)\n    except torch.cuda.OutOfMemoryError:\n        pass\n    torch.cuda.empty_cache()\n    LPIPS_FALLBACKS += 1\n    if LP_CPU is None:\n        LP_CPU = lpips.LPIPS(net=\'alex\',version=\'0.1\').eval().requires_grad_(False)\n    return lp_distance_on(LP_CPU,hr,sr,sr_tensor)\n\ndef psnr(hr,sr,data_range=1.):\n    mse = float(np.mean((hr.astype(np.float64)-sr.astype(np.float64))**2))\n    return float(\'inf\') if mse==0 else float(10*math.log10(data_range**2/mse))\n\ndef cpu_image_metrics(hr,sr):\n    _,mapping = structural_similarity(hr,sr,data_range=1.,channel_axis=-1,gaussian_weights=True,\n        sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)\n    h8,s8 = np.rint(hr*255).astype(np.uint8),np.rint(sr*255).astype(np.uint8)\n    return {\'PSNR_dB\':psnr(hr,sr),\'SSIM\':float(np.mean(mapping,dtype=np.float64)),\n            \'PSNR_RGB_u8_crop4_dB\':psnr(h8[4:-4,4:-4],s8[4:-4,4:-4],255.)}\n\ndef image_metrics(hr,sr):\n    future = CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)\n    lp = lp_distance(hr,sr)\n    cpu = future.result()\n    return {\'PSNR_dB\':cpu[\'PSNR_dB\'],\'SSIM\':cpu[\'SSIM\'],\'LPIPS\':lp,\n            \'PSNR_RGB_u8_crop4_dB\':cpu[\'PSNR_RGB_u8_crop4_dB\']}\n\nprint(\'Inference và metric đã sẵn sàng; không chạy bài kiểm tra trước training.\', flush=True)\n\ndef save_preview(image_id,hr,sr,bic,folder):\n    if image_id in PREVIEW_CROPS_HR: x,y,w,h=PREVIEW_CROPS_HR[image_id]\n    else:\n        h=w=192;x=(hr.shape[1]-w)//2;y=(hr.shape[0]-h)//2\n    fig,axes=plt.subplots(1,3,figsize=(10,3.5))\n    for ax,(label,img) in zip(axes,[(\'Bicubic\',bic),(\'MSRResNet\',sr),(\'HR\',hr)]):\n        ax.imshow(img[y:y+h,x:x+w],interpolation=\'nearest\');ax.set_title(label);ax.axis(\'off\')\n    fig.suptitle(image_id);fig.tight_layout()\n    folder.mkdir(parents=True,exist_ok=True)\n    fig.savefig(folder/f\'{image_id}.png\',dpi=120);plt.close(fig)\n\ndef finish_validation_row(item):\n    image_id, lp, extra, future = item\n    cpu = future.result()\n    row = {\'image_id\':image_id,\'PSNR_dB\':cpu[\'PSNR_dB\'],\'SSIM\':cpu[\'SSIM\'],\'LPIPS\':lp,\n           \'PSNR_RGB_u8_crop4_dB\':cpu[\'PSNR_RGB_u8_crop4_dB\'],**extra}\n    if not all(math.isfinite(row[k]) for k in [\'PSNR_dB\',\'SSIM\',\'LPIPS\',\'PSNR_RGB_u8_crop4_dB\']):\n        raise RuntimeError(f\'Metric không hữu hạn tại {image_id}; chưa commit validation.\')\n    return row\n\ndef evaluate_validation():\n    if not STATE[\'pending_validation\']:\n        return\n    require_time(900)\n    step=STATE[\'step\']\n    folder=RUN/\'metrics\'/f\'update_{step:07d}_{uuid4().hex[:8]}\'\n    folder.mkdir(parents=True,exist_ok=False)\n    rows=[];bic_rows=[]\n    cached_bic=RUN/\'audits/bicubic.json\'\n    need_bic=not cached_bic.is_file()\n    if not need_bic:\n        cache=json.loads(cached_bic.read_text())\n        assert cache[\'manifest_sha256\']==MANIFEST_SHA and cache[\'catalog_sha256\']==CATALOG_SHA\n        assert cache[\'config_protocol\']==CONFIG[\'primary_protocol\']\n    started=time.perf_counter();was_training=G.training\n    pending=None\n    print(\'Validation update\',step,\'| Bicubic:\', \'tính lần đầu\' if need_bic else \'dùng kết quả đã lưu\',flush=True)\n    try:\n        G.eval()\n        for image_id in SPLIT[\'val_ids\']:\n            require_time(120)\n            lr,hr=read_pair(image_id)\n            raw=tiled_with_fallback(G,bchw(lr))\n            with torch.inference_mode():\n                sr_tensor=raw.clamp_(0,1)\n                sr=sr_tensor[0].permute(1,2,0).cpu().numpy()\n            lp=lp_distance(hr,sr,sr_tensor)\n            del raw,sr_tensor\n            future=CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)\n            extra={\'tile_core\':CURRENT_CORE}\n            bic=None\n            if need_bic or image_id in PREVIEW_IDS:\n                bic=bicubic_for(image_id,hr)\n            if need_bic:\n                bic_rows.append({\'image_id\':image_id,**image_metrics(hr,bic)})\n            if image_id in PREVIEW_IDS:\n                save_preview(image_id,hr,sr,bic,RUN/\'previews\'/folder.name)\n            # CPU chấm ảnh trước trong khi GPU suy luận ảnh hiện tại; chỉ giữ tối đa hai ảnh.\n            if pending is not None:\n                rows.append(finish_validation_row(pending))\n                print(f"{len(rows):02d}/50 {rows[-1][\'image_id\']}: PSNR={rows[-1][\'PSNR_dB\']:.4f} LPIPS={rows[-1][\'LPIPS\']:.5f}",flush=True)\n            pending=(image_id,lp,extra,future)\n        if pending is not None:\n            rows.append(finish_validation_row(pending))\n            print(f"{len(rows):02d}/50 {rows[-1][\'image_id\']}: PSNR={rows[-1][\'PSNR_dB\']:.4f} LPIPS={rows[-1][\'LPIPS\']:.5f}",flush=True)\n        assert [r[\'image_id\'] for r in rows]==SPLIT[\'val_ids\']\n        with (folder/\'per_image.csv\').open(\'w\',newline=\'\',encoding=\'utf-8\') as f:\n            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)\n        means={k:float(np.mean([r[k] for r in rows],dtype=np.float64))\n               for k in [\'PSNR_dB\',\'SSIM\',\'LPIPS\',\'PSNR_RGB_u8_crop4_dB\']}\n        record={\'step\':step,**means,\'validation_seconds\':time.perf_counter()-started,\n                \'metrics_dir\':folder.relative_to(RUN).as_posix(),\'LPIPS_fallbacks_total\':LPIPS_FALLBACKS,\n                \'training_seconds_total\':STATE[\'train_seconds\'],\n                \'mean_train_L1_since_validation\':None if not STATE[\'training_loss_count\'] else\n                     STATE[\'training_loss_sum\']/STATE[\'training_loss_count\'],\n                \'next_lr\':OPT.param_groups[0][\'lr\']}\n        if need_bic:\n            json_write(cached_bic,{\'config_protocol\':CONFIG[\'primary_protocol\'],\'manifest_sha256\':MANIFEST_SHA,\n                \'catalog_sha256\':CATALOG_SHA,\'rows\':bic_rows,\n                \'mean\':{k:float(np.mean([r[k] for r in bic_rows])) for k in means}})\n        best=STATE[\'best\']\n        if best is None or means[\'PSNR_dB\']>best[\'metrics\'][\'PSNR_dB\']:\n            best={\'step\':step,\'metrics\':means,\'model\':cpu_state(G)}\n        proposed={**STATE,\'history\':STATE[\'history\']+[record],\'best\':best,\'pending_validation\':False,\n                  \'training_loss_sum\':0.,\'training_loss_count\':0}\n        save_last(proposed)\n        STATE.update(proposed)\n        sync_metadata()\n        print(\'Validation đã lưu:\',record,\'| best tại\',STATE[\'best\'][\'step\'],flush=True)\n        return record\n    finally:\n        G.train(was_training)\n\nif STATE[\'pending_validation\']:\n    evaluate_validation()\nelse:\n    print(\'Nối phiên tại update\',STATE[\'step\'],\'; không chạy lại validation đã hoàn tất.\')\n\ndef train_until_session_end():\n    global TRAINING_DIRTY\n    if TRAINING_DIRTY:\n        raise RuntimeError(\'RAM có update dở; nạp last.pt đã lưu trước khi tiếp tục.\')\n    if STATE[\'pending_validation\']:\n        evaluate_validation()\n    if STATE[\'step\']==TOTAL:\n        print(\'Đã đủ1Mupdate.\');return\n    loader=DataLoader(TRAIN_DATA,batch_sampler=UpdateBatches(STATE[\'step\'],TOTAL),\n        **training_loader_options(NUM_WORKERS,CONFIG[\'seed\']))\n    G.train()\n    print(f"Training GPU0 từ update {STATE[\'step\']+1:,}; ảnh mới gặp sẽ lưu cache theo nhu cầu.",flush=True)\n    waiting_started=time.perf_counter()\n    window_wait=0.;window_updates=0;window_reads={key:0. for key in READER_FIELDS}\n    first_update=True\n    try:\n        for batch in loader:\n            wait=time.perf_counter()-waiting_started\n            require_time(180)\n            started=time.perf_counter()\n            TRAINING_DIRTY=True\n            lr=batch[\'lr\'].to(DEVICE,non_blocking=True)\n            hr=batch[\'hr\'].to(DEVICE,non_blocking=True)\n            OPT.zero_grad(set_to_none=True)\n            sr=G(lr)\n            loss=F.l1_loss(sr,hr,reduction=\'mean\')\n            loss.backward()\n            OPT.step();SCHEDULER.step()\n            profile=batch[\'input_profile\'].sum(dim=0).tolist()\n            value=float(loss.detach())\n            if not math.isfinite(value):\n                raise RuntimeError(\'Loss không hữu hạn; nạp lại last.pt đã lưu.\')\n            STATE[\'step\']+=1\n            STATE[\'training_loss_sum\']+=value\n            STATE[\'training_loss_count\']+=1\n            STATE[\'train_seconds\']+=time.perf_counter()-started\n            STATE[\'data_wait_seconds\']=STATE.get(\'data_wait_seconds\',0.)+wait\n            for key,amount in zip(READER_FIELDS,profile):\n                SESSION_INPUT_TOTALS[key]+=amount;window_reads[key]+=amount\n            window_wait+=wait;window_updates+=1\n            TRAINING_DIRTY=False\n            step=STATE[\'step\']\n            del lr,hr,sr,loss\n            if first_update or step%100==0:\n                hits=window_reads[\'disk_cache_reads\']+window_reads[\'memory_hits\']\n                reads=hits+window_reads[\'png_decodes\']\n                hit_pct=100*hits/reads if reads else 0.\n                print(f"update {step:,}/{TOTAL:,} | L1={value:.6f} | LR={OPT.param_groups[0][\'lr\']:.8g} "\n                      f"| chờ batch TB {window_wait/window_updates:.3f}s | dùng cache {hit_pct:.1f}% "\n                      f"| giải mã PNG {int(window_reads[\'png_decodes\'])} "\n                      f"| bỏ ghi cache {int(window_reads[\'cache_write_skips\'])} "\n                      f"| lỗi cache {int(window_reads[\'cache_errors\'])}",flush=True)\n                first_update=False\n                window_wait=0.;window_updates=0;window_reads={key:0. for key in READER_FIELDS}\n            if step%VAL_EVERY==0 or step==TOTAL:\n                STATE[\'pending_validation\']=True\n                save_last()\n                evaluate_validation()\n                if step%250000==0:\n                    atomic_torch_save({\'kind\':\'lesson24_G_inference\',\'config\':CONFIG,\'step\':step,\'model\':cpu_state(G)},\n                                      RUN/f\'G_cycle_{step:07d}.pt\')\n            elif step%SAVE_EVERY==0:\n                save_last()\n            waiting_started=time.perf_counter()\n    except SessionBudgetReached as error:\n        assert not TRAINING_DIRTY\n        save_last();sync_metadata()\n        print(error,\'| đã lưu update\',STATE[\'step\'],\'| pending\',STATE[\'pending_validation\'])\n    except BaseException:\n        TRAINING_DIRTY=True\n        print(\'Đã ngắt; tiếp tục từ last.pt đã lưu, không ghi trạng thái RAM dở đè checkpoint.\')\n        raise\n    else:\n        save_last();sync_metadata()\n\nRUN_LONG_TRAINING = False\nif RUN_LONG_TRAINING:\n    train_until_session_end()\nelse:\n    print(\'Đặt RUN_LONG_TRAINING=True ở cell này để bắt đầu/tiếp tục training.\')\n'
RUNTIME['execution_source_sha256']=hashlib.sha256(EXECUTION_SOURCE.encode()).hexdigest()
RUNTIME['execution_policy']={'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,'precision':CONFIG['precision'],'prefetch_factor':2,'loader_rng':'dedicated_cpu','resume_source':None if resume_path is None else str(resume_path)}
(RUN/'source_execution.py').write_text(EXECUTION_SOURCE,encoding='utf-8')
json_write(RUN/'split.json',SPLIT);json_write(RUN/'runtime.json',RUNTIME)
json_write(RUN/'data_source.json',DATA_SOURCE)
(RUN/'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE,encoding='utf-8')
(RUN/'source_arch_scheduler.txt').write_text(SOURCE_IMPLEMENTATION_TEXT,encoding='utf-8')
save_last();sync_metadata()
print('Logical run:',STATE['logical_run_id'],'| đã hoàn tất:',STATE['step'],'update')
print('LR cho update tiếp:',OPT.param_groups[0]['lr'],'| pending validation:',STATE['pending_validation'])
print('Output phiên này:',RUN)
