"""Embed the lossless reader and session counters into both self-contained notebooks."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

REVISION = '2026-11-20-kaggle-session-resume'
FIRST_RUN_ID = '2a65e9aa59954cc4adfb4c6f0f0973e7'

TILED = '''def tiled(network,lr,core=None,assemble_on_gpu=None):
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
    return result
'''

LP_DISTANCE_ON = '''def lp_distance_on(network,hr,sr,sr_tensor=None):
    device = next(network.parameters()).device
    prediction = (sr_tensor if sr_tensor is not None and sr_tensor.device==device
                  else bchw(sr).to(device))
    return float(network(bchw(hr).to(device)*2-1,prediction*2-1).item())
'''

LP_DISTANCE = '''def lp_distance(hr,sr,sr_tensor=None):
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
'''


DATASET = '''class PairedSamples(Dataset):
    def __init__(self):
        self.images = TrainingImageStore(TRAIN_STORE_PATH, max_open=TRAIN_MEMMAP_OPEN,
            reserve_mb=CACHE_RESERVE_MB, memory_mb=TRAIN_FALLBACK_MB)

    def __len__(self):
        return TOTAL * CONFIG['batch_size']

    def __getitem__(self, sample_index):
        digest = hashlib.sha256(f"lesson24:{CONFIG['seed']}:{sample_index}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:16], 'little'))
        image_id = SPLIT['train_ids'][rng.randrange(len(SPLIT['train_ids']))]
        low, low_stats = self.images.read(LR_DIR/f'{image_id}x4.png')
        started = time.perf_counter()
        x, y = rng.randrange(low.shape[1]-31), rng.randrange(low.shape[0]-31)
        lr = np.array(low[y:y+32,x:x+32], dtype=np.float32)/255
        crop_seconds = time.perf_counter()-started
        high, high_stats = self.images.read(HR_DIR/f'{image_id}.png')
        started = time.perf_counter()
        hr = np.array(high[4*y:4*(y+32),4*x:4*(x+32)], dtype=np.float32)/255
        flips = [rng.random() < .5 for _ in range(3)]
        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]
        if flips[1]: lr,hr = lr[::-1],hr[::-1]
        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)
        stats = {key:low_stats[key]+high_stats[key] for key in READER_FIELDS}
        stats['crop_seconds'] += crop_seconds+time.perf_counter()-started
        return {'lr':torch.from_numpy(lr.transpose(2,0,1).copy()),
                'hr':torch.from_numpy(hr.transpose(2,0,1).copy()),
                'sample_index':sample_index, 'image_id':image_id,
                'input_profile':np.asarray([stats[key] for key in READER_FIELDS],dtype=np.float64)}
'''

PAYLOAD = '''def checkpoint_payload(state=None):
    current = STATE if state is None else state
    return {'kind':CONFIG['kind'],'config':CONFIG,'catalog_sha256':CATALOG_SHA,
        'reference':REFERENCE,'model':cpu_state(G),'optimizer':OPT.state_dict(),
        'scheduler':SCHEDULER.state_dict(),'rng':pack_rng(),
        'state':current, 'session_wall_seconds':time.monotonic()-SESSION_START,
        'next_sample_index':current['step']*16,'runtime':RUNTIME,
        'session_counters':session_counter_snapshot(current,SESSION_COUNTER_START,SESSION_INPUT_TOTALS)}
'''

TRAINING = '''def train_until_session_end():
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
'''


def segment(source, name):
    for node in ast.parse(source).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name==name:
            return ast.get_source_segment(source,node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.get_source_segment(source,node)
    raise ValueError(name)


def definitions(source, names):
    return '\n\n'.join(segment(source,name) for name in names)+'\n'


def render_notebook(original, root, fresh=False, source_sha=None):
    assert len(original['cells'])==19, 'Use the current 19-cell Lesson24 notebook.'
    result=copy.deepcopy(original)
    source=''.join(original['cells'][5]['source'])
    reader=(root/'tools/lesson24_reader.py').read_text(encoding='utf-8')
    counter=(root/'tools/lesson24_counters.py').read_text(encoding='utf-8')
    session=(root/'tools/lesson24_session.py').read_text(encoding='utf-8')
    counter_defs=definitions(counter,['session_counter_baseline','session_counter_snapshot'])
    reader_body=reader[reader.index('from collections import OrderedDict'):]
    dataset_source=reader+'\nimport random\nimport torch\nfrom torch.utils.data import Dataset, Sampler\n'+DATASET+'\n'+segment(source,'UpdateBatches')+'\n'
    data='\n\n'.join(['from collections import OrderedDict',segment(source,'CATALOG_SHA'),
        segment(source,'prepare_data'),segment(source,'ImageCache'),reader_body,DATASET,segment(source,'UpdateBatches')])
    data+='\n\nTRAINING_READER_SOURCE = '+repr(dataset_source)+'\n'
    data+="HR_DIR, LR_DIR = prepare_data()\nTRAIN_STORE_PATH = TEMP/'decoded_uint8'/CATALOG_SHA[:16]\nTRAIN_DATA = PairedSamples()\n"
    data+="DATA_SOURCE = {'hr':str(HR_DIR), 'lr':str(LR_DIR), 'catalog_sha256':CATALOG_SHA,\n 'identity_basis':'trusted supplied DIV2K package; no runtime content/header audit', 'training_storage':'lossless_uint8_npy_mmap_on_demand'}\n"
    data+="print('Dữ liệu sẵn sàng; cache ảnh được tạo khi training cần dùng.', HR_DIR, LR_DIR, sep='\\n',flush=True)\n"
    result['cells'][5]['source']=data.splitlines(keepends=True)
    setup=''.join(original['cells'][3]['source'])
    selector=definitions(session,['select_resume_source']).rstrip()
    if any(isinstance(n,ast.FunctionDef) and n.name=='select_resume_source' for n in ast.parse(setup).body):
        setup=setup.replace(segment(setup,'select_resume_source'),selector,1)
    else:
        setup=setup.replace('SESSION_START =',selector+'\n\nSESSION_START =',1)
    setup=setup.replace('TRAIN_CACHE_MB =','TRAIN_FALLBACK_MB =')
    setup='\n'.join(line.split('#')[0].rstrip() if line.startswith('TRAIN_FALLBACK_MB =') else line for line in setup.splitlines())+'\n'
    setup='\n'.join(line for line in setup.splitlines() if not line.startswith(('TRAIN_MEMMAP_OPEN =','CACHE_RESERVE_MB =')))+'\n'
    setup=setup.replace('VAL_CACHE_MB =', 'TRAIN_MEMMAP_OPEN = 64\nCACHE_RESERVE_MB = 1024\nVAL_CACHE_MB =',1)
    if fresh:
        setup=setup.replace(segment(setup,'RESUME_FROM'),'RESUME_FROM = None',1)
    elif (original['metadata']['lesson24'].get('execution_revision') != REVISION
          and segment(setup,'RESUME_FROM')=='RESUME_FROM = None'):
        setup=setup.replace(segment(setup,'RESUME_FROM'),"RESUME_FROM = 'auto'",1)
    if not any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED_RUN_ID'
               for t in n.targets) for n in ast.parse(setup).body):
        setup=setup.replace('NUM_WORKERS =',f'EXPECTED_RUN_ID = {repr(None if fresh else FIRST_RUN_ID)}\nNUM_WORKERS =',1)
    setup=setup.replace('# fresh: None; nối phiên: đường dẫn last.pt hoặc ZIP kết quả Lesson24',
                        "# nối phiên: 'auto' hoặc đường dẫn last.pt/ZIP; fresh: None")
    if 'SELECTED_RESUME_SOURCE =' not in setup:
        setup=setup.replace('TEMP.mkdir(parents=True, exist_ok=True)\n',
            "TEMP.mkdir(parents=True, exist_ok=True)\nSELECTED_RESUME_SOURCE = None if RESUME_FROM is None else select_resume_source(RESUME_FROM,Path('/kaggle/input'))\n",1)
    result['cells'][3]['source']=setup.splitlines(keepends=True)
    init=''.join(original['cells'][9]['source'])
    for name in ['session_counter_baseline','session_counter_snapshot']:
        if any(isinstance(n,ast.FunctionDef) and n.name==name for n in ast.parse(init).body):
            init=init.replace(segment(init,name)+'\n','',1)
    init=init.replace(segment(init,'checkpoint_payload'),PAYLOAD.rstrip(),1)
    session_defs=definitions(session,['training_loader_options'])
    for name in ['select_resume_source','training_loader_options']:
        if any(isinstance(n,ast.FunctionDef) and n.name==name for n in ast.parse(init).body):
            init=init.replace(segment(init,name)+'\n','',1)
    init=init.replace('    path = Path(path)\n    assert path.is_file(), path\n',
        "    path = select_resume_source(path,Path('/kaggle/input'))\n",1)
    init=init.replace('resume_path = resolve_resume(RESUME_FROM)',
                      'resume_path = resolve_resume(SELECTED_RESUME_SOURCE)',1)
    identity="    if EXPECTED_RUN_ID is not None and saved['state']['logical_run_id'] != EXPECTED_RUN_ID:\n        raise ValueError('Checkpoint thuộc lượt train khác; chọn Output của logical run đã chốt.')\n"
    if identity not in init:
        init=init.replace("    G.load_state_dict(saved['model'],strict=True)\n",identity+"    G.load_state_dict(saved['model'],strict=True)\n",1)
    init='\n'.join(line for line in init.splitlines() if not line.startswith(('SESSION_COUNTER_START =','SESSION_INPUT_TOTALS =')))+'\n'
    init=init.replace('TRAINING_DIRTY = False\n',
        'SESSION_COUNTER_START = session_counter_baseline(STATE)\nSESSION_INPUT_TOTALS = {key:0. for key in READER_FIELDS}\nTRAINING_DIRTY = False\n',1)
    prefix="assert RESUME_FROM is None, 'Bản phiên01 chỉ train từ đầu; không nạp checkpoint cũ.'\n"
    if init.startswith(prefix):
        init=prefix+session_defs+'\n'+counter_defs+'\n'+init[len(prefix):].lstrip('\n')
    else:
        init=session_defs+'\n'+counter_defs+'\n'+init.lstrip('\n')
    init='\n'.join(line for line in init.splitlines() if not line.startswith(("RUNTIME['execution_revision']", "RUNTIME['train_cache_MB_per_worker']", "RUNTIME['training_reader']", "RUNTIME['reader_", "RUNTIME['num_workers']", "RUNTIME['execution_", "(RUN/'source_training_reader.py')", "(RUN/'source_execution.py')", 'EXECUTION_SOURCE =')))+'\n'
    inference=''.join(original['cells'][11]['source'])
    for name,replacement in [('tiled',TILED),('lp_distance_on',LP_DISTANCE_ON),('lp_distance',LP_DISTANCE)]:
        inference=inference.replace(segment(inference,name),replacement.rstrip(),1)
    result['cells'][11]['source']=inference.splitlines(keepends=True)
    validation=''.join(original['cells'][13]['source'])
    validation=validation.replace('            sr=raw[0].clamp(0,1).permute(1,2,0).numpy()\n            lp=lp_distance(hr,sr)\n',
        '            sr_tensor=raw.clamp_(0,1)\n            sr=sr_tensor[0].permute(1,2,0).cpu().numpy()\n            lp=lp_distance(hr,sr,sr_tensor)\n            del raw,sr_tensor\n',1)
    if '            with torch.inference_mode():\n                sr_tensor=raw.clamp_(0,1)' not in validation:
        validation=validation.replace('            sr_tensor=raw.clamp_(0,1)\n            sr=sr_tensor[0].permute(1,2,0).cpu().numpy()',
            '            with torch.inference_mode():\n                sr_tensor=raw.clamp_(0,1)\n                sr=sr_tensor[0].permute(1,2,0).cpu().numpy()',1)
    result['cells'][13]['source']=validation.splitlines(keepends=True)
    training=TRAINING.replace('RUN_LONG_TRAINING = False',segment(''.join(original['cells'][15]['source']),'RUN_LONG_TRAINING'),1)
    execution_source=session+'\n'+inference+'\n'+validation+'\n'+training
    runtime=f"RUNTIME['execution_revision']={REVISION!r}\nRUNTIME['training_reader']='uint8_npy_mmap_on_demand_v1'\nRUNTIME['num_workers']=NUM_WORKERS\nRUNTIME['reader_max_open']=TRAIN_MEMMAP_OPEN;RUNTIME['reader_fallback_MB']=TRAIN_FALLBACK_MB\nRUNTIME['reader_reserve_MB']=CACHE_RESERVE_MB;RUNTIME['validation_cache_MB']=VAL_CACHE_MB\nRUNTIME['reader_profile_fields']=list(READER_FIELDS)\nRUNTIME['reader_source_sha256']=hashlib.sha256(TRAINING_READER_SOURCE.encode()).hexdigest()\n(RUN/'source_training_reader.py').write_text(TRAINING_READER_SOURCE,encoding='utf-8')\n"
    runtime+='EXECUTION_SOURCE = '+repr(execution_source)+'\n'
    runtime+="RUNTIME['execution_source_sha256']=hashlib.sha256(EXECUTION_SOURCE.encode()).hexdigest()\nRUNTIME['execution_policy']={'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,'precision':CONFIG['precision'],'prefetch_factor':2,'loader_rng':'dedicated_cpu','resume_source':None if resume_path is None else str(resume_path)}\n(RUN/'source_execution.py').write_text(EXECUTION_SOURCE,encoding='utf-8')\n"
    init=init.replace("json_write(RUN/'split.json',SPLIT);json_write(RUN/'runtime.json',RUNTIME)",runtime+"json_write(RUN/'split.json',SPLIT);json_write(RUN/'runtime.json',RUNTIME)",1)
    result['cells'][9]['source']=init.splitlines(keepends=True)
    result['cells'][15]['source']=training.splitlines(keepends=True)
    result['metadata']['lesson24']['execution_revision']=REVISION
    if fresh:
        result['metadata']['handoff']['source_sha256']=source_sha
        result['metadata']['handoff']['execution_revision']=REVISION
    for i,cell in enumerate(result['cells']):
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),f'cell{i}','exec')
            assert cell.get('outputs')==original['cells'][i].get('outputs')
            assert cell.get('execution_count')==original['cells'][i].get('execution_count')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    paths=[root/'lesson_24_msrresnet_baseline_kaggle.ipynb',root/'deliverables/kaggle/lesson24_session01_fresh.ipynb']
    main_sha=None
    for index,path in enumerate(paths):
        original=json.loads(path.read_text(encoding='utf-8'))
        result=render_notebook(original,root,fresh=index==1,source_sha=main_sha)
        text=json.dumps(result,ensure_ascii=False,indent=1)+'\n'
        if args.check:
            assert text==path.read_text(encoding='utf-8'),f'Reader notebook drift: {path}'
        else:
            path.write_text(text,encoding='utf-8',newline='\n')
        if index==0:
            main_sha=hashlib.sha256(text.encode()).hexdigest()
            replacement=root/'deliverables/kaggle/lesson24_section02_replacement.txt'
            data=''.join(result['cells'][5]['source'])
            if args.check:assert replacement.read_text(encoding='utf-8')==data
            else:replacement.write_text(data,encoding='utf-8',newline='\n')
    print('Reader, session counters and both notebooks are synchronized.')


if __name__=='__main__':
    main()
