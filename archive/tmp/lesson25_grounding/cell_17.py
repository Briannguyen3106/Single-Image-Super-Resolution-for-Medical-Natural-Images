def export_committed_bundle():
    global BEST_FILE_STEP
    checkpoint=RUN/'last.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['config']==CONFIG and saved['kind']==CONFIG['kind']
    state=saved['state']
    assert saved['scheduler']['last_epoch']==state['step']
    assert saved['next_sample_index']==state['step']*16
    json_write(RUN/'history.json',state['history'])
    json_write(RUN/'status.json',{'step':state['step'],'pending_validation':state['pending_validation'],
                                'logical_run_id':state['logical_run_id']})
    if state['best'] is not None and (BEST_FILE_STEP != state['best']['step'] or not (RUN/'best.pt').is_file()):
        atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,**state['best']},RUN/'best.pt')
        BEST_FILE_STEP = state['best']['step']
    digest=hashlib.sha256()
    with checkpoint.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            digest.update(chunk)
    json_write(RUN/'bundle_manifest.json',{'kind':CONFIG['kind'],'last_sha256':digest.hexdigest(),
        'logical_run_id':state['logical_run_id'],'step':state['step'],
        'pending_validation':state['pending_validation'],'next_sample_index':saved['next_sample_index']})
    del saved
    exports=ROOT/'exports';exports.mkdir(parents=True,exist_ok=True)
    target=exports/f"lesson24_{state['logical_run_id'][:8]}_u{state['step']:07d}_{uuid4().hex[:8]}.zip"
    print('Đang đóng gói checkpoint/log/preview...',flush=True)
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(RUN.rglob('*')):
            if p.is_file() and not p.name.endswith(('.tmp','.part')):
                z.write(p,p.relative_to(RUN).as_posix())
    print('Gói nối phiên:',target,'| update:',state['step'],'| pending:',state['pending_validation'])
    print(f'Dung lượng ZIP: {target.stat().st_size/1e6:.1f}MB. Tải file trong Output.')
    from IPython.display import FileLink,display
    display(FileLink(str(target)))
    return target

BUNDLE_PATH=export_committed_bundle()
