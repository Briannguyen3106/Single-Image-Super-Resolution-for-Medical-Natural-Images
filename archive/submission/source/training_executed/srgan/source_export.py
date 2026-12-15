def export_committed_bundle():
    checkpoint = RUN/'last.pt'
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['kind'] != CONFIG['kind'] or saved['config'] != CONFIG:
        raise ValueError('last.pt trên đĩa khác recipe.')
    committed = saved['state']
    assert saved['scheduler_g']['last_epoch'] == saved['scheduler_d']['last_epoch'] == committed['step']
    assert saved['next_sample_index'] == committed['step']*CONFIG['batch_size']
    sync_metadata(committed)
    json_write(RUN/'runtime.json', saved['runtime'])
    json_write(RUN/'bundle_manifest.json', {'kind':CONFIG['kind'], 'last_sha256':file_sha256(checkpoint),
        'logical_run_id':committed['logical_run_id'], 'step':committed['step'],
        'pending_validation':committed['pending_validation'], 'next_sample_index':saved['next_sample_index']})
    exports = ROOT/'exports'
    exports.mkdir(parents=True, exist_ok=True)
    destination = exports/f"lesson25_{committed['logical_run_id'][:8]}_u{committed['step']:07d}_{uuid4().hex[:8]}.zip"
    del saved
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(RUN.rglob('*')):
            if path.is_file() and not path.name.endswith(('.tmp','.part')):
                archive.write(path,path.relative_to(RUN).as_posix())
    print('Gói Output:',destination,'| update:',committed['step'],'| pending:',committed['pending_validation'])
    print('Tải ZIP từ Output. Không dùng best.pt inference để resume.')
    from IPython.display import FileLink,display
    display(FileLink(str(destination)))
    return destination

BUNDLE_PATH = export_committed_bundle()
