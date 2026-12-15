"""Move retired work into one archive using checked, same-volume directory renames."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'archive'


def plan():
    paths=[]
    def add(value):
        p=ROOT/value
        if p.exists():paths.append(p)
    for p in ROOT.glob('lesson_*'):
        if not p.name.startswith(('lesson_24_','lesson_25_')):paths.append(p)
    for value in ['test.ipynb','training','data/text_sr','tmp','submission',
                  'requirements-gfpgan.txt','setup_gfpgan.cmd','setup_codeformer.cmd',
                  'local_sr/experimental_static','local_sr/codeformer.py','local_sr/codeformer_assets.py',
                  'local_sr/face_assets.py','local_sr/face_region.py','local_sr/face_restore.py','local_sr/static/face_selection.js',
                  'outputs/datasets','outputs/pretrained','outputs/research','outputs/notebook_backups',
                  'outputs/kaggle_transfer','outputs/phase_01_bicubic','outputs/visualizations',
                  'outputs/srgan_reference_basicsr','outputs/srgan_reference_tensorlayer',
                  'outputs/runs/text_sr','outputs/runs/text_sr_v2','outputs/evaluation/smoke_20261210',
                  'docs/decisions','docs/experiments','docs/history','docs/references','docs/research','docs/runs',
                  'deliverables/kaggle/text_sr_srgan145k_input.zip','deliverables/kaggle/text_sr_v2_inputs.zip',
                  'deliverables/kaggle/lesson24_section02_replacement.txt']:
        add(value)
    for p in (ROOT/'outputs').glob('lesson_*'):paths.append(p)
    for p in (ROOT/'outputs/code_audit').iterdir():
        if not p.name.startswith(('lesson24_','lesson25_')):paths.append(p)
    for p in (ROOT/'outputs/local_web_validation').iterdir():
        if p.name not in {'before_after_20261210','final_scope_20261211','touchpad_20261210','srgan145k'}:paths.append(p)
    for p in (ROOT/'docs/reviews').iterdir():
        if p.name!='2026-12-10-final-evaluation.md':paths.append(p)
    for p in (ROOT/'tools').glob('*.py'):
        if any(s in p.name for s in ['text_sr','text_finetune','hiertext','codeformer','gfpgan']) or p.name=='audit_local_web_cat.py':paths.append(p)
    for p in (ROOT/'tests').iterdir():
        if p.is_file() and any(s in p.name for s in ['text_','hiertext','gfpgan','codeformer','face_']):paths.append(p)
    unique=sorted(set(paths),key=lambda p:(len(p.parts),str(p)))
    selected=[]
    for p in unique:
        if not any(p.is_relative_to(parent) for parent in selected):selected.append(p)
    return [{'source':p.relative_to(ROOT).as_posix(),'destination':('archive/'+p.relative_to(ROOT).as_posix()),
             'kind':'directory' if p.is_dir() else 'file'} for p in selected]


def main(apply):
    journal=ARCHIVE/'organization_manifest.json'
    previous=json.loads(journal.read_text('utf-8')) if journal.exists() else None
    entries=previous['entries'] if previous else plan();resolved=[]
    assert ARCHIVE.resolve().is_relative_to(ROOT.resolve())
    # Check every absolute source/target before moving any directory.
    for entry in entries:
        src=ROOT/entry['source'];dst=ROOT/entry['destination']
        if previous and entry['source'] in previous['completed']:continue
        assert src.resolve().is_relative_to(ROOT.resolve()) and src!=ROOT and not src.is_symlink(),src
        assert dst.resolve().is_relative_to(ARCHIVE.resolve()),dst
        assert not dst.exists() or (previous and src.is_dir() and dst.is_dir()),dst
        resolved.append((src,dst))
    if not apply:
        print(json.dumps({'planned_moves':len(entries),'moves':entries},ensure_ascii=False));return
    ARCHIVE.mkdir(exist_ok=True)
    snapshot=ARCHIVE/'snapshots_before_cleanup'
    for name in ['README.md','PROGRESS.md','plainning.md','docs/MODELS.md','docs/OUTPUTS.md','docs/LOCAL_WEB.md',
                 'docs/WORKSPACE_MAP.md','docs/REPORT_SLIDES_PLAN.md','local_sr/app.py','tests/test_local_sr_main_scope.py',
                 'tools/build_submission.py','tools/render_evaluation.py','tools/evaluation_documentation.py']:
        src=ROOT/name;dst=snapshot/name
        if previous and dst.exists():continue
        assert not dst.exists(),dst
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    receipt=previous or {'date_utc':datetime.now(timezone.utc).isoformat(),'operation':'same-volume rename; no file content changed',
             'root':str(ROOT),'archive':str(ARCHIVE),'entries':entries,'completed':[],'deleted_files':0}
    def relocate(src,dst):
        assert src.resolve().is_relative_to(ROOT.resolve()) and dst.resolve().is_relative_to(ARCHIVE.resolve())
        try:src.rename(dst)
        except OSError:
            if not src.is_dir():raise
            # Windows can keep a process working directory open. Move its files
            # without stopping that process; leave only the locked empty shell.
            dst.mkdir(parents=True,exist_ok=True)
            for child in list(src.iterdir()):relocate(child,dst/child.name)
            try:src.rmdir()
            except OSError:
                if any(p.is_file() for p in src.rglob('*')):raise
    for entry in entries:
        if entry['source'] in receipt['completed']:continue
        src=ROOT/entry['source'];dst=ROOT/entry['destination']
        dst.parent.mkdir(parents=True,exist_ok=True)
        # pathlib.rename stays on the same filesystem and preserves the full subtree.
        relocate(src,dst)
        assert dst.exists() and (not src.exists() or not any(p.is_file() for p in src.rglob('*')))
        receipt['completed'].append(entry['source'])
        journal.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ARCHIVE/'README.md').write_text('# Lưu trữ nghiên cứu\n\n'
        'Các notebook học, thử nghiệm, công cụ và kết quả cũ được gom tại đây.\n'
        'Cấu trúc bên trong giữ đường dẫn tương đối trước khi chuyển.\n'
        'Bản nộp đang dùng nằm ở `../submission/`.\n\n'
        '- `lesson_*`: bài học và notebook trước hai giai đoạn cuối.\n'
        '- `training/`, `tools/`, `tests/`: source và kiểm tra của các hướng thử nghiệm.\n'
        '- `local_sr/`: các module và giao diện thử nghiệm cũ.\n'
        '- `outputs/`: checkpoint, ZIP, log, ảnh và nghiên cứu đã lưu.\n'
        '- `docs/`: lịch sử quyết định, audit và hồ sơ các lượt cũ.\n'
        '- `submission/`: bản bàn giao trước lần sắp xếp này.\n'
        '- `snapshots_before_cleanup/`: source/tài liệu trước khi rút gọn.\n\n'
        '[Danh mục di chuyển](organization_manifest.json) ghi nguồn và đích. Không xóa dữ liệu.\n'
        'Source trong đây là snapshot lịch sử; đường dẫn trong log/manifest ghi theo thời điểm chạy.\n',encoding='utf-8')
    print(json.dumps({'moved_entries':len(entries),'archive':str(ARCHIVE),'deleted_files':0},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true')
    main(parser.parse_args().apply)
