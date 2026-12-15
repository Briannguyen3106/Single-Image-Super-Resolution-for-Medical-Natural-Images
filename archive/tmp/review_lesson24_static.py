"""Review authored notebook without running cells or creating a torch model."""
import ast
import hashlib
import json
from pathlib import Path

path=Path('lesson_24_msrresnet_baseline_kaggle.ipynb')
nb=json.loads(path.read_text(encoding='utf-8'))
assert all(c.get('execution_count') is None and not c.get('outputs')
           for c in nb['cells'] if c['cell_type']=='code'), 'Preserve any executed user notebook.'
for c in nb['cells']:
    if c['cell_type']!='code': continue
    text=''.join(c['source'])
    text=text.replace("RUN_LONG_TRAINING = False\n\nassert Path('/kaggle/input')", "\nassert Path('/kaggle/input')")
    if 'SESSION_START = time.monotonic()' in text:
        text=text.replace('TILE_CORE = 256\n', "TILE_CORE = 256\nPREVIEW_IDS = ['0007', '0518', '0575']\nPREVIEW_CROPS_HR = {'0518': [924, 384, 192, 192]}  # ID khác dùng crop giữa192\n")
    text=text.replace("if image_id=='0518': x,y,w,h=924,384,192,192", "if image_id in PREVIEW_CROPS_HR: x,y,w,h=PREVIEW_CROPS_HR[image_id]")
    text=text.replace("if image_id in ['0007','0518','0575']:", "if image_id in PREVIEW_IDS:")
    text=text.replace("assert all(p.grad is None or torch.isfinite(p.grad).all() for p in G.parameters()), 'Gradient không hữu hạn.'",
        "gradient_ok = torch.stack([torch.isfinite(p.grad).all() for p in G.parameters() if p.grad is not None]).all()\n            assert bool(gradient_ok), 'Gradient không hữu hạn.'")
    text=text.replace("need_bic=not cached_bic.is_file()\n", "need_bic=not cached_bic.is_file()\n    if not need_bic:\n        cache=json.loads(cached_bic.read_text())\n        assert cache['manifest_sha256']==MANIFEST_SHA and cache['catalog_sha256']==CATALOG_SHA\n        assert cache['config_protocol']==CONFIG['primary_protocol']\n        assert [r['image_id'] for r in cache['rows']]==SPLIT['val_ids']\n")
    ast.parse(text)
    c['source']=text.splitlines(keepends=True)

# Keep exact source copies as text in the exported run, not as executable downloaded files.
implementation=''.join(nb['cells'][7]['source'])
source_cell=''.join(nb['cells'][3]['source'])
source_cell=source_cell.replace('TOTAL = CONFIG[\'total_updates\']',
    "CONFIG['implementation_sha256'] = "+repr(hashlib.sha256(implementation.encode()).hexdigest())+"\nTOTAL = CONFIG['total_updates']")
source_cell += '\nSOURCE_IMPLEMENTATION_TEXT = '+repr(implementation)+'\n'
nb['cells'][3]['source']=source_cell.splitlines(keepends=True)
init=''.join(nb['cells'][9]['source'])
init=init.replace("(RUN/'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE,encoding='utf-8')",
    "(RUN/'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE,encoding='utf-8')\n(RUN/'source_arch_scheduler.txt').write_text(SOURCE_IMPLEMENTATION_TEXT,encoding='utf-8')")
nb['cells'][9]['source']=init.splitlines(keepends=True)

for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),path.name,'exec')  # compile only, never exec
path.write_bytes((json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf-8'))

# Source equivalence by AST, no torch import or function execution.
tree=ast.parse(implementation)
actual={n.name:ast.dump(n,include_attributes=False) for n in tree.body
        if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
checks={
    'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/arch_util.py':
        ['default_init_weights','make_layer','ResidualBlockNoBN'],
    'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/srresnet_arch.py':['MSRResNet'],
    'outputs/research/srresnet_survey_20261116/basicsr_historical_lr_scheduler.py':
        ['get_position_from_periods','CosineAnnealingRestartLR'],
}
for file,names in checks.items():
    nodes=ast.parse(Path(file).read_text(encoding='utf-8').replace('arch_util.',''))
    for node in nodes.body:
        if getattr(node,'name',None) in names:
            assert actual[node.name]==ast.dump(node,include_attributes=False),node.name

import nbformat
nbformat.validate(nbformat.read(path,as_version=4))
report={'notebook':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
    'checks':{'nbformat_schema':True,'code_cells_compile':True,'all_outputs_empty':True,
              'historical_model_helper_scheduler_ast_match':True,
              'manual_control_flow_review':'sampling/update cursor, dirty update, pending validation, commit/export'},
    'execution':{'notebook_cells':False,'model_initialization':False,'forward_backward':False,
                 'training':False,'runtime_resume_test':False,'Kaggle':False},
    'runtime_checks_for_user':['preflight real save/load at update2 vs uninterrupted4 on separate models',
        'main model unchanged after preflight','direct/tiled and tile256/64',
        'LPIPS CPU/selected backend','validation0 before update1','checkpoint/config/sampling cursor on resume']}
dest=Path('outputs/code_audit/lesson24_static_delivery_audit.json')
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
print(json.dumps(report,ensure_ascii=False,indent=2))
