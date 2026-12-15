"""Final static audit; does not import torch or execute any notebook cell."""
import ast
import hashlib
import json
import re
from pathlib import Path
import nbformat

path=Path('lesson_24_msrresnet_baseline_kaggle.ipynb')
nb=json.loads(path.read_text(encoding='utf-8'))
assert all(not c.get('outputs') and c.get('execution_count') is None
           for c in nb['cells'] if c['cell_type']=='code')
for c in nb['cells']:
    if c['cell_type']!='code': continue
    s=''.join(c['source'])
    s=s.replace("'state':STATE if state is None else state,",
                "'state':STATE if state is None else state, 'session_wall_seconds':time.monotonic()-SESSION_START,")
    c['source']=s.splitlines(keepends=True)
    compile(s,path.name,'exec')
path.write_bytes((json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf-8'))
nbformat.validate(nbformat.read(path,as_version=4))

model_ast=ast.parse(''.join(nb['cells'][7]['source']))
actual={x.name:ast.dump(x,include_attributes=False) for x in model_ast.body
        if isinstance(x,(ast.ClassDef,ast.FunctionDef))}
sources={
    'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/arch_util.py':
        ['default_init_weights','make_layer','ResidualBlockNoBN'],
    'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/srresnet_arch.py':['MSRResNet'],
    'outputs/research/srresnet_survey_20261116/basicsr_historical_lr_scheduler.py':
        ['get_position_from_periods','CosineAnnealingRestartLR'],
}
for file,names in sources.items():
    for node in ast.parse(Path(file).read_text(encoding='utf-8').replace('arch_util.','')).body:
        if getattr(node,'name',None) in names:
            assert actual[node.name]==ast.dump(node,include_attributes=False),node.name
source_text=''.join(nb['cells'][7]['source'])
setup=ast.parse(''.join(nb['cells'][3]['source']))
impl_sha=next(x.value.value for x in setup.body if isinstance(x,ast.Assign)
              and any(isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant)
                      and t.slice.value=='implementation_sha256' for t in x.targets))
assert impl_sha==hashlib.sha256(source_text.encode()).hexdigest()
flags=[x.value.value for c in nb['cells'] if c['cell_type']=='code'
       for x in ast.parse(''.join(c['source'])).body if isinstance(x,ast.Assign)
       and any(isinstance(t,ast.Name) and t.id=='RUN_LONG_TRAINING' for t in x.targets)]
assert flags==[False],flags

files=['AGENTS.md','PROGRESS.md','plainning.md','TEACHING_GUIDE.md','README.md',
       'docs/MODELS.md','docs/PROJECT_REQUIREMENTS.md','docs/decisions/README.md',
       'docs/decisions/2026-11-16-srresnet-baseline-rebuild.md',
       'docs/decisions/2026-11-16-official-project-requirements.md',
       'docs/experiments/lesson24-msrresnet-baseline.md',
       'docs/research/2026-11-16-srresnet-div2k-x4-survey.md']
missing=[]
for file in files:
    p=Path(file);text=p.read_text(encoding='utf-8')
    if p.parent==Path('.'): assert len(text.splitlines())<200
    for href in re.findall(r'\]\((<[^>]+>|[^)]+)\)',text):
        href=href.strip('<>')
        if href.startswith(('http://','https://','#')): continue
        target=Path(href) if re.match(r'^[A-Za-z]:[/\\]',href) else p.parent/href.split('#')[0]
        if not target.exists():missing.append((file,href))
assert not missing,missing
audit=Path('outputs/code_audit/lesson24_static_delivery_audit.json')
report=json.loads(audit.read_text(encoding='utf-8'))
report['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
report['checks'].update({'source_implementation_hash_matches':True,'training_long_default_off':True,
    'local_doc_links_and_root_line_limits':True,'code_cells':sum(c['cell_type']=='code' for c in nb['cells'])})
audit.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
print(json.dumps(report,ensure_ascii=False,indent=2))
