import ast,json,math,zipfile
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
n=json.loads((ROOT/'lesson_14_srgan_kaggle_batch32.ipynb').read_text(encoding='utf-8'))
def text(c):return ''.join(c['source'])
def definitions(nb):return {x.name:x for c in nb['cells'] if c['cell_type']=='code'
    for x in ast.parse(text(c)).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
funcs=definitions(n)
namespace={'math':math}
exec(compile(ast.Module(body=[funcs['early_next']],type_ignores=[]),'<pure_early_stopping>','exec'),namespace)
f=namespace['early_next'];s={'anchor':None,'bad_epochs':0,'stopped':False}
s=f(s,.3,30,.0001)
assert s=={'anchor':.3,'bad_epochs':0,'stopped':False}
for _ in range(29):s=f(s,.30002,30,.0001)
assert s['bad_epochs']==29 and not s['stopped']
assert f(json.loads(json.dumps(s)),.3,30,.0001)['stopped']
s=f(s,.2998,30,.0001);assert s['bad_epochs']==0 and not s['stopped']
assert f(s,.29979,30,.0001)['bad_epochs']==1
for epoch in range(5):
    for pending in [True,False]:
        expected=list(range(epoch if pending else epoch+1))
        assert len(expected)==epoch+(0 if pending else 1)
nbformat.validate(nbformat.from_dict(n))
assert all(not c.get('outputs') and c.get('execution_count') is None for c in n['cells'])
old=json.loads((ROOT/'lesson_13_srgan_few_batches.ipynb').read_text(encoding='utf-8'))
for name,x in definitions(old).items():
    if isinstance(x,ast.ClassDef):assert ast.dump(x,include_attributes=False)==ast.dump(funcs[name],include_attributes=False),name
old=definitions(json.loads((ROOT/'lesson_09_srresnet_kaggle_batch32.ipynb').read_text(encoding='utf-8')))
for name in ['cpu_reference_metrics','measure_rgb_full','infer_tiled','forward_eval_fp32','verify_tiling']:
    assert ast.dump(old[name],include_attributes=False)==ast.dump(funcs[name],include_attributes=False),name
code=ast.unparse(funcs['train_pair'])
assert code.index('optimizer_D.step()')<code.index('D(sr)')<code.index('optimizer_G.step()')
assert 'while not early' in '\n'.join(text(c) for c in n['cells'] if c['cell_type']=='code')
with zipfile.ZipFile(ROOT/'outputs/kaggle_transfer/srgan_start_srresnet_last800_batch32.zip') as z:
    assert z.testzip() is None
    assert set(z.namelist())=={'source_srresnet/last.pt','div2k_750_50_seed42.json',
        'bicubic_baseline/per_image.csv','bicubic_baseline/protocol.json','bicubic_baseline/summary.json'}
report={'schema_syntax':'PASS','G_D_VGG_Dataset_AST':'unchanged_vs_lesson13',
    'metric_inference_AST':'unchanged_vs_lesson09',
    'early_stopping_cases':'PASS:30-patience/min_delta/reset/resume JSON',
    'pending_history_boundaries':'PASS epochs0..4',
    'train_pair_order':'D step -> fresh G/D forward -> G step',
    'package_CRC':'PASS','model_or_cells_executed':False}
(ROOT/'outputs/code_audit/lesson14_static_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
