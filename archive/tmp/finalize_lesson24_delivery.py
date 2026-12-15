import ast
import hashlib
import json
from pathlib import Path

path=Path('lesson_24_msrresnet_baseline_kaggle.ipynb')
nb=json.loads(path.read_text(encoding='utf-8'))
assert all(not c.get('outputs') and c.get('execution_count') is None for c in nb['cells'] if c['cell_type']=='code')
setup=''.join(nb['cells'][3]['source']).replace("DEVICE = torch.device('cuda:0')", "torch.set_default_dtype(torch.float32)\nDEVICE = torch.device('cuda:0')")
nb['cells'][3]['source']=setup.splitlines(keepends=True)
loop=''.join(nb['cells'][17]['source']).replace("    except BaseException:\n        print('Đã ngắt.",
    "    except BaseException:\n        TRAINING_DIRTY=True  # mọi lỗi/ngắt bất ngờ: chỉ tiếp tục sau restart/resume last đã commit\n        print('Đã ngắt.")
nb['cells'][17]['source']=loop.splitlines(keepends=True)
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),path.name,'exec')
path.write_bytes((json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf-8'))
report_path=Path('outputs/code_audit/lesson24_static_delivery_audit.json')
report=json.loads(report_path.read_text(encoding='utf-8'))
report['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
report['checks']['unexpected_interruption_policy']='always restart/resume committed last after unexpected exception'
report_path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
import nbformat
nbformat.validate(nbformat.read(path,as_version=4))
print('Final notebook JSON/schema/compile validated; cells were not executed.')
