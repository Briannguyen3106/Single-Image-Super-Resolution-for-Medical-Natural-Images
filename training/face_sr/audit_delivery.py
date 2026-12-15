"""Check the shipped notebook and offline bundle; no pretrained forward or optimizer step."""
import ast
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    import nbformat
    import torch
    torch.set_num_threads(2)
    notebook=HERE/'srgan_face_finetune_kaggle.ipynb'
    nb=nbformat.read(notebook,as_version=4);nbformat.validate(nb)
    cells=[c for c in nb.cells if c.cell_type=='code']
    embedded=None
    for cell in cells:
        assert cell.execution_count is None and cell.outputs==[]
        tree=ast.parse(cell.source)
        for n in tree.body:
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCES' for t in n.targets):
                embedded=ast.literal_eval(n.value)
    assert embedded
    for name,content in embedded.items():
        assert content==(HERE/name).read_text('utf-8'),name
        if name.endswith('.py'):ast.parse(content,filename=name)
    ready=json.loads((HERE/'assets_ready.json').read_text('utf-8'))
    archive=ROOT/ready['input_zip']
    assert sha(archive)==ready['sha256']
    with ZipFile(archive) as z:
        manifest=json.loads(z.read('face_sr_manifest.json'))
        assert manifest['strict_model_loads_passed'] and not manifest['forward_executed']
        for name,info in manifest['files'].items():
            assert z.getinfo(name).file_size==info['bytes'],name
            with z.open(name) as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            assert actual==info['sha256'],name
        assert len([n for n in z.namelist() if n.startswith('evaluation/')])==200
        # Exercise strict VGG/LPIPS loading without using a model forward.
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            selected=[n for n in z.namelist() if n.startswith('vendor/') or n in
                      ['vgg19_block3.pth','alexnet_features.pt','lpips_alex_v01.pth']]
            for name in selected:
                target=folder/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
            sys.path.insert(0,str(HERE));sys.path.insert(0,str(folder/'vendor'))
            from face_models import VGGFeatures,load_lpips
            vgg=VGGFeatures(folder/'vgg19_block3.pth');metric=load_lpips(folder)
            assert not any(p.requires_grad for p in vgg.parameters())
            assert not any(p.requires_grad for p in metric.parameters())
            del vgg,metric
    # Tensor-only contracts: no pretrained model forward, no optimizer step.
    result=subprocess.run([sys.executable,'-X','utf8',str(HERE/'test_face_recipe.py')],
        cwd=ROOT,capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (HERE/'tests.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    assert result.returncode==0,'See training/face_sr/tests.log'
    report={'status':'passed','notebook':str(notebook.relative_to(ROOT)),
        'notebook_sha256':sha(notebook),'code_cells_parsed':len(cells),'embedded_sources_match':True,
        'offline_asset_members_sha256_checked':len(manifest['files']),'input_zip_sha256':ready['sha256'],
        'input_zip_bytes':archive.stat().st_size,'official_validation_pairs':100,
        'FAN68_FAN98_strict_loaded':True,'VGG_LPIPS_strict_loaded':True,
        'tensor_contract_tests':10,'notebook_cells_executed':False,
        'pretrained_model_forward_executed':False,'training_executed':False,'T4_runtime_verified':False}
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    delivery=json.loads((HERE/'delivery.json').read_text('utf-8'));delivery['audit']=report
    (HERE/'delivery.json').write_text(json.dumps(delivery,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    with (HERE/'audit.log').open('w',encoding='utf-8') as log:
        with redirect_stdout(log),redirect_stderr(log):report=main()
    print(json.dumps(report))
