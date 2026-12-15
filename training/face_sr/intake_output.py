"""Verify/archive existing Kaggle output and summarize recorded results. No model forward."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def load(path):return json.loads(Path(path).read_text('utf-8'))


def rows(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def mean(records,key):return math.fsum(float(r[key]) for r in records)/len(records)


def main(source):
    source=Path(source).resolve();digest=sha(source)
    with ZipFile(source) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP members')
        roots={n.split('/')[0] for n in names};assert len(roots)==1
        prefix=next(iter(roots))+'/'
        config=json.loads(z.read(prefix+'run_config.json'));run_id=config['run_id']
        assert prefix=='run_'+run_id+'/'
        manifest=json.loads(z.read(prefix+'export_manifest.json'))
        for relative,info in manifest['files'].items():
            name=prefix+relative
            assert z.getinfo(name).file_size==info['bytes'],relative
            with z.open(name) as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            assert actual==info['sha256'],relative
        assert set(names)=={prefix+n for n in manifest['files']}|{prefix+'export_manifest.json'}
        base=ROOT/'outputs/runs/face_sr'/run_id
        archives=base/'archives';archives.mkdir(parents=True,exist_ok=True)
        original=archives/source.name
        if original.exists():assert sha(original)==digest
        else:shutil.copy2(source,original)
        assert sha(original)==digest
        previous=[p for p in (base/'sessions').glob('*/intake.json') if load(p).get('archive_sha256')==digest]
        if previous:session=previous[0].parent
        else:
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            session=base/'sessions'/f'intake_{stamp}_{digest[:8]}'
        payload=session/'payload';payload.mkdir(parents=True,exist_ok=True)
        for name in names:
            relative=name[len(prefix):];target=(payload/relative).resolve()
            if not target.is_relative_to(payload.resolve()):raise ValueError('Unsafe ZIP path')
            if (z.getinfo(name).external_attr>>16)&0o170000==0o120000:raise ValueError('ZIP symlink')
            target.parent.mkdir(parents=True,exist_ok=True)
            data=z.read(name)
            if target.exists():assert target.read_bytes()==data
            else:target.write_bytes(data)
    summary=load(payload/'final_summary.json')
    assert summary['run_id']==run_id and summary['status']=='complete' and summary['step']==20000
    assert summary['training_target_reached'] and summary['final_report_complete']
    # Compare the exported code to its run signature and the delivered source snapshot.
    source_matches={}
    for name,expected in config['source_hashes'].items():
        content=(payload/'source'/name).read_text('utf-8')
        assert hashlib.sha256(content.encode()).hexdigest()==expected,name
        current=Path(__file__).parent/name
        source_matches[name]=current.is_file() and current.read_text('utf-8')==content
    all_metrics={};table=[];paired={}
    stages=[('baseline_validation',0),('update_0005000',5000),('update_0010000',10000),
            ('update_0015000',15000),('update_0020000',20000),('baseline_final_test',None),('best_final_test',None)]
    base_face=None
    for stage,step in stages:
        folder=payload/'evaluation'/stage;metric=load(folder/'complete.json')
        faces=rows(folder/'face_per_case.csv');natural=rows(folder/'natural_per_image.csv')
        assert len(faces)==5000 and len({r['id'] for r in faces})==5000
        first=65000 if 'final_test' in stage else 60000
        assert {int(r['id']) for r in faces}==set(range(first,first+5000))
        for size in [12,16,24,32]:assert sum(int(r['lr_size'])==size for r in faces)==1250
        assert len(natural)==(100 if 'final_test' in stage else 50)
        for key,value in metric['face'].items():assert abs(mean(faces,key)-value)<1e-10,(stage,key)
        for key,value in metric['natural'].items():assert abs(mean(natural,key)-value)<1e-10,(stage,key)
        if step is not None:
            selections=load(payload/f'selection_{step:07d}.json')
            table.append({'step':step,'face_nme':metric['face']['face_nme'],
                'nose_nme':metric['face']['nose_nme'],'face_LPIPS':metric['face']['LPIPS'],
                'natural_LPIPS':metric['natural']['LPIPS'],'face_PSNR':metric['face']['PSNR_dB'],
                'natural_PSNR':metric['natural']['PSNR_dB'],
                'accepted':selections['accepted'],
                'failed_checks':[k for k,v in selections['checks'].items() if not v]})
            index={(r['id'],r['lr_size']):r for r in faces}
            if step==0:base_face=index
            else:
                assert set(index)==set(base_face)
                paired[str(step)]={}
                for key in ['face_nme','nose_nme','eyes_nme','mouth_nme','LPIPS']:
                    delta=np.array([float(index[i][key])-float(base_face[i][key]) for i in index])
                    paired[str(step)][key]={'improved_cases':int((delta<0).sum()),'worse_cases':int((delta>0).sum()),
                        'unchanged_cases':int((delta==0).sum()),'mean_delta':float(delta.mean()),
                        'median_delta':float(np.median(delta))}
        all_metrics[stage]=metric
    # Checkpoints are deserialized safely on CPU; tensors compared without a forward pass.
    import torch
    torch.set_num_threads(2)
    best=torch.load(payload/'best.pt',map_location='cpu',weights_only=True)
    last=torch.load(payload/'last.pt',map_location='cpu',weights_only=True)
    original_path=ROOT/'outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt'
    assert sha(original_path)==config['source_G_sha256']
    trained=torch.load(original_path,map_location='cpu',weights_only=True)['model']
    assert set(best['model'])==set(last['model'])==set(trained)
    unchanged=all(torch.equal(v,best['model'][k]) for k,v in trained.items())
    changed=sum(not torch.equal(v,last['model'][k]) for k,v in trained.items())
    assert best['step']==0 and unchanged
    assert last['state']['step']==20000 and changed>0
    assert all(torch.isfinite(v).all() for v in last['model'].values())
    final=load(payload/'final_report.json')
    assert final['best_step']==0 and final['baseline']==final['selected']
    initial=all_metrics['baseline_validation'];candidate=all_metrics['update_0020000']
    changes={'face_NME_percent':(candidate['face']['face_nme']/initial['face']['face_nme']-1)*100,
             'nose_NME_percent':(candidate['face']['nose_nme']/initial['face']['nose_nme']-1)*100,
             'face_LPIPS_percent':(candidate['face']['LPIPS']/initial['face']['LPIPS']-1)*100,
             'natural_LPIPS_percent':(candidate['natural']['LPIPS']/initial['natural']['LPIPS']-1)*100,
             'LR12_NME_percent':(candidate['face_by_lr_size']['12']['face_nme']/initial['face_by_lr_size']['12']['face_nme']-1)*100}
    report={'run_id':run_id,'archive_sha256':digest,'archive_bytes':source.stat().st_size,
        'payload':str(payload.relative_to(ROOT)),'summary':summary,'checkpoints':{'best_step':best['step'],
        'best_identical_to_G145k':unchanged,'last_step':last['state']['step'],'changed_state_tensors':changed,
        'overflow_skips':last['state']['overflow_skips']},'recorded_validation':table,'paired':paired,
        'change_20k_vs_baseline':changes,'all_case_CSV_means_verified':True,
        'export_members_verified':len(manifest['files']),'exported_source_matches_current':source_matches,
        'final_report_warning':'Selected best is step0, so final5000face/100DIV2K results assess original G145k, not the rejected last20k.',
        'new_training_or_inference_executed':False}
    save(session/'intake.json',{'archive_sha256':digest,'archive':str(original.relative_to(ROOT)),
                              'source_path':str(source),'payload':str(payload.relative_to(ROOT)),
                              'verified_members':len(manifest['files']),'training_executed':False})
    save(session/'analysis.json',report)
    # A fixed small set of existing previews, no generated model output.
    chosen=[60000,60004,60008,60001,60005,60009]
    canvas=Image.new('RGB',(768,len(chosen)*220),'white');draw=ImageDraw.Draw(canvas)
    for row,identifier in enumerate(chosen):
        path=next((payload/'evaluation/update_0020000/previews').glob(f'{identifier:05d}_lr*.png'))
        im=Image.open(path).convert('RGB');width=im.width//4
        for col in range(4):
            panel=im.crop((col*width,18,(col+1)*width,18+width)).resize((192,192),Image.Resampling.NEAREST)
            canvas.paste(panel,(col*192,row*220+23))
        for col,label in enumerate(['LR','G145k','fine-tune20k','HR']):draw.text((col*192+4,row*220+4),label,fill='black')
        draw.text((5,row*220+210),f'FFHQ ID {identifier}',fill='black')
    canvas.save(session/'fixed_face_comparison.png')
    print(json.dumps({'session':str(session.relative_to(ROOT)),'checkpoints':report['checkpoints'],
        'changes':changes,'validation20k':table[-1],'all_source_matches':all(source_matches.values()),
        'all_CSV_means_verified':True,'new_inference':False},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path)
    main(parser.parse_args().source)
