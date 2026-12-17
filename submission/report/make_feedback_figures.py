"""Render held-out qualitative panels and summarize saved face evaluation evidence."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
sys.path.insert(0, str(ROOT))
from local_sr.inference import SRRunner

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def natural():
    data = ROOT / 'data/DIV2K'
    # Select content regions on the LR image, not from which method looks best.
    cases = [('0846', 224, 108, 'Building edges'), ('0805', 312, 128, 'Animal fur'),
             ('0891', 48, 176, 'Small signage'), ('0821', 180, 100, 'Geometric pattern')]
    models = {m: SRRunner(method=m) for m in ('srresnet', 'srgan')}
    face_model=SRRunner(method='srgan_face50k')
    cols = ('LR (nearest)', 'Bicubic', 'SRResNet', 'SRGAN', 'HR')
    fig, axes = plt.subplots(4, 5, figsize=(10.0, 8.65), dpi=220)
    fig.subplots_adjust(left=.018, right=.99, top=.956, bottom=.045, wspace=.035, hspace=.17)
    retention, ret_axes=plt.subplots(2,6,figsize=(10,3.9),dpi=220)
    retention.subplots_adjust(left=.01,right=.99,top=.91,bottom=.08,wspace=.04,hspace=.25)
    records = []
    for r, (identifier, x, y, label) in enumerate(cases):
        lp = data / 'DIV2K_valid_LR_bicubic/X4' / f'{identifier}x4.png'
        hp = data / 'DIV2K_valid_HR' / f'{identifier}.png'
        with Image.open(lp) as im: low = im.convert('RGB')
        with Image.open(hp) as im: high = im.convert('RGB')
        side, halo = 64,48
        assert x+side<=low.width and y+side<=low.height
        x0,y0=max(0,x-halo),max(0,y-halo)
        x1,y1=min(low.width,x+side+halo),min(low.height,y+side+halo)
        context=low.crop((x0,y0,x1,y1))
        box=(4*(x-x0),4*(y-y0),4*(x+side-x0),4*(y+side-y0))
        ref=high.crop((4*x,4*y,4*(x+side),4*(y+side)))
        panel=[low.crop((x,y,x+side,y+side)).resize((256,256),Image.Resampling.NEAREST),
               context.resize((context.width*4,context.height*4),Image.Resampling.BICUBIC).crop(box)]
        for model in models.values():
            panel.append(model.run(context,lambda *_:None).crop(box))
        panel.append(ref)
        adapted=face_model.run(context,lambda *_:None).crop(box)
        for j,(im,title) in enumerate(zip([panel[3],adapted,ref],['SRGAN','SRGAN-Face','HR'])):
            ax=ret_axes[r//2,(r%2)*3+j];ax.imshow(im,interpolation='nearest');ax.axis('off')
            if r//2==0:ax.set_title(title,fontsize=9,fontweight='semibold')
            if j==0:ax.text(0,-.055,f'{identifier} | {label}',transform=ax.transAxes,fontsize=8,va='top',color='#334155')
        # Retain actual pixels in the figure without interpolation during display.
        for j,im in enumerate(panel):
            axes[r,j].imshow(im,interpolation='nearest'); axes[r,j].axis('off')
            if r==0: axes[r,j].set_title(cols[j],fontsize=11,fontweight='semibold',pad=5)
        axes[r,0].text(0,-.045,f'{identifier} | {label}',transform=axes[r,0].transAxes,
                       ha='left',va='top',fontsize=9,color='#334155')
        records.append({'id':identifier,'label':label,'lr_box':[x,y,x+side,y+side],
                        'hr_box':[4*x,4*y,4*(x+side),4*(y+side)],'context_lr_box':[x0,y0,x1,y1],
                        'lr_sha256':sha(lp),'hr_sha256':sha(hp),
                        'crop_mae_uint8': {m:float(np.mean(np.abs(np.asarray(im,dtype=float)-np.asarray(ref,dtype=float)))/255)
                                             for m,im in zip((*cols[1:4],'SRGAN-Face'),[*panel[1:4],adapted])}})
    out=REPORT/'figures/div2k_qualitative.png'
    fig.savefig(out,dpi=220,facecolor='white'); plt.close(fig)
    ret_out=REPORT/'figures/face_div2k_retention.png'
    retention.savefig(ret_out,dpi=220,facecolor='white'); plt.close(retention)
    meta={'protocol':'Fixed content-based LR crops, RGB PNG, learned inference with 48 LR pixel context; equal-size 256px display; outputs clamped/rounded uint8 like the web. Not image-level metrics.',
          'models':{m:sha(v.spec['checkpoint']) for m,v in {**models,'srgan_face50k':face_model}.items()},'cases':records,'figure_sha256':sha(out),
          'face_retention_figure_sha256':sha(ret_out)}
    dest=ROOT/'submission/results/evaluation/div2k_qualitative.json'
    dest.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')


def faces():
    p=ROOT/'submission/results/face50k'
    run=next((ROOT/'outputs/runs/face_sr/45341c03c2e84c50ca440e91').rglob('selection_0050000.json')).parent
    files={'SRGAN':p/'baseline_final_test/face_per_case.csv',
           'SRGAN-Face (20k)':run/'evaluation/parent20k_final_test/face_per_case.csv',
           'SRGAN-Face (50k)':p/'best_final_test/face_per_case.csv'}
    values={k:{int(r['id']):r for r in csv.DictReader(v.open(encoding='utf8',newline=''))} for k,v in files.items()}
    assert all(len(rows)==5000 for rows in values.values())
    assert all(set(rows)==set(values['SRGAN']) for rows in values.values())
    stats={}
    for k,rows in values.items():
        valid=[r for r in rows.values() if r['face_nme'] not in ('','None')]
        stats[k]={'n_cases':len(rows),'n_geometry_evaluable':len(valid),
                  'mean_hr_point_coverage':float(np.mean([float(r['hr_point_coverage']) for r in rows.values()])),
                  'mean_sr_point_failure_rate':float(np.mean([float(r['sr_point_failure_rate']) for r in valid])),
                  'n_faces_with_any_failed_sr_point':sum(float(r['sr_point_failure_rate'])>0 for r in valid),
                  'n_failed_sr_points':sum(round(float(r['sr_point_failure_rate'])*sum(int(r[f'{g}_hr_points']) for g in ('eyes','nose','mouth'))) for r in valid),
                  'n_valid_hr_points':sum(sum(int(r[f'{g}_hr_points']) for g in ('eyes','nose','mouth')) for r in valid),
                  'source_sha256':sha(files[k])}
    a,b=values['SRGAN'],values['SRGAN-Face (50k)']
    deltas={i:float(b[i]['face_nme'])-float(a[i]['face_nme']) for i in a}
    # Most degraded NME among the fixed 80 previews, not worst among all 5000.
    preview_dir=run/'evaluation/best_final_test/previews'
    previews={int(f.stem.split('_')[0]):f for f in preview_dir.glob('*.png')}
    identifier=max(previews.keys(),key=lambda i:deltas[i])
    preview=previews[identifier]
    # Preserve the saved LR, base, adapted, and HR pixels as recorded; replace
    # the tiny training-preview labels with legible typeset labels.
    out=REPORT/'figures/face_failure_case.png'
    with Image.open(preview) as im:
        im=im.convert('RGB'); n=im.width//4
        fig,axes=plt.subplots(1,4,figsize=(7.5,2.0),layout='constrained')
        for j,(ax,label) in enumerate(zip(axes,['LR (nearest)','SRGAN','SRGAN-Face','HR'])):
            ax.imshow(im.crop((j*n,18,(j+1)*n,18+n)),interpolation='nearest')
            ax.set_title(label,fontsize=10); ax.axis('off')
        fig.savefig(out,dpi=220,facecolor='white'); plt.close(fig)
    hist=REPORT/'figures/face_nme_delta.pdf'
    fig,ax=plt.subplots(figsize=(7.4,2.65),layout='constrained')
    arr=np.array(list(deltas.values())); bins=np.linspace(-.10,.07,69)
    ax.hist(np.maximum(arr,-.10),bins=bins,color='#3C715F',edgecolor='white',linewidth=.2)
    ax.axvline(0,color='#923E38',linestyle='--',linewidth=1.2)
    ax.set(xlabel='Paired face NME difference (SRGAN-Face − SRGAN)',ylabel='Number of faces')
    ax.text(.03,.94,f'Leftmost bin includes {int((arr<-.10).sum())} values below −0.10',transform=ax.transAxes,fontsize=8,va='top')
    ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.2)
    fig.savefig(hist); plt.close(fig)
    meta={'case_counts':stats,'nme_delta':{'n_pairs':len(deltas),'improved':int((arr<0).sum()),
                    'worsened':int((arr>0).sum()),'unchanged':int((arr==0).sum()),'mean':float(arr.mean()),
                    'min':float(arr.min()),'max':float(arr.max())},
          'failure_preview':{'id':identifier,'lr_size':int(b[identifier]['lr_size']),
                             'baseline_nme':float(a[identifier]['face_nme']),'adapted_nme':float(b[identifier]['face_nme']),
                             'selection':'greatest NME increase among 80 saved fixed preview IDs',
                             'source_sha256':sha(preview),'figure_sha256':sha(out)},'delta_figure_sha256':sha(hist)}
    (p/'feedback_case_statistics.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    natural()
    faces()
