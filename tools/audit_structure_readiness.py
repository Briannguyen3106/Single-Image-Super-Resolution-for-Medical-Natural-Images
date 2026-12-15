"""Saved-data audit while Kaggle trains. No torch, model inference or training."""
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'archive/outputs/datasets/hiertext_latin_x4/a99214986291da8b13b5c05bae297deeb1247054ee5a524e19cd03bc96b9117a'
V2=ROOT/'archive/outputs/runs/text_sr_v2/cd769562ded56654083a6c1b/sessions/intake_20261211T083128Z_d517f181/payload'
OUT=ROOT/'outputs/research/structure_20261213'


def read(p):return json.loads(p.read_text('utf-8'))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')
def hbin(h):
    return '<16HR(<4LR)' if h<16 else '16-23HR(4-6LR)' if h<24 else '24-31HR(6-8LR)' if h<32 else '32-63HR(8-16LR)' if h<64 else '>=64HR(>=16LR)'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    exclusions=read(DATA/'training_exclusions.json')['exclude_sample_ids']
    split_rows={};stats={};hashes={}
    for split in ['train','validation','test']:
        path=DATA/f'payload/hiertext_sr_x4/manifests/{split}.jsonl'
        raw=[json.loads(l) for l in path.read_text('utf-8').splitlines() if l]
        rows=[r for r in raw if r['sample_id'] not in set(exclusions[split])]
        assert len({r['sample_id'] for r in rows})==len(rows)
        bins={};heights=[];widths=[];char_widths=[]
        for r in rows:
            x0,y0,x1,y1=r['focus_bbox_hr_xyxy'];lr=r['focus_bbox_lr_xyxy']
            assert 0<=x0<x1<=128 and 0<=y0<y1<=128,r['sample_id']
            assert r['hr_size']==[128,128] and r['lr_size']==[32,32]
            assert all(abs(a/4-b)<1e-6 for a,b in zip([x0,y0,x1,y1],lr))
            assert r['focus_text'] and r['split']==split
            h,w=y1-y0,x1-x0;heights.append(h);widths.append(w);char_widths.append(w/len(r['focus_text']))
            bins[hbin(h)]=bins.get(hbin(h),0)+1
        stats[split]={'raw':len(raw),'excluded':len(raw)-len(rows),'usable':len(rows),
                      'source_images':len({r['source_image_id'] for r in rows}),
                      'median_focus_bbox_HR_height':median(heights),'median_focus_bbox_HR_width':median(widths),
                      'median_bbox_width_per_character_HR':median(char_widths),
                      'height_bins':bins,'ASCII_texts':sum(r['focus_text'].isascii() for r in rows)}
        split_rows[split]={r['sample_id']:r for r in rows};hashes[str(path.relative_to(ROOT))]=digest(path)
    overlaps={}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        for key in ['source_image_id','source_image_sha256']:
            count=len({r[key] for r in split_rows[a].values()} & {r[key] for r in split_rows[b].values()})
            assert count==0
            overlaps[f'{a}:{b}:{key}']=count
        count=len({r['files']['HR']['sha256'] for r in split_rows[a].values()} & {r['files']['HR']['sha256'] for r in split_rows[b].values()})
        assert count==0
        overlaps[f'{a}:{b}:exact_HR_hash']=count
    baseline=V2/'validation/u0000000';hr={}
    for p in sorted((baseline/'chunks').glob('LR_bicubic_*.json')):
        for row in read(p):
            assert row['sample_id'] not in hr
            hr[row['sample_id']]=row
    assert set(hr)==set(split_rows['validation'])
    supported=[r for r in hr.values() if r.get('hr_ocr')]
    total_chars=sum(r['hr_ocr']['characters'] for r in supported)
    cer=sum(r['hr_ocr']['edit_errors'] for r in supported)/total_chars
    expected=read(baseline/'summary.json')['LR_bicubic']['HR_recognizer_CER']
    assert abs(cer-expected)<1e-12
    strata=[]
    for label in sorted(stats['validation']['height_bins']):
        subset=[r for r in supported if hbin(split_rows['validation'][r['sample_id']]['focus_bbox_hr_xyxy'][3]-split_rows['validation'][r['sample_id']]['focus_bbox_hr_xyxy'][1])==label]
        if not subset:continue
        chars=sum(r['hr_ocr']['characters'] for r in subset)
        strata.append({'height_bin':label,'supported_words':len(subset),'characters':chars,
                       'HR_CER':sum(r['hr_ocr']['edit_errors'] for r in subset)/chars,
                       'HR_word_accuracy':sum(r['hr_ocr']['word_error']==0 for r in subset)/len(subset)})
    with (OUT/'HR_OCR_by_height.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(strata[0]));writer.writeheader();writer.writerows(strata)
    # Six deterministic diagnostics from the existing validation predictions, not a model call.
    # Include both exact OCR and non-exact OCR for low/medium/high bbox sizes when possible.
    chosen=[]
    for low,high in [(0,24),(24,32),(32,129)]:
        for exact in [True,False]:
            candidates=[]
            for r in supported:
                data=split_rows['validation'][r['sample_id']];box=data['focus_bbox_hr_xyxy'];h=box[3]-box[1]
                if low<=h<high and (r['hr_ocr']['word_error']==0)==exact:candidates.append(r)
            if candidates:chosen.append(min(candidates,key=lambda r:hashlib.sha256(r['sample_id'].encode()).hexdigest()))
    archive=next((DATA/'archives').glob('*.zip'))
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
    except OSError:font=ImageFont.load_default()
    canvas=Image.new('RGB',(640,240*((len(chosen)+1)//2)),'white');draw=ImageDraw.Draw(canvas);examples=[]
    with ZipFile(archive) as z:
        names=z.namelist()
        for i,r in enumerate(chosen):
            record=split_rows['validation'][r['sample_id']];info=record['files']['HR']
            matches=[n for n in names if n.endswith('/'+info['path']) or n==info['path']]
            assert len(matches)==1
            raw=z.read(matches[0]);assert hashlib.sha256(raw).hexdigest()==info['sha256']
            im=Image.open(BytesIO(raw)).convert('RGB');assert im.size==(128,128)
            box=record['focus_bbox_hr_xyxy'];crop=im.crop(tuple(box));crop.thumbnail((160,128),Image.Resampling.NEAREST)
            factor=min(160/crop.width,128/crop.height)
            crop=crop.resize((max(1,round(crop.width*factor)),max(1,round(crop.height*factor))),Image.Resampling.NEAREST)
            x,y=(i%2)*320,(i//2)*240
            draw.text((x+5,y+4),'target: '+record['focus_text'],fill='black',font=font)
            draw.text((x+5,y+23),'HR OCR: '+r['hr_ocr']['prediction'],fill='black',font=font)
            draw.text((x+5,y+42),f"bbox HR height={box[3]-box[1]} / OCR exact={not bool(r['hr_ocr']['word_error'])}",fill='black',font=font)
            canvas.paste(im,(x+5,y+68));draw.rectangle((x+5+box[0],y+68+box[1],x+5+box[2],y+68+box[3]),outline='red')
            canvas.paste(crop,(x+146,y+68));draw.text((x+5,y+203),r['sample_id'][:24],fill='black',font=font)
            examples.append({'sample_id':r['sample_id'],'target':record['focus_text'],'HR_OCR':r['hr_ocr'],
                             'bbox':box,'archive_member':matches[0],'HR_image_sha256':info['sha256']})
    canvas.save(OUT/'HR_OCR_examples.png')
    source_index=[]
    paths={'LDL_loss.py':('csjliang/LDL','basicsr/losses/LDL_loss.py','master'),
           'srganArtifactsDis_model.py':('csjliang/LDL','basicsr/models/srganArtifactsDis_model.py','master'),
           'esrganArtifactsDis_model.py':('csjliang/LDL','basicsr/models/esrganArtifactsDis_model.py','master'),
           'train_Synthetic_LDL.yml':('csjliang/LDL','options/train/LDL/train_Synthetic_LDL.yml','master'),
           'tatt_super_resolution.yaml':('mjq11302010044/TATT','config/super_resolution.yaml','main'),
           'tatt_train.sh':('mjq11302010044/TATT','train_TATT.sh','main'),
           'tatt_srresnet.py':('mjq11302010044/TATT','model/srresnet.py','main'),
           'LICENSE.LDL.txt':('csjliang/LDL','LICENSE','master'),
           'LICENSE.TATT.txt':('mjq11302010044/TATT','LICENSE','main')}
    for file,(repo,path,ref) in paths.items():
        local=OUT/'sources'/file
        source_index.append({'repository':repo,'path':path,'retrieved_ref':ref,
                             'url':f'https://github.com/{repo}/blob/{ref}/{path}',
                             'local':str(local.relative_to(ROOT)),'cached_sha256':digest(local),
                             'note':'Source snapshot, not an executed implementation or a pinned repository commit.'})
    save(OUT/'sources.json',source_index)
    result={'status':'passed','split_statistics':stats,'manifest_sha256':hashes,'post_exclusion_overlap':overlaps,
            'saved_HR_OCR':{'words_supported':len(supported),'total_validation_words':len(hr),'characters':total_chars,
                            'CER':cer,'word_accuracy':sum(r['hr_ocr']['word_error']==0 for r in supported)/len(supported),
                            'height_strata':strata},'examples':examples,'source_snapshots':len(source_index),
            'scope':'All manifests/old predictions read; only six HR PNGs decoded/hash-checked; no new full archive CRC audit.',
            'new_OCR_or_SR_inference':False,'training_executed':False,'validation_filters_changed':False}
    save(OUT/'readiness_audit.json',result)
    print(json.dumps({'status':'passed','pairs':{k:v['usable'] for k,v in stats.items()},'HR_CER':cer,
                      'HR_word_accuracy':result['saved_HR_OCR']['word_accuracy'],'height_strata':strata,
                      'sources':len(source_index),'report':str((OUT/'readiness_audit.json').relative_to(ROOT)),
                      'model_inference_or_training':False},ensure_ascii=False))


if __name__=='__main__':main()
