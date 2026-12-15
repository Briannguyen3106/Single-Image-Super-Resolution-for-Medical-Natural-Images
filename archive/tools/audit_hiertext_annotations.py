"""Inspect available annotations only; final JSON output, no image download or model run."""
import json
from pathlib import Path
from time import perf_counter

from download_hiertext import save, sha256
from prepare_hiertext import annotation_items, candidates

ROOT = Path(__file__).resolve().parents[1]


def main():
    config=json.loads((ROOT/'training/text_sr/dataset_config.json').read_text('utf-8'))
    raw=ROOT/'data/text_sr/hiertext_x4_v1/raw/annotations'
    records={};seen=set();started=perf_counter()
    for split in ['train','validation','test']:
        source=raw/f'{split}.jsonl.gz'
        count=eligible=capped_words=0
        for item in annotation_items(source):
            if item['image_id'] in seen:raise ValueError('Duplicate source ID across splits')
            seen.add(item['image_id']);count+=1
            words=candidates(item,config)
            eligible+=bool(words);capped_words+=len(words)
        assert count==config['expected_source_images'][split], (split,count)
        records[split]={'source_images':count,'annotation_eligible_images':eligible,
            'capped_candidate_words_before_pixel_quality_filter':capped_words,'source_sha256':sha256(source)}
    result={'status':'complete','splits':records,'total_source_images':len(seen),'source_ids_disjoint':True,
            'elapsed_seconds':round(perf_counter()-started,2),'images_downloaded_by_this_audit':False,
            'prepared_pairs_created':0,'scope':'annotation audit only; image sharpness and final crop counts require Kaggle preparation'}
    save(ROOT/'training/text_sr/annotation_audit.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
