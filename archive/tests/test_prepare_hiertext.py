"""Preparation correctness with small synthetic archives; no real download/training."""
import copy
import gzip
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_hiertext import annotation_items, latin_text, degraded, patch_box, prepare, source_images


class TextPreparationTests(unittest.TestCase):
    def config(self):
        config = json.loads((ROOT / "training/text_sr/dataset_config.json").read_text("utf-8"))
        config["expected_source_images"] = {split:1 for split in ("train", "validation", "test")}
        config.pop("expected_annotation_sha256", None)  # These tiny synthetic fixtures are not the official release.
        return config

    def bundle(self, folder):
        root = Path(folder)
        root.mkdir()
        for index, split in enumerate(("train", "validation", "test")):
            image_id = f"{index+1:016x}"
            image = Image.new("RGB", (256, 256), (255, 255-index*10, 255))
            draw = ImageDraw.Draw(image)
            draw.text((48, 60), "HELLO", font=ImageFont.load_default(size=32), fill="black")
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=95)
            contents = buffer.getvalue()
            with tarfile.open(root / f"{split}.tgz", "w:gz") as archive:
                info = tarfile.TarInfo(f"{split}/{image_id}.jpg")
                info.size = len(contents)
                archive.addfile(info, BytesIO(contents))
            word = {"text":"HELLO", "legible":True, "handwritten":False, "vertical":False,
                    "vertices":[[48,64],[150,64],[150,96],[48,96]]}
            payload = {"info":{"version":"fixture"}, "annotations":[{"image_id":image_id,
                       "paragraphs":[{"lines":[{"words":[word]}]}]}]}
            with gzip.open(root / f"{split}.jsonl.gz", "wt", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
        return root

    def test_latin_filter_excludes_other_scripts_and_empty(self):
        for text in ["HELLO", "Café", "12345", "DON'T", "AB-12"]:
            self.assertTrue(latin_text(text), text)
        for text in ["中文", "Привет", "ΑΒΓ", "", "...", "A"]:
            self.assertFalse(latin_text(text), text)

    def test_native_crop_bounds_never_upscale_or_pad(self):
        self.assertEqual(patch_box([40,30,100,60],128,(256,256)),(6,0,134,128))
        self.assertIsNone(patch_box([1,1,40,25],128,(80,80)))
        self.assertIsNone(patch_box([-10,30,100,60],128,(256,256)))

    def test_degradation_is_seeded_and_preserves_size(self):
        config = self.config()["degraded_lr"]
        low = Image.new("RGB",(32,32),"gray")
        first, p1 = degraded(low,27,config)
        second, p2 = degraded(low,27,config)
        self.assertEqual(first.size,(32,32))
        np.testing.assert_array_equal(np.asarray(first),np.asarray(second))
        self.assertEqual(p1,p2)

    def test_end_to_end_aligned_pairs_resume_and_tamper_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);bundle=self.bundle(base/'input');output=base/'output'
            result=prepare(self.config(),output,base/'scratch',bundle,True)
            self.assertEqual(result['total_pairs'],3)
            self.assertFalse(result['full_official_source_split'])
            for split in ['train','validation','test']:
                rows=[json.loads(line) for line in (output/'manifests'/f'{split}.jsonl').read_text('utf-8').splitlines()]
                self.assertEqual(len(rows),1)
                row=rows[0]
                with tarfile.open(bundle/f'{split}.tgz') as archive:
                    member=next(x for x in archive if x.isfile())
                    with Image.open(archive.extractfile(member)) as raw:
                        expected=raw.convert('RGB').crop(row['crop_hr_xyxy'])
                with Image.open(output/row['files']['HR']['path']) as hr:
                    self.assertEqual(hr.size,(128,128))
                    np.testing.assert_array_equal(np.asarray(hr),np.asarray(expected))
                for kind in ['LR_bicubic','LR_degraded']:
                    with Image.open(output/row['files'][kind]['path']) as low:self.assertEqual(low.size,(32,32))
            again=prepare(self.config(),output,base/'scratch',bundle,True)
            self.assertEqual(result['signature'],again['signature'])
            config=self.config();config['seed']+=1
            with self.assertRaisesRegex(RuntimeError,'configuration or inputs changed'):
                prepare(config,output,base/'scratch',bundle,True)
            target=output/row['files']['HR']['path'];target.write_bytes(b'corrupt')
            with self.assertRaisesRegex(RuntimeError,'modified/corrupted'):
                prepare(self.config(),output,base/'scratch',bundle,True)

    def test_stream_parser_rejects_truncated_json(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'invalid.gz'
            with gzip.open(p,'wt',encoding='utf-8') as stream:stream.write('{"annotations":[{"image_id":"abc"')
            with self.assertRaises(ValueError):list(annotation_items(p))

    def test_attached_extracted_images_and_plain_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);bundle=self.bundle(base/'archives');attached=base/'extracted'
            for split in ['train','validation','test']:
                (attached/split).mkdir(parents=True)
                with tarfile.open(bundle/f'{split}.tgz') as archive:
                    member=next(x for x in archive if x.isfile())
                    (attached/split/Path(member.name).name).write_bytes(archive.extractfile(member).read())
                with gzip.open(bundle/f'{split}.jsonl.gz','rb') as stream:
                    (attached/f'{split}.jsonl').write_bytes(stream.read())
            result=prepare(self.config(),base/'out',base/'scratch',attached,True)
            self.assertEqual(result['total_pairs'],3)
            self.assertEqual(result['source_mode'],'attached_read_only_raw_bundle')

    def test_archive_traversal_is_rejected_without_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            archive_path=Path(folder)/'unsafe.tgz'
            with tarfile.open(archive_path,'w:gz') as archive:
                info=tarfile.TarInfo('../escape.jpg');info.size=3
                archive.addfile(info,BytesIO(b'bad'))
            with self.assertRaisesRegex(ValueError,'Unsafe archive'):
                list(source_images({'archive':archive_path},{'escape':[]}))

    def test_changed_annotation_cannot_claim_pinned_official_release(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);bundle=self.bundle(base/'input');config=self.config()
            config['expected_annotation_sha256']={split:{'gzip_sha256':'0'*64,'json_bytes_sha256':'0'*64}
                for split in ['train','validation','test']}
            with self.assertRaisesRegex(ValueError,'does not match the pinned official release'):
                prepare(config,base/'out',base/'scratch',bundle,True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
