"""Package the existing best995k checkpoint and measured references for Kaggle Input."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
RUN_ID = '2a65e9aa59954cc4adfb4c6f0f0973e7'
BEST_SHA256 = 'be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664'
MANIFEST_SHA256 = '6b143c06fd5d383aa2c2288753a68fb06c7569ad3a40474ab6c36ee87c908b48'
VGG_SHA256 = 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def vgg_features(source):
    import torch

    source_hash = file_sha256(source)
    if source_hash != VGG_SHA256:
        raise ValueError('VGG19 source does not match the official dcbb9e9d weights identifier.')
    state = torch.load(source, map_location='cpu', weights_only=True)
    features = {name.removeprefix('features.'): value for name, value in state.items()
                if name.startswith('features.') and int(name.split('.')[1]) <= 34}
    indices = [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34]
    expected = {f'{index}.{parameter}' for index in indices for parameter in ['weight', 'bias']}
    if set(features) != expected or tuple(features['34.weight'].shape) != (512, 512, 3, 3):
        raise ValueError('VGG19 feature layout differs from conv5_4 without BN.')
    buffer = io.BytesIO()
    torch.save(features, buffer)
    data = buffer.getvalue()
    restored = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if any(not torch.equal(value, restored[name]) for name, value in features.items()):
        raise ValueError('VGG19 feature serialization changed a tensor.')
    return data, {
        'url': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
        'original_sha256': source_hash,
        'original_bytes': Path(source).stat().st_size,
        'feature_tensor_count': len(features),
        'conversion': 'Keep features indices0..34 and remove the features. key prefix. Tensor values unchanged.',
        'inference_or_training_executed': False,
    }


def prepare(root=PROJECT, vgg_source=None):
    root = Path(root)
    payload = root / 'outputs/runs/srresnet' / RUN_ID / 'sessions/20261121T200233Z_u1000000/payload'
    best = (payload / 'best.pt').read_bytes()
    if hashlib.sha256(best).hexdigest() != BEST_SHA256:
        raise ValueError('best.pt does not match the selected best995k checkpoint.')
    split_path = root / 'data/splits/div2k_750_50_seed42.json'
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError('The split file changed from the selected baseline.')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    history = json.loads((payload / 'history.json').read_text(encoding='utf-8'))
    records = [row for row in history if row['step'] == 995000]
    if len(records) != 1:
        raise ValueError('Expected one committed validation at update995000.')
    record = records[0]
    csv_path = (payload / record['metrics_dir'] / 'per_image.csv').resolve()
    if not csv_path.is_relative_to(payload.resolve()):
        raise ValueError('The source metric path escapes its payload.')
    csv_bytes = csv_path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode('utf-8-sig'))))
    expected_ids = [str(value).zfill(4) for value in split['val_ids']]
    if [row['image_id'] for row in rows] != expected_ids:
        raise ValueError('The selected CSV does not contain the expected validation IDs.')
    names = ['PSNR_dB', 'SSIM', 'LPIPS', 'PSNR_RGB_u8_crop4_dB']
    metrics = {name: float(record[name]) for name in names}
    for name in names:
        mean = sum(float(row[name]) for row in rows) / len(rows)
        if abs(mean - metrics[name]) > 1e-10:
            raise ValueError(f'CSV mean differs from history for {name}.')
    config = json.loads((payload / 'config.json').read_text(encoding='utf-8'))
    bicubic = (payload / 'audits/bicubic.json').read_bytes()
    bicubic_metadata = json.loads(bicubic)
    if bicubic_metadata['manifest_sha256'] != MANIFEST_SHA256:
        raise ValueError('Bicubic reference belongs to another split.')
    if bicubic_metadata['config_protocol'] != config['primary_protocol']:
        raise ValueError('Bicubic reference uses a different metric protocol.')
    baseline = {
        'source_checkpoint_sha256': BEST_SHA256,
        'source_logical_run_id': RUN_ID,
        'step': 995000,
        'metrics': metrics,
        'manifest_sha256': MANIFEST_SHA256,
        'catalog_sha256': bicubic_metadata['catalog_sha256'],
        'primary_protocol': config['primary_protocol'],
        'secondary_protocol': config['secondary_protocol'],
        'evidence': 'Previously committed baseline validation, copied without running inference.',
    }
    files = {
        'best.pt': best,
        'baseline_metrics.json': encode_json(baseline),
        'baseline_per_image.csv': csv_bytes,
        'bicubic.json': bicubic,
        'split.json': split_path.read_bytes(),
    }
    vgg_reference = None
    if vgg_source is not None:
        files['vgg19_conv5_4.pt'], vgg_reference = vgg_features(vgg_source)
    manifest = {
        'kind': 'lesson25_pretrain_input_v1',
        'source_logical_run_id': RUN_ID,
        'source_step': 995000,
        'source_checkpoint_sha256': BEST_SHA256,
        'manifest_sha256': MANIFEST_SHA256,
        'files': {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                  for name, data in files.items()},
        'vgg_reference': vgg_reference,
        'contains': 'Generator weights, existing validation evidence and optional frozen VGG features. No dataset or GAN resume state.',
    }
    files['pretrain_manifest.json'] = encode_json(manifest)
    output = root / 'deliverables/kaggle/lesson25_best995k_pretrain_input.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 22, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('The prepared pretrain ZIP failed its local CRC check.')
        for name, data in files.items():
            if archive.read(name) != data:
                raise ValueError(f'Package member differs from source: {name}')
    temporary.replace(output)
    manifest['archive'] = {
        'path': output.relative_to(root).as_posix(),
        'bytes': output.stat().st_size,
        'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (output.parent / 'lesson25_pretrain_manifest.json').write_bytes(encode_json(manifest))
    print(json.dumps(manifest['archive']))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT)
    parser.add_argument('--vgg-source', type=Path)
    args = parser.parse_args()
    prepare(args.root, args.vgg_source)
