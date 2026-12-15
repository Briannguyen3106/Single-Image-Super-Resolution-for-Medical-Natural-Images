"""Check the delivered notebook without executing cells or ML models."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def definitions(notebook):
    result = {}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    if node.name in result:
                        raise ValueError(f'Duplicate top-level definition: {node.name}')
                    result[node.name] = ast.dump(node, include_attributes=False)
    return result


def audit(path, root=ROOT):
    root = Path(root)
    path = Path(path)
    data = path.read_bytes()
    notebook = json.loads(data)
    cells = notebook['cells']
    code_cells = [cell for cell in cells if cell['cell_type'] == 'code']
    assert notebook['nbformat'] == 4
    assert len({cell['id'] for cell in cells}) == len(cells)
    for index, cell in enumerate(code_cells):
        assert cell['execution_count'] is None and not cell['outputs']
        compile(''.join(cell['source']), f'lesson25_code_{index}', 'exec')
    original = json.loads((root / 'lesson_24_msrresnet_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
    previous = definitions(original)
    delivered = definitions(notebook)
    inherited = [
        'default_init_weights', 'make_layer', 'ResidualBlockNoBN', 'MSRResNet',
        'TrainingImageStore', 'PairedSamples', 'UpdateBatches',
        'tiled', 'tiled_with_fallback', 'bchw', 'read_pair', 'bicubic_for',
        'lp_distance_on', 'lp_distance', 'psnr', 'cpu_image_metrics', 'image_metrics',
    ]
    for name in inherited:
        assert delivered[name] == previous[name], f'{name} changed from the verified Lesson24 implementation.'
    reader = ast.parse((root / 'tools/lesson24_reader.py').read_text(encoding='utf-8'))
    store = next(node for node in reader.body if isinstance(node, ast.ClassDef) and node.name == 'TrainingImageStore')
    assert delivered['TrainingImageStore'] == ast.dump(store, include_attributes=False)
    whole_source = '\n\n'.join(''.join(cell['source']) for cell in code_cells)
    tree = ast.parse(whole_source)
    assignments = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value
    assert ast.literal_eval(assignments['RUN_LONG_TRAINING']) is False
    assert ast.literal_eval(assignments['RESUME_FROM']) is None
    assert ast.literal_eval(assignments['NUM_WORKERS']) == 2
    assert ast.literal_eval(assignments['VAL_EVERY']) == 5000
    config = assignments['CONFIG']
    assert isinstance(config, ast.Dict)
    values = {ast.literal_eval(key): value for key, value in zip(config.keys, config.values)}
    expected = {
        'total_updates': 400000, 'scale': 4, 'features': 64, 'blocks': 16,
        'batch_size': 16, 'lr_patch': 32, 'hr_patch': 128,
        'lr': 1e-4, 'betas': [.9, .99], 'eps': 1e-8, 'weight_decay': 0.,
        'pixel_weight': .01, 'perceptual_weight': 1., 'gan_weight': .005,
        'milestones': [50000, 100000, 200000, 300000], 'gamma': .5,
        'precision': 'IEEE_FP32', 'ema': False, 'best_metric': 'min_mean_LPIPS',
    }
    for name, expected_value in expected.items():
        assert ast.literal_eval(values[name]) == expected_value, f'Recipe differs for {name}.'
    snapshots = ast.literal_eval(assignments['SOURCE_SNAPSHOTS'])
    for name, source in snapshots.items():
        compile(source, name, 'exec')
    actual_definitions = definitions({'cells': [
        {'cell_type': 'code', 'source': source} for source in snapshots.values()
    ]})
    for name, definition in delivered.items():
        assert actual_definitions[name] == definition, f'Snapshot differs from executed definition: {name}'
    model_source = ast.literal_eval(assignments['MODEL_SOURCE'])
    model_definitions = definitions({'cells': [{'cell_type': 'code', 'source': model_source}]})
    for name in ['MSRResNet', 'VGGStyleDiscriminator', 'PerceptualVGG19']:
        assert model_definitions[name] == delivered[name]
    execution = ast.literal_eval(assignments['EXECUTION_SOURCE'])
    assert execution == '\n\n'.join(snapshots.values()) + '\n'
    manifest = json.loads((root / 'deliverables/kaggle/lesson25_pretrain_manifest.json').read_text(encoding='utf-8'))
    assert ast.literal_eval(assignments['PRETRAIN_SHA']) == manifest['source_checkpoint_sha256']
    assert ast.literal_eval(assignments['VGG_FEATURE_SHA']) == manifest['files']['vgg19_conv5_4.pt']['sha256']
    return {
        'notebook': path.name,
        'sha256': hashlib.sha256(data).hexdigest(),
        'code_cells_compiled': len(code_cells),
        'inherited_definitions_identical': inherited,
        'recipe_constants_checked': expected,
        'source_snapshots_compile_and_match': sorted(snapshots),
        'pretrain_and_vgg_hashes_match_pack_manifest': True,
        'execution_scope': 'Static artifact checks only. No notebook cell or model execution.',
        'not_verified': ['T4 runtime', 'model gradients', 'CUDA numeric behavior', 'training quality', 'speed or VRAM fit'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, default=ROOT / 'lesson_25_msrgan_kaggle.ipynb')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.notebook, args.root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
