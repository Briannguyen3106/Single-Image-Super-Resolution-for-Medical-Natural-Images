import ast
import hashlib
import json
from pathlib import Path

root = Path.cwd()
sha = 'b638e0e09efa150293423adab6f47a335fb8cd1a'
src = root / 'outputs/srgan_reference_basicsr/source_b638e0e'
path = root / 'lesson_23_basicsr_msrgan_checkpoint_preview.ipynb'
n = json.loads(path.read_text(encoding='utf-8'))
assert all(not c.get('outputs') and c.get('execution_count') is None for c in n['cells'] if c['cell_type']=='code')
def extract(file, names):
    text = (src / file).read_text(encoding='utf-8')
    tree = ast.parse(text)
    return '\n\n'.join(ast.get_source_segment(text,node) for node in tree.body if getattr(node,'name',None) in names)
helpers = extract('basicsr/models/archs/arch_util.py', {'default_init_weights','make_layer','ResidualBlockNoBN'})
model = extract('basicsr/models/archs/srresnet_arch.py', {'MSRResNet'}).replace('arch_util.', '')
new_code = '# Extracted from XPixelGroup/BasicSR, Apache-2.0.\n# Commit: ' + sha + '\nimport torch.nn.init as init\nfrom torch.nn.modules.batchnorm import _BatchNorm\n\n' + helpers + '\n\n' + model + '\n'
ast.parse(new_code)
n['cells'][4]['source'] = new_code.splitlines(keepends=True)
replacements = {
    'Mã G dưới đây dựa trên MSRResNet tại commit đã lưu, phù hợp cấu trúc G in trong log.\n**Chưa đối chiếu đầy đủ forward/preprocessing với mã lịch sử b638e0e.** Strict load kiểm\nkey/shape, không chứng minh forward parity. Kết quả ở đây là phép xem ứng viên với adapter được mô tả.':
    'Đã resolve commit lịch sử `b638e0e09efa150293423adab6f47a335fb8cd1a`, đọc preprocessing,\n+model, loss và lời gọi inference. Mã G và helper trích đúng commit này, giữ cả khởi tạo.\n+Đã đối chiếu tĩnh; chưa chạy kiểm tra số học. Strict load kiểm key/shape, không thay cho\n+kiểm tra forward khi thực thi. Kết quả ở đây là phép xem ứng viên với adapter được mô tả.',
    'Đây là adapter theo nguồn đã audit; preprocessing lịch sử còn chờ đối chiếu.':
    'Quy ước RGB/range này đã đối chiếu với PairedImageDataset và totensor của commit lịch sử.',
    'Mã MSRResNet trích từ XPixelGroup/BasicSR, Apache-2.0; license tại\n`docs/references/LICENSE.BasicSR.txt`. Bỏ registry và phần khởi tạo riêng vì sẽ strict-load\ntoàn bộ checkpoint. ResidualBlockNoBN bên dưới viết lại tối thiểu theo cấu trúc tham chiếu;\nchưa chạy kiểm tra parity với upstream.':
    'Mã MSRResNet, ResidualBlockNoBN, make_layer và default_init_weights trích từ\n+XPixelGroup/BasicSR tại commit lịch sử, Apache-2.0; license tại\n+`docs/references/LICENSE.BasicSR.txt`. Chỉ bỏ namespace `arch_util.` để đặt helper cùng cell.\n+Không import toàn package cũ có phụ thuộc MMCV/DCN. Chưa chạy kiểm tra số học.',
    'historical forward parity pending; no runtime benchmark':
    'historical source statically audited; runtime checks pending; no runtime benchmark',
    'K3 vẫn cần đối chiếu mã lịch sử/preprocessing và đường inference thực tế trước chốt tích hợp.':
    'Mã lịch sử/preprocessing đã đối chiếu tĩnh. K3 còn cần kết quả thực thi, lý do chọn\nvà đường inference tích hợp trước khi chốt.'
}
for c in n['cells']:
    text = ''.join(c['source'])
    for a,b in replacements.items(): text = text.replace(a,b)
    c['source'] = text.splitlines(keepends=True)
    if c['cell_type']=='code': ast.parse(text)
path.write_text(json.dumps(n, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
p = root / 'docs/references/basicsr_msrgan_400k.json'
manifest = json.loads(p.read_text())
manifest['historical_commit_full_sha_verified'] = True
manifest['historical_commit'] = sha
manifest['implementation_reference_commit'] = sha
manifest['static_pipeline_review_completed'] = True
manifest['source_files'] = {}
for f in sorted(src.rglob('*')):
    if not f.is_file(): continue
    rel = f.relative_to(src).as_posix()
    manifest['source_files'][rel] = {'url': f'https://raw.githubusercontent.com/XPixelGroup/BasicSR/{sha}/{rel}',
        'sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'local_path':f.relative_to(root).as_posix()}
p.write_text(json.dumps(manifest,indent=2)+'\n', encoding='utf-8')
print('Updated notebook from historical source; static checks only')
