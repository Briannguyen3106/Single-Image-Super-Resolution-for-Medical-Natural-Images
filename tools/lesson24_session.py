from pathlib import Path


def select_resume_source(value, input_root):
    """Select one existing resume file by name; never inspect checkpoint contents."""
    if value is None:
        raise ValueError('RESUME_FROM=None chỉ dùng cho phiên fresh; caller phải xử lý riêng.')
    if value != 'auto':
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f'Không thấy file resume: {source}. Kiểm tra đường dẫn RESUME_FROM.')
        return source

    root = Path(input_root)
    candidates = sorted(
        (path for path in root.rglob('*')
         if (path.name == 'last.pt' or path.match('lesson24_*_u[0-9]*_*.zip'))
         and path.is_file()),
        key=str,
    )
    listing = '\n'.join(f'- {path}' for path in candidates) or '- (không có)'
    if not candidates:
        raise FileNotFoundError(
            f'Không tìm thấy Output Lesson24 trong {root}. '
            'Gắn gói Output có last.pt hoặc lesson24_*_u[0-9]*_*.zip vào Input, '
            f'hoặc đặt RESUME_FROM thành đường dẫn file cụ thể. Ứng viên:\n{listing}'
        )
    if len(candidates) != 1:
        raise ValueError(
            'Có nhiều file resume Lesson24. Đặt RESUME_FROM thành đường dẫn file cần nối; '
            f'không tự chọn và không chạy fresh. Ứng viên:\n{listing}'
        )
    return candidates[0]


def training_loader_options(num_workers, seed, prefetch_factor=2):
    """Keep DataLoader iterator seeds separate from the main Torch CPU RNG."""
    import torch

    if num_workers < 0:
        raise ValueError('num_workers phải không âm.')
    if prefetch_factor <= 0:
        raise ValueError('prefetch_factor phải dương.')
    options = dict(num_workers=num_workers, pin_memory=True, persistent_workers=False,
                   generator=torch.Generator(device='cpu').manual_seed(seed))
    if num_workers > 0:
        options['prefetch_factor'] = prefetch_factor
    return options
