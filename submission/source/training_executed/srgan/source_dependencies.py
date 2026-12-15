from importlib.util import find_spec
import subprocess
import sys

if find_spec('torch') is None or find_spec('torchvision') is None:
    raise RuntimeError('Chọn môi trường Kaggle GPU có Torch và torchvision. Notebook không cài lại hai gói này.')
packages = {'lpips':'lpips==0.1.4', 'skimage':'scikit-image',
            'PIL':'Pillow', 'matplotlib':'matplotlib', 'numpy':'numpy'}
missing = [package for module,package in packages.items() if find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','--no-deps',*missing])
else:
    print('Các thư viện cần thiết đã có. Giữ nguyên Torch và torchvision.')
