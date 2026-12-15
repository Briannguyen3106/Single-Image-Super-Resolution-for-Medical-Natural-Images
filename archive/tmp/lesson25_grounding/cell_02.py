# Chỉ cài khi thiếu; không đổi torch/torchvision do Kaggle cung cấp.
INSTALL_MISSING = False
if INSTALL_MISSING:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'lpips==0.1.4', 'scikit-image', 'Pillow', 'matplotlib'])
