"""Optional face-restoration stage, using a separate existing dependency environment."""
import json
import os
from pathlib import Path
import subprocess

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'outputs/pretrained/restoreformerpp'
PYTHON=ROOT/'.venv-portrait/Scripts/python.exe'
if not PYTHON.is_file():
    PYTHON=ROOT/'.venv-gfpgan/Scripts/python.exe'


class PortraitRunner:
    def availability(self):
        ready=PYTHON.is_file() and all((ASSETS/name).is_file() for name in
            ['manifest.json','generator.pth','detection_Resnet50_Final.pth','parsing_parsenet.pth'])
        return {'ready':ready,'label':'SRGAN + phục hồi mặt',
                'message':'RestoreFormer++ pretrained sẵn sàng.' if ready else 'Chưa chuẩn bị model phục hồi mặt.'}

    def run(self,background,folder,progress):
        if not self.availability()['ready']:raise RuntimeError('Chưa có model phục hồi mặt. Chạy python tools/setup_restoreformer.py.')
        folder=Path(folder);source=folder/'portrait_source.png';target=folder/'srgan_portrait.png';meta=folder/'portrait_details.json'
        background.save(source)
        progress(.1,'Đang nhận diện và phục hồi khuôn mặt.')
        with (folder/'portrait.log').open('w',encoding='utf-8') as log:
            try:
                completed=subprocess.run([str(PYTHON),'-X','utf8','-m','local_sr.portrait_worker','--source',str(source),
                    '--output',str(target),'--metadata',str(meta)],cwd=ROOT,stdout=log,stderr=log,timeout=300,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONUTF8':'1'})
            except subprocess.TimeoutExpired:
                raise RuntimeError('Phục hồi mặt vượt quá 5 phút. Thử ảnh nhỏ hơn hoặc dùng SRGAN.') from None
        details=json.loads(meta.read_text('utf-8')) if meta.exists() else {}
        if completed.returncode or details.get('error'):
            raise RuntimeError('Phục hồi mặt gặp lỗi: '+details.get('error','xem portrait.log trong thư mục kết quả.'))
        image=Image.open(target).convert('RGB');image.load()
        if image.size!=background.size:raise RuntimeError('Ảnh phục hồi mặt không cùng kích thước SRGAN.')
        progress(1,details.get('notice','Đã phục hồi mặt.'))
        return image,details
