"""Engineering checks for the corrected pipeline. No trained SR forward or optimizer update."""
import importlib.util
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training/text_sr_v2'))
from training.text_sr import finetune_runtime as old_data
sys.modules['text_sr_data']=old_data
from training.text_sr_v2 import components
sys.modules['text_sr_components']=components
from training.text_sr_v2 import full_validation


def test_focus_roi_keeps_gradient_and_does_not_label_context():
    image=torch.rand(2,3,128,128,requires_grad=True)
    records=[{'focus_bbox_hr_xyxy':[20,30,90,65],'focus_text':'AB'},None]
    crops,indices=components.word_rois(image,records)
    assert crops.shape==(1,1,64,384) and indices==[0]
    gradients,=torch.autograd.grad(crops.square().mean(),image)
    assert gradients[0,:,29:66,19:91].abs().sum()>0
    assert gradients[0,:,:28,:].abs().sum()==0 and gradients[1].abs().sum()==0


def test_perceptual_gate_rejects_higher_psnr_when_texture_regresses():
    baseline={'coverage':{'a':10},'ocr_coverage':{'a':9},'text_CER':.2,
              'DIV2K_full':{'LPIPS':.12},'LR_bicubic':{'LPIPS':.15},'LR_degraded':{'LPIPS':.2}}
    candidate=json.loads(json.dumps(baseline));candidate['text_CER']=.1;candidate['DIV2K_full'].update(PSNR_dB=40,LPIPS=.3)
    eligible,reasons=components.preservation_eligible(baseline,candidate)
    assert not eligible and not reasons['natural_lpips_preserved']
    candidate['DIV2K_full']['LPIPS']=.11
    assert components.preservation_eligible(baseline,candidate)[0]
    candidate['coverage']['a']=1
    assert not components.preservation_eligible(baseline,candidate)[0]


def test_edit_distance_and_case_are_reported_separately():
    result=components.ocr_errors('SAFE','safe')
    assert result['edit_errors']==4 and result['casefold_edit_errors']==0 and result['characters']==4
    assert components.edit_distance('DISTANCE','DISTNCE')==1


def test_baseline_reproduction_rejects_changed_metric_protocol():
    reference={'PSNR_dB':26.,'SSIM':.74,'LPIPS':.13}
    assert components.check_baseline_reference(reference,{'DIV2K_full':reference})['passed']
    with pytest.raises(ValueError,match='not reproduced'):
        components.check_baseline_reference(reference,{'DIV2K_full':{'PSNR_dB':28.,'SSIM':.74,'LPIPS':.13}})


@pytest.fixture(scope='module')
def offline_assets(tmp_path_factory):
    archive=ROOT/'deliverables/kaggle/text_sr_v2_inputs.zip'
    if not archive.exists():pytest.skip('Offline v2 asset package not prepared')
    directory=tmp_path_factory.mktemp('textsr-v2-assets')
    with ZipFile(archive) as z:
        for name in ['ocr_teacher_g2.pth','ocr_evaluator_g2.pth','alexnet_features.pt','lpips_alex_v01.pth','vgg19_conv5_4.pt','discriminator400k.pt']:
            (directory/name).write_bytes(z.read(name))
        manifest=json.loads(z.read('text_sr_pretrain_manifest.json'))
        for name in z.namelist():
            if name.startswith('vendor/'):
                target=directory/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
    return directory,manifest


def test_official_ocr_strict_load_and_frozen_gradient_path(offline_assets):
    directory,manifest=offline_assets
    torch.set_num_threads(2)
    recognizer=components.FrozenRecognizer(directory/'ocr_teacher_g2.pth',manifest['ocr_teacher']['characters']).cpu()
    assert all(not p.requires_grad for p in recognizer.parameters()) and not recognizer.network.training
    assert not recognizer.supports('漢字') and not recognizer.supports('Crédito') and recognizer.supports('SAFE')
    evaluator=components.FrozenRecognizer(directory/'ocr_evaluator_g2.pth',manifest['ocr']['characters']).cpu()
    assert evaluator.supports('Crédito') and manifest['ocr']['sha256']!=manifest['ocr_teacher']['sha256']
    source=torch.rand(1,3,128,128,requires_grad=True)
    loss,coverage=recognizer.content_loss(source,[{'focus_text':'AB','focus_bbox_hr_xyxy':[10,30,110,65]}])
    assert coverage['eligible']==1 and loss.dtype==torch.float32 and torch.isfinite(loss)
    gradient,=torch.autograd.grad(loss,source)
    assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
    assert all(p.grad is None for p in recognizer.parameters())


def test_lpips_offline_trunk_matches_official_metric(offline_assets,monkeypatch):
    directory,_=offline_assets
    import lpips
    torch.set_num_threads(2)
    reference=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval().requires_grad_(False)
    monkeypatch.syspath_prepend(str(directory/'vendor'))
    for name in list(sys.modules):
        if name=='lpips' or name.startswith('lpips.'):
            monkeypatch.delitem(sys.modules,name)
    offline=components.load_lpips(directory/'alexnet_features.pt',directory/'lpips_alex_v01.pth')
    assert str(directory/'vendor') in sys.modules['lpips'].__file__
    source=torch.rand(1,3,64,64)*2-1;target=torch.rand_like(source)*2-1
    with torch.inference_mode():
        expected=reference(source,target);actual=offline(source,target)
    assert torch.allclose(actual,expected,atol=1e-7,rtol=1e-6)


def test_vgg_is_pre_relu_and_discriminator_accepts_pretrained_state(offline_assets):
    directory,manifest=offline_assets
    from discriminator_arch import VGGStyleDiscriminator
    network=VGGStyleDiscriminator(3,64,input_size=128)
    state=torch.load(directory/'discriminator400k.pt',map_location='cpu',weights_only=True)
    network.load_state_dict(state,strict=True)  # No discriminator forward.
    assert len(state)==60 and manifest['discriminator']['state']['step']==400000
    vgg=components.PerceptualVGG(directory/'vgg19_conv5_4.pt')
    assert isinstance(vgg.features[-1],nn.Conv2d) and not any(p.requires_grad for p in vgg.features.parameters())


class FakePixels:
    def __init__(self,images):self.images=images
    def get(self,path,*_):return self.images[path]


class RepeatFixture(nn.Module):
    """Interpolation data-flow fixture; no trained SR network is constructed."""
    def __init__(self):super().__init__();self.calls=0
    def forward(self,x):self.calls+=1;return F.interpolate(x,scale_factor=4,mode='nearest')


class MetricFixture(nn.Module):
    def __init__(self):super().__init__();self.register_parameter('anchor',nn.Parameter(torch.zeros(()),requires_grad=False))
    def forward(self,x,y):return (x-y).square().mean((1,2,3),keepdim=True)


class OCRFixture:
    def recognize(self,images,records):return [r['focus_text'] if r['focus_text']!='é' else None for r in records]


def test_full_validation_covers_all_cases_full_frame_and_resumes(tmp_path):
    torch.set_num_threads(2)
    rng=np.random.default_rng(8);images={};rows=[]
    for i in range(5):
        low=rng.integers(0,240,(32,32,3),dtype=np.uint8);hr=low.repeat(4,0).repeat(4,1)+5
        files={}
        for kind,array in [('HR',hr),('LR_bicubic',low),('LR_degraded',low)]:
            path=f'{kind}/{i}.png';images[path]=array;files[kind]={'path':path,'sha256':'x','bytes':0}
        rows.append({'sample_id':str(i),'source_image_id':str(i),'focus_text':'AB' if i else 'é',
                     'focus_bbox_hr_xyxy':[20,30,80,65],'files':files})
    natural={};inventory={}
    for image_id in ['0001','0002']:
        low=rng.integers(0,240,(64,68,3),dtype=np.uint8);hr=low.repeat(4,0).repeat(4,1)
        hr[:16]+=10  # Error ONLY outside the center: a center-crop validation would miss it.
        for path,array in [(f'DIV2K_train_HR/{image_id}.png',hr),(f'DIV2K_train_LR_bicubic/X4/{image_id}x4.png',low)]:
            natural[path]=array;inventory[path]={'path':path,'sha256':'x','bytes':0}
    model=RepeatFixture();metric=MetricFixture()
    first=full_validation.evaluate_all(model,FakePixels(images),FakePixels(natural),rows,['0001','0002'],inventory,
        OCRFixture(),metric,tmp_path,{'fixture':True},device='cpu',batch_size=2)
    assert first['coverage']=={'LR_bicubic':5,'LR_degraded':5,'DIV2K_full':2}
    assert first['ocr_coverage']['LR_bicubic']==4 and first['ocr_coverage']['LR_degraded']==4
    assert first['DIV2K_full']['PSNR_dB']<100 and first['DIV2K_full']['SSIM']<1
    assert len(list((tmp_path/'previews').rglob('*.jpg')))==12
    assert len(list((tmp_path/'previews').rglob('*.png')))==6  #3lossless native details per natural image.
    assert (tmp_path/'gallery_index.html').exists() and (tmp_path/'complete.json').exists()
    calls=model.calls
    second=full_validation.evaluate_all(model,FakePixels(images),FakePixels(natural),rows,['0001','0002'],inventory,
        OCRFixture(),metric,tmp_path,{'fixture':True},device='cpu',batch_size=2)
    assert second==first and model.calls==calls
    with pytest.raises(ValueError,match='changed'):
        full_validation.evaluate_all(model,FakePixels(images),FakePixels(natural),rows[:3],['0001','0002'],inventory,
            OCRFixture(),metric,tmp_path,{'fixture':True},device='cpu',batch_size=2)
