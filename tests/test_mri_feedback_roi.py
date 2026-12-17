"""Small correctness checks for F25 ranking and matched-checkpoint validation."""
import math

import pytest
import torch

from training.mri_sr.evaluate_feedback import load_model, roi_psnr_evaluation
from training.mri_sr.models import MSRResNet25D


def test_roi_psnr_uses_subject_macro_and_shape_buckets():
    class Fixture:
        items = [('s1', 'site', 0, 2, (4, 4)),
                 ('s2', 'site', 0, 1, (8, 8)),
                 ('s1', 'site', 1, 2, (4, 4))]

        def __getitem__(self, i):
            sid, site, z, _, (h, w) = self.items[i]
            hr = torch.ones((1, h, w))
            hr[:, :h//2, :w//2] = .25 if sid == 's1' else .5
            return {'subject_id': sid, 'site': site, 'slice_idx': z, 'orig_idx': z,
                    'lr': torch.zeros((3, h//4, w//4)), 'hr': hr,
                    'roi': torch.tensor([0, h//2, 0, w//2])}

    def predictor(lr):
        b, _, h, w = lr.shape
        return torch.zeros((b, 1, 4*h, 4*w)), None

    result = roi_psnr_evaluation(Fixture(), predictor, torch.device('cpu'), 2)
    assert result['n_slices'] == 3 and result['n_subjects'] == 2
    assert result['subject_macro']['PSNR_roi'] == pytest.approx(
        (-20*math.log10(.25)-20*math.log10(.5))/2)


def test_matched_endpoint_rejects_wrong_step_and_loss(tmp_path):
    kind = 'mri_srgan25d_ixi_t1_v1'
    cfg = {'kind': kind, 'in_ch': 3, 'out_ch': 1, 'scale': 4,
           'degradation': 'bicubic', 'precision': 'bf16_amp', 'features': 4, 'blocks': 1,
           'perceptual_weight': 0., 'gan_weight': 0., 'total_updates': 25000,
           'pretrain_sha256': 'stage1_test_hash'}
    generator = MSRResNet25D(num_feat=4, num_block=1)
    checkpoint = tmp_path/'last.pt'
    torch.save({'kind': kind+'_last', 'config': cfg, 'state': {'step': 25000},
                'ema': generator.state_dict()}, checkpoint)
    device = torch.device('cpu')
    with pytest.raises(ValueError, match='step/kind'):
        load_model(checkpoint, device, 20000, kind, (0., 0.), pretrain_sha='stage1_test_hash')
    with pytest.raises(ValueError, match='loss weights'):
        load_model(checkpoint, device, 25000, kind, (.15, 0.), pretrain_sha='stage1_test_hash')
    with pytest.raises(ValueError, match='initialization hash'):
        load_model(checkpoint, device, 25000, kind, (0., 0.), pretrain_sha='other_hash')
    model, meta = load_model(checkpoint, device, 25000, kind, (0., 0.), pretrain_sha='stage1_test_hash')
    assert meta['step'] == 25000 and 'sha256' in meta
    assert not model.training and all(not p.requires_grad for p in model.parameters())
