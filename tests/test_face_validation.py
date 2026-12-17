import copy
import unittest
from training.face_sr.policy import WEIGHTS, acceptance, learning_rate, score
from training.face_sr.train_face import phase_lr


class ContinuationTests(unittest.TestCase):
    def metrics(self):
        return {
            "complete": True,
            "coverage": {"faces": 5000, "natural": 50},
            "face": {
                "face_nme": 0.1,
                "nose_nme": 0.12,
                "eyes_nme": 0.08,
                "mouth_nme": 0.1,
                "LPIPS": 0.2,
                "hr_point_coverage": 1.0,
                "sr_point_failure_rate": 0.0,
            },
            "natural": {"LPIPS": 0.13},
            "face_by_lr_size": {str(s): {"face_nme": 0.1} for s in [12, 16, 24, 32]},
        }

    def test_learning_rate_starts_at_parent_floor_and_never_restarts_high(self):
        config = {
            "schedule_start": 20000,
            "total_updates": 50000,
            "lr": 1e-6,
            "minimum_lr": 5e-7,
        }
        values = [learning_rate(config, i) for i in range(20000, 50001, 100)]
        self.assertAlmostEqual(values[0], 1e-6)
        self.assertAlmostEqual(values[-1], 5e-7)
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
        self.assertEqual(learning_rate(config, 35000), learning_rate(config, 35000))
        with self.assertRaises(ValueError):
            learning_rate(config, 19999)

    def test_geometry_gain_can_compensate_lpips_without_hard_veto(self):
        base = self.metrics()
        candidate = copy.deepcopy(base)
        candidate["face"].update(face_nme=0.06, nose_nme=0.07, LPIPS=0.3)
        candidate["natural"]["LPIPS"] = 0.14
        self.assertLess(score(candidate, base, WEIGHTS), 1)
        self.assertTrue(acceptance(base, candidate, base, WEIGHTS)[0])

    def test_failures_and_a_damaged_nose_are_not_hidden_by_score(self):
        base = self.metrics()
        candidate = copy.deepcopy(base)
        candidate["face"].update(face_nme=0.01, LPIPS=0.01)
        for change in [{"nose_nme": 0.2}, {"sr_point_failure_rate": 0.01}]:
            bad = copy.deepcopy(candidate)
            bad["face"].update(change)
            self.assertFalse(acceptance(base, bad, base, WEIGHTS)[0])
        candidate["complete"] = False
        self.assertFalse(acceptance(base, candidate, base, WEIGHTS)[0])

    def test_higher_score_does_not_replace_start20k(self):
        base = self.metrics()
        parent = copy.deepcopy(base)
        parent["face"].update(face_nme=0.06, nose_nme=0.07)
        candidate = copy.deepcopy(parent)
        candidate["face"]["LPIPS"] = 0.3
        self.assertFalse(acceptance(base, candidate, parent, WEIGHTS)[0])

    def test_nonfinite_metric_or_wrong_normalization_is_rejected(self):
        base = self.metrics()
        candidate = copy.deepcopy(base)
        candidate["face"]["LPIPS"] = float("nan")
        with self.assertRaises(ValueError):
            score(candidate, base, WEIGHTS)
        base["face"]["face_nme"] = 0
        with self.assertRaises(ValueError):
            score(self.metrics(), base, WEIGHTS)

    def test_phase_boundary(self):
        config = dict(
            schedule_start=20000, total_updates=50000, lr=1e-6, minimum_lr=5e-7
        )
        self.assertAlmostEqual(phase_lr(config, 0), 1e-5, places=14)
        self.assertAlmostEqual(phase_lr(config, 20000), 1e-6, places=14)


def test_updates_cross_phase_without_resetting_cursor(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path
    import numpy as np
    import torch
    from PIL import Image
    from training.face_sr import train_face as trainer

    class Guide(torch.nn.Module):
        def forward(self, x):
            return x + 1

    class Features(torch.nn.Module):
        def forward(self, x):
            return [x]

    Image.new("RGB", (128, 128), (90, 100, 200)).save(tmp_path / "x.png")
    np.save(tmp_path / "n.npy", np.ones((8, 32, 32, 3), np.uint8))
    inputs = dict(
        faces=dict.fromkeys(range(60000), tmp_path / "x.png"),
        patches=tmp_path / "n.npy",
    )
    cfg = trainer.read(Path(trainer.__file__).with_name("config.json"))
    cfg.update(total_updates=20001, validate_every=20000)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, 1), torch.nn.Upsample(scale_factor=4)
    )
    opt = torch.optim.Adam(model.parameters(), betas=(0.9, 0.999))
    state = dict(step=19999, cursor=20009, overflow_skips=10)
    seen = []
    monkeypatch.setattr(
        trainer,
        "DataLoader",
        lambda ds, batch_sampler, **kw: torch.utils.data.DataLoader(
            ds, batch_sampler=batch_sampler
        ),
    )
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: torch.empty(0))
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    trainer.run_updates(
        model,
        torch.nn.Upsample(scale_factor=4),
        Guide(),
        Features(),
        opt,
        torch.amp.GradScaler("cuda", enabled=False),
        state,
        cfg,
        inputs,
        tmp_path,
        "cpu",
        lambda **kw: None,
        lambda: seen.append(state["step"]),
    )
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert seen == [20000]
    assert saved["state"]["cursor"] == 20011
    assert saved["state"]["step"] == 20001
    assert opt.param_groups[0]["lr"] == 1e-6
    assert opt.state[model[0].weight]["step"] == 2
