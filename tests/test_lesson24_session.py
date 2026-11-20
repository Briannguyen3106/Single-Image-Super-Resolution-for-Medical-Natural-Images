import tempfile
from pathlib import Path
import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from tools.lesson24_session import select_resume_source, training_loader_options


class ResumeSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lesson24 session ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def file(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'filename-only fixture, not a checkpoint or archive')
        return path

    def test_auto_requires_output_when_empty(self):
        with self.assertRaises(FileNotFoundError) as caught:
            select_resume_source('auto', self.root)
        self.assertIn('RESUME_FROM', str(caught.exception))
        self.assertIn(str(self.root), str(caught.exception))

    def test_auto_selects_nested_last_checkpoint(self):
        checkpoint = self.file('attached output/run 01/checkpoints/last.pt')
        self.assertEqual(select_resume_source('auto', self.root), checkpoint)

    def test_auto_selects_nested_result_archive(self):
        archive = self.file('attached output/lesson24_2a65e9aa_u0047445_21b9f158.zip')
        self.assertEqual(select_resume_source('auto', self.root), archive)

    def test_auto_excludes_dataset_archives_and_named_directories(self):
        self.file('lesson24_div2k_bicubic_x4_fresh_input.zip')
        self.file('lesson24_wrong_uabc_session.zip')
        self.file('dataset.zip')
        (self.root / 'last.pt').mkdir()
        (self.root / 'lesson24_fake_u123_session.zip').mkdir()
        with self.assertRaises(FileNotFoundError):
            select_resume_source('auto', self.root)

    def test_auto_reports_all_candidates_instead_of_picking(self):
        first = self.file('run 01/checkpoints/last.pt')
        second = self.file('run 02/lesson24_run_u0005000_session.zip')
        with self.assertRaises(ValueError) as caught:
            select_resume_source('auto', self.root)
        self.assertIn(str(first), str(caught.exception))
        self.assertIn(str(second), str(caught.exception))
        self.assertIn('RESUME_FROM', str(caught.exception))

    def test_explicit_file_does_not_need_auto_name(self):
        source = self.file('folder with spaces/my saved state.pt')
        self.file('other/last.pt')
        self.assertEqual(select_resume_source(str(source), self.root), source)
        self.assertEqual(select_resume_source(source, self.root), source)

    def test_explicit_missing_file_or_directory_fails(self):
        for source in [self.root / 'missing.pt', self.root]:
            with self.subTest(source=source), self.assertRaises(FileNotFoundError):
                select_resume_source(source, self.root)

    def test_none_is_not_a_resume_request(self):
        with self.assertRaises(ValueError):
            select_resume_source(None, self.root)


class SampleIndices(Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, index):
        return index


class LoaderOptionsTests(unittest.TestCase):
    def test_cpu_iteration_preserves_exact_batches_and_main_rng(self):
        original_rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, original_rng)
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(2026).get_state())
        before = torch.get_rng_state().clone()
        options = training_loader_options(0, seed=42)
        loader = DataLoader(SampleIndices(), batch_sampler=[[4, 5, 6], [7, 8, 9]], **options)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        iterator = iter(loader)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual([batch.tolist() for batch in iterator], [[4, 5, 6], [7, 8, 9]])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual([batch.tolist() for batch in loader], [[4, 5, 6], [7, 8, 9]])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_options_leave_platform_behavior_and_worker_lifetime_unchanged(self):
        for workers in [0, 2]:
            with self.subTest(workers=workers):
                options = training_loader_options(workers, seed=123, prefetch_factor=3)
                self.assertEqual(options['num_workers'], workers)
                self.assertTrue(options['pin_memory'])
                self.assertFalse(options['persistent_workers'])
                self.assertEqual(options['generator'].initial_seed(), 123)
                self.assertEqual(options['generator'].device, torch.device('cpu'))
                self.assertNotIn('multiprocessing_context', options)
                self.assertNotIn('in_order', options)
                if workers:
                    self.assertEqual(options['prefetch_factor'], 3)
                else:
                    self.assertNotIn('prefetch_factor', options)

    def test_invalid_worker_or_prefetch_count_fails(self):
        for workers, prefetch in [(-1, 2), (0, 0), (2, -1)]:
            with self.subTest(workers=workers, prefetch=prefetch), self.assertRaises(ValueError):
                training_loader_options(workers, seed=0, prefetch_factor=prefetch)


if __name__ == '__main__':
    unittest.main(verbosity=2)
