import unittest
from tools.lesson24_counters import checkpoint_timing, session_counter_baseline, session_counter_snapshot


class SessionCounterTests(unittest.TestCase):
    def fixture(self):
        return {'step': 47445, 'pending_validation': False, 'train_seconds': 3410.,
                'data_wait_seconds': 33489., 'resume_chain': [],
                'history': [{'step': 0, 'validation_seconds': 195.},
                            {'step': 45000, 'validation_seconds': 55.}]}

    def test_resume_uses_only_new_session_time(self):
        state = self.fixture()
        baseline = session_counter_baseline(state)
        state.update(step=50000, train_seconds=3610., data_wait_seconds=33519., resume_chain=[{'step':47445}])
        state['history'].append({'step':50000,'validation_seconds':50.})
        totals = {'png_decodes': 100., 'memory_hits': 20.}
        counters = session_counter_snapshot(state, baseline, totals)
        totals['png_decodes'] = 999.
        timing = checkpoint_timing({'state':state, 'session_counters':counters, 'session_wall_seconds':300.})
        self.assertEqual(counters['updates'],2555)
        self.assertEqual(timing['training_block_seconds'],200.)
        self.assertEqual(timing['data_wait_seconds'],30.)
        self.assertEqual(timing['data_wait_fraction_of_wall'],.1)
        self.assertEqual(timing['validation_seconds_sum'],50.)
        self.assertEqual(timing['input_pipeline_worker_totals']['png_decodes'],100.)

    def test_pending_validation_at_resume_start_belongs_to_new_session(self):
        state=self.fixture();state.update(step=50000,pending_validation=True)
        baseline=session_counter_baseline(state)
        state['history'].append({'step':50000,'validation_seconds':60.})
        counters=session_counter_snapshot(state,baseline,{})
        timing=checkpoint_timing({'state':state,'session_counters':counters,'session_wall_seconds':65.})
        self.assertEqual(timing['validation_seconds_sum'],60.)

    def test_legacy_first_session_retains_original_counter_meaning(self):
        state=self.fixture()
        timing=checkpoint_timing({'state':state,'session_wall_seconds':37621.})
        self.assertEqual(timing['data_wait_seconds'],33489.)
        self.assertEqual(timing['training_block_seconds'],3410.)

    def test_legacy_resumed_totals_are_not_divided_by_one_session_wall(self):
        state=self.fixture();state['resume_chain']=[{'step':1000}]
        timing=checkpoint_timing({'state':state,'session_wall_seconds':100.})
        self.assertIsNone(timing['data_wait_fraction_of_wall'])
        self.assertIsNone(timing['training_block_seconds'])


if __name__=='__main__':
    unittest.main(verbosity=2)
