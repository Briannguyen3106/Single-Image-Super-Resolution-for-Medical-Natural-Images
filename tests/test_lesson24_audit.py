import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
tree = ast.parse((ROOT/'tools/audit_lesson24_bundle.py').read_text(encoding='utf-8'))
definition = next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                  and node.name=='validation_progress')
namespace = {}
exec(compile(ast.Module(body=[definition],type_ignores=[]),'audit_validation_progress','exec'),namespace)
validation_progress = namespace['validation_progress']


class ValidationProgressTests(unittest.TestCase):
    def test_pending_session02_excludes_uncommitted_boundary(self):
        completed, next_step = validation_progress({'step':515000,'pending_validation':True},5000,1000000)
        self.assertEqual(completed,list(range(0,510001,5000)))
        self.assertEqual(next_step,515000)

    def test_pending_initial_validation_has_no_committed_results(self):
        self.assertEqual(validation_progress({'step':0,'pending_validation':True},5000,1000000),([],0))

    def test_completed_boundary_is_included(self):
        completed, next_step = validation_progress({'step':510000,'pending_validation':False},5000,1000000)
        self.assertEqual(completed,list(range(0,510001,5000)))
        self.assertEqual(next_step,515000)

    def test_session01_unvalidated_training_tail_is_preserved(self):
        completed, next_step = validation_progress({'step':47445,'pending_validation':False},5000,1000000)
        self.assertEqual(completed,list(range(0,45001,5000)))
        self.assertEqual(next_step,50000)

    def test_invalid_pending_state_is_rejected(self):
        for step,period,pending in [(515001,5000,True),(-1,5000,False),(1000,0,False),(1000001,5000,False)]:
            with self.subTest(step=step,period=period,pending=pending), self.assertRaises(ValueError):
                validation_progress({'step':step,'pending_validation':pending},period,1000000)

    def test_completed_recipe_has_no_next_validation(self):
        completed, next_step = validation_progress({'step':1000000,'pending_validation':False},5000,1000000)
        self.assertEqual(completed,list(range(0,1000001,5000)))
        self.assertIsNone(next_step)

    def test_final_pending_validation_is_still_required(self):
        completed, next_step = validation_progress({'step':1000000,'pending_validation':True},5000,1000000)
        self.assertEqual(completed,list(range(0,995001,5000)))
        self.assertEqual(next_step,1000000)


if __name__=='__main__':
    unittest.main(verbosity=2)
