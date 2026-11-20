import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def notebook_functions():
    notebook = json.loads((ROOT/'lesson_24_msrresnet_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
    tree = ast.parse(''.join(notebook['cells'][11]['source']))
    nodes = [node for node in tree.body if isinstance(node,ast.FunctionDef)
             and node.name in {'tiled','tiled_with_fallback','bchw','lp_distance_on','lp_distance'}]
    namespace = {'torch':torch,'np':np,'DEVICE':torch.device('cpu'),
                 'CURRENT_CORE':64,'ASSEMBLE_ON_GPU':True,'print':mock.Mock()}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'isolated_inference_helpers','exec'),namespace)
    return namespace


class ExecutionTests(unittest.TestCase):
    def test_tiles_transfer_source_once_and_keep_all_pixels(self):
        namespace = notebook_functions()
        source = torch.arange(3*101*129,dtype=torch.float32).reshape(1,3,101,129)/40000
        expected = source.repeat_interleave(4,-2).repeat_interleave(4,-1)
        original_to = torch.Tensor.to

        def resample_pixels(patch):
            return patch.repeat_interleave(4,-2).repeat_interleave(4,-1)

        for assemble_on_gpu in [True,False]:
            transfers=[]

            def tracked_to(tensor,*args,**kwargs):
                transfers.append(tuple(tensor.shape))
                return original_to(tensor,*args,**kwargs)

            with mock.patch.object(torch.Tensor,'to',tracked_to):
                result = namespace['tiled'](resample_pixels,source,core=64,
                                            assemble_on_gpu=assemble_on_gpu)
            torch.testing.assert_close(result,expected,rtol=0,atol=0)
            self.assertEqual(transfers,[tuple(source.shape)])

    def test_validation_clamps_inference_tensor_without_copying_it(self):
        notebook=json.loads((ROOT/'lesson_24_msrresnet_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
        validation=ast.parse(''.join(notebook['cells'][13]['source']))
        function=next(node for node in validation.body if isinstance(node,ast.FunctionDef)
                      and node.name=='evaluate_validation')
        loop=next(node for node in ast.walk(function) if isinstance(node,ast.For)
                  and isinstance(node.target,ast.Name) and node.target.id=='image_id')
        nodes=[node for node in loop.body if isinstance(node,ast.With) or
               isinstance(node,ast.Assign) and any(isinstance(target,ast.Name)
                   and target.id in {'sr_tensor','sr'} for target in node.targets)]
        with torch.inference_mode():
            raw=torch.linspace(-1,2,60).reshape(1,3,4,5)
        namespace={'raw':raw,'torch':torch}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'validation_prediction','exec'),namespace)
        self.assertIs(namespace['sr_tensor'],raw)
        expected=torch.linspace(-1,2,60).reshape(1,3,4,5).clamp(0,1)
        np.testing.assert_array_equal(namespace['sr'],expected[0].permute(1,2,0).numpy())

    def test_lpips_input_reuses_tensor_with_same_normalization(self):
        namespace=notebook_functions()
        hr=np.linspace(0,1,60,dtype=np.float32).reshape(4,5,3)
        sr=np.flip(hr,axis=1).copy()
        sr_tensor=namespace['bchw'](sr)
        calls=[]
        original_bchw=namespace['bchw']

        def record_bchw(array):
            calls.append(array)
            return original_bchw(array)

        class DistanceRecorder:
            def parameters(self):
                yield SimpleNamespace(device=torch.device('cpu'))

            def __call__(self,reference,prediction):
                torch.testing.assert_close(reference,original_bchw(hr)*2-1,rtol=0,atol=0)
                torch.testing.assert_close(prediction,sr_tensor*2-1,rtol=0,atol=0)
                return (reference-prediction).abs().mean()

        namespace['bchw']=record_bchw
        expected=float((original_bchw(hr)*2-1-(sr_tensor*2-1)).abs().mean())
        self.assertEqual(namespace['lp_distance_on'](DistanceRecorder(),hr,sr,sr_tensor),expected)
        self.assertEqual(len(calls),1)
        self.assertIs(calls[0],hr)
        calls.clear()
        mismatch=SimpleNamespace(device=torch.device('cuda:0'))
        self.assertEqual(namespace['lp_distance_on'](DistanceRecorder(),hr,sr,mismatch),expected)
        self.assertEqual(len(calls),2)
        self.assertTrue(any(array is sr for array in calls))

    def test_tile_oom_keeps_cpu_assembly_fallback(self):
        namespace=notebook_functions()
        namespace.update(CURRENT_CORE=256,ASSEMBLE_ON_GPU=True)
        expected=torch.zeros(1,3,8,12)
        attempts=[]

        def memory_limited_tiles(network,source):
            attempts.append((namespace['CURRENT_CORE'],namespace['ASSEMBLE_ON_GPU']))
            if len(attempts)==1:
                raise torch.cuda.OutOfMemoryError('fixture')
            return expected

        namespace['tiled']=memory_limited_tiles
        with mock.patch.object(torch.cuda,'empty_cache') as empty_cache:
            actual=namespace['tiled_with_fallback'](None,torch.zeros(1,3,2,3))
        self.assertIs(actual,expected)
        self.assertEqual(attempts,[(256,True),(64,False)])
        empty_cache.assert_called_once_with()

    def test_lpips_oom_uses_cpu_fallback_and_existing_cpu_pixels(self):
        namespace=notebook_functions()
        gpu_distance=object()
        cpu_distance=mock.Mock()
        cpu_distance.eval.return_value=cpu_distance
        cpu_distance.requires_grad_.return_value=cpu_distance
        factory=mock.Mock(return_value=cpu_distance)
        namespace.update(LP_GPU=gpu_distance,LP_CPU=None,LPIPS_FALLBACKS=0,
                         lpips=SimpleNamespace(LPIPS=factory))
        hr=np.zeros((4,5,3),dtype=np.float32)
        sr=np.ones_like(hr)
        resident=object()
        calls=[]

        def memory_limited_distance(distance,reference,prediction,sr_tensor):
            calls.append((distance,reference,prediction,sr_tensor))
            if distance is gpu_distance:
                raise torch.cuda.OutOfMemoryError('fixture')
            return .123

        namespace['lp_distance_on']=memory_limited_distance
        with mock.patch.object(torch.cuda,'empty_cache'):
            self.assertEqual(namespace['lp_distance'](hr,sr,resident),.123)
        self.assertEqual(namespace['LPIPS_FALLBACKS'],1)
        self.assertIs(namespace['LP_CPU'],cpu_distance)
        self.assertEqual(len(calls),2)
        self.assertIs(calls[-1][1],hr)
        self.assertIs(calls[-1][2],sr)
        self.assertIs(calls[-1][3],resident)
        factory.assert_called_once_with(net='alex',version='0.1')


if __name__=='__main__':
    unittest.main(verbosity=2)
