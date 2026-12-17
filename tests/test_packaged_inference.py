from PIL import Image
import pytest

from local_sr.inference import MODEL_SPECS, SRRunner


@pytest.mark.parametrize("method", MODEL_SPECS)
def test_packaged_checkpoint_runs(method):
    runner = SRRunner(device="cpu", method=method)
    result = runner.run(Image.new("RGB", (4, 4)), lambda *_: None)
    assert result.size == (16, 16)
    assert runner.loaded_step == MODEL_SPECS[method]["step"]
