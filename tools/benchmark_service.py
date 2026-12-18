"""Measure real local HTTP upload-to-download latency without changing application code."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import socket
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests
import torch
import uvicorn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_sr.app import create_app
from local_sr.inference import MODEL_SPECS


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    assets = ROOT / 'local_sr/static/assets'
    workloads = [('srresnet', assets / 'div2k_0518_crop.png'),
                 ('srgan', assets / 'div2k_0518_crop.png'),
                 ('srgan_face50k', assets / 'div2k_0518_crop.png'),
                 ('srresnet_mri_2d', assets / 'ixi_t1_sample_lr.png'),
                 ('srgan_mri_2d', assets / 'ixi_t1_sample_lr.png')]
    interval = 0.01
    with tempfile.TemporaryDirectory(prefix='sr-api-benchmark-') as tmp:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(output_root=Path(tmp)),
                                              host='127.0.0.1', port=port, log_level='warning'))
        worker = threading.Thread(target=server.run, daemon=True)
        worker.start()
        base = f'http://127.0.0.1:{port}'
        try:
            with requests.Session() as session:
                deadline = time.monotonic() + 30
                while not server.started:
                    if not worker.is_alive() or time.monotonic() > deadline:
                        raise RuntimeError('HTTP server did not start')
                    time.sleep(.1)
                health = session.get(base + '/api/health', timeout=10).json()
                records = []
                for method, path in workloads:
                    data = path.read_bytes()
                    input_sha256 = hashlib.sha256(data).hexdigest()
                    checkpoint_sha256 = _sha256(MODEL_SPECS[method]['checkpoint'])
                    with Image.open(io.BytesIO(data)) as im:
                        size = im.size
                    rows = []
                    # A real upload, status polling and download per repeat, serially.
                    for i in range(args.repeats + 2):
                        started = time.perf_counter()
                        response = session.post(base + '/api/jobs',
                            params={'filename': path.name, 'methods': method}, data=data,
                            headers={'Content-Type': 'application/octet-stream'}, timeout=120)
                        response.raise_for_status()
                        job = response.json()
                        while job['status'] not in {'done', 'error'}:
                            if time.perf_counter() - started > 120:
                                raise TimeoutError('Job timed out')
                            time.sleep(interval)
                            response = session.get(base + f"/api/jobs/{job['id']}", timeout=10)
                            response.raise_for_status()
                            job = response.json()
                        if job['status'] != 'done' or len(job['results']) != 1:
                            raise RuntimeError(str(job))
                        result = job['results'][0]
                        ready = time.perf_counter()
                        png = session.get(base + result['download_url'], timeout=20)
                        png.raise_for_status()
                        completed = time.perf_counter()
                        assert png.headers['Content-Type'] == 'image/png'
                        with Image.open(io.BytesIO(png.content)) as im:
                            assert im.size == (size[0]*4, size[1]*4)
                            im.verify()
                        rows.append({'warmup': i < 2, 'runner_ms': result['elapsed_seconds']*1000,
                                     'upload_to_status_ready_ms': (ready-started)*1000,
                                     'upload_to_png_download_ms': (completed-started)*1000,
                                     'png_bytes': len(png.content), 'device': result['device'],
                                     'checkpoint_step': result['checkpoint_step'],
                                     'checkpoint_sha256': checkpoint_sha256})
                    measured = rows[2:]
                    keys = ['runner_ms', 'upload_to_status_ready_ms', 'upload_to_png_download_ms']
                    records.append({'method': method, 'input': str(path.relative_to(ROOT).as_posix()),
                                    'input_sha256': input_sha256,
                                    'input_size': list(size), 'output_size': [s*4 for s in size],
                                    'samples': rows, 'median': {k: statistics.median(r[k] for r in measured) for k in keys},
                                    'range': {k: [min(r[k] for r in measured),max(r[k] for r in measured)] for k in keys}})
                evidence = {'scope': 'Warm loopback HTTP POST upload through status polling and complete PNG GET; includes server decoding, queue/dispatch, runner, PNG encoding/writing and HTTP transport. Excludes cold model loading, local file read, and browser rendering. Serial requests, one method per job.',
                            'runner_scope': 'Application-reported run time, rounded to milliseconds, excluding PNG save; already-loaded checkpoint for timed repeats.',
                            'poll_interval_seconds': interval, 'warmups_per_method': 2, 'repeats_per_method': args.repeats,
                            'hardware': {'platform': platform.platform(), 'cpu': platform.processor(),
                                         'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                         'pytorch': torch.__version__, 'python': platform.python_version(),
                                         'app_device': health['device']}, 'workloads': records}
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
                print(json.dumps([{k:v for k,v in item.items() if k in ('method','median')} for item in records]), flush=True)
        finally:
            server.should_exit = True
            worker.join(timeout=20)


if __name__ == '__main__':
    main()
