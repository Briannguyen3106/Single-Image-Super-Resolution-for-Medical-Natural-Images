"""Run a command with a final-only completion signal, without polling its log.

Example: python tools/run_completion_job.py --name report-build -- powershell -NoProfile -File submission/report/build.ps1
The job writes stdout/stderr to a log and publishes an atomic JSON receipt only
after the child exits. Start this launcher in a separate terminal/task while
working on independent tasks; waiting on its process returns the receipt.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--job-dir', type=Path, default=Path('outputs/jobs'))
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not args.name or not args.name.replace('-', '').replace('_', '').isalnum():
        parser.error('Give a simple job name and a command after --')
    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    started = now()
    job = args.job_dir / (args.name + '-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    job.mkdir(parents=True, exist_ok=False)
    logfile = job / 'process.log'
    receipt = job / 'completed.json'
    error = None
    try:
        with logfile.open('wb') as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    except Exception as exc:
        code = 1
        error = f'{type(exc).__name__}: {exc}'
    result = {'job': args.name, 'command': command, 'started_utc': started,
              'finished_utc': now(), 'exit_code': code, 'log': str(logfile.resolve()),
              'receipt': str(receipt.resolve()), 'error': error}
    temp = receipt.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    temp.replace(receipt)
    print(json.dumps(result), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
