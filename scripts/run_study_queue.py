"""Sequential immutable four-run batches; never decide research outcomes here."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def completed(path):
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record['completed'] != 4 or record['failed']:
        raise RuntimeError('Incomplete batch: ' + str(path))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('queue', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    plan = json.loads(args.queue.read_text())
    for dependency in plan.get('wait_for', []):
        while not completed(root / dependency / 'FINISHED.json'):
            time.sleep(15)
    for job in plan['jobs']:
        output = root / job['output']
        if completed(output / 'FINISHED.json'):
            print('ALREADY COMPLETE', output.name, flush=True)
            continue
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(root / 'scripts/run_playroom4.py'),
                   '--source-ref', job['commit'], '--output-root', str(output),
                   '--gpus', *map(str, plan['gpus']), *job['args']]
        print('START', output.name, 'commit', job['commit'], flush=True)
        with (output / 'supervisor.log').open('x') as stream:
            child = subprocess.Popen(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
            while child.poll() is None:
                time.sleep(30)
                progress = output / 'PROGRESS.json'
                if progress.exists():
                    states = json.loads(progress.read_text())['states']
                    print(output.name, [(s['label'], s['stage']) for s in states], flush=True)
            if child.returncode:
                raise RuntimeError('Supervisor failed: ' + str(output))
        if not completed(output / 'FINISHED.json'):
            raise RuntimeError('Supervisor did not produce complete results')
        print((output / 'results.csv').read_text(), flush=True)


if __name__ == '__main__':
    main()
