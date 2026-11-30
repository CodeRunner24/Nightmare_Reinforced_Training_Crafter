"""Bounded integration check: creates a new run, never touches historical runs."""
import json
from pathlib import Path
import sys
import time
from timeit import default_timer

sys.path.insert(0, str(Path(__file__).parent))
from nightmare import service as s
from tqdm import tqdm

mode = sys.argv[1] if len(sys.argv) > 1 else 'train'
started = default_timer()
if mode == 'watch':
    name = s.active_job()
    assert name, 'No active job'
    mode = s.read_json(s.run_path(name) / 'job.json')['mode']
else:
    name = s.launch(300, 14, 0, mode=mode,
                    source='crafter_memory_batch14_actual_01', debug=(mode == 'train'))
print('RUN:', name, flush=True)
print('COMMAND:', s.shlex.join(s.read_json(s.run_path(name) / 'job.json')['command']), flush=True)
with tqdm(total=300, desc=f'{mode} integration', unit='step') as bar:
    while True:
        data = s.snapshot(name)
        if data['step'] > bar.n:
            bar.update(data['step'] - bar.n)
        print(f"[{default_timer()-started:.0f}s] {data['status']} {data['step']}/300 ETA={data['eta']}", flush=True)
        if data['status'] != 'running':
            break
        if default_timer() - started > 240:
            s.stop(name)
            raise RuntimeError('Integration check exceeded 240 seconds')
        time.sleep(5)
print(data['terminal'][-6000:], flush=True)
assert data['status'] == 'completed', data['status']
assert data['step'] == 300
assert data['frame']
if mode == 'train':
    assert s.checkpoint(name).exists()
    assert data['loss']
print(json.dumps(dict(run=name, mode=mode, elapsed_s=default_timer()-started,
                     step=data['step'], status=data['status']), indent=2), flush=True)
