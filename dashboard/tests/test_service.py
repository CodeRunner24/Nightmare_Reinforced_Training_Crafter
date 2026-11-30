import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nightmare import service as s


def test_missing_gpu_measurement_is_not_recorded_as_zero(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi unavailable')
    monkeypatch.setattr(s.subprocess, 'check_output', missing)
    before = len(s.GPU_HISTORY)
    result = s.resources()
    assert result['gpu_available'] is False
    assert len(s.GPU_HISTORY) == before


def test_game_determinism_and_real_frames():
    a, b = s.Game(seed=3), s.Game(seed=3)
    assert (a.frame == b.frame).all()
    for action in [0, 1, 2, 3, 4, 5]:
        x, y = a.act(action), b.act(action)
        assert x['frame'] == y['frame']
    assert x['step'] == 6
    assert x['frame'].startswith('data:image/png;base64,')


def test_launch_contract():
    command = s.build_command('ui_test', 20000, 14, 0)
    assert command[command.index('--replay.size') + 1] == '20000'
    assert command[command.index('--run.steps') + 1] == '20000'
    assert command[command.index('--batch_size') + 1] == '14'
    import pytest
    with pytest.raises(ValueError):
        s.build_command('ui_test', 20000, 14, 0, mode='nightmare')
    with pytest.raises(ValueError):
        s.build_command('ui_test', 20000, 500, 0)
    with pytest.raises(ValueError):
        s.run_path('../setup')


def test_historical_data_is_real():
    data = s.snapshot('crafter_memory_batch14_actual_01')
    assert data['step'] == 5000
    assert data['status'] == 'completed'
    assert data['points'] and data['loss'] and data['videos']
    assert s.checkpoint('crafter_memory_batch14_actual_01').is_dir()


def test_partial_jsonl(tmp_path):
    path = tmp_path / 'partial.jsonl'
    path.write_text('{"step": 1}\n{"step":')
    assert s.jsonl(path) == [{'step': 1}]


def test_main_seed_order_starts_directly_and_requires_checkpoints_and_later_approvals(tmp_path, monkeypatch):
    import pytest
    run_root = tmp_path / 'runs'
    run_root.mkdir()
    monkeypatch.setattr(s, 'LOGS', run_root)
    monkeypatch.setattr(s, 'RUNTIME', tmp_path)
    monkeypatch.setattr(s, 'ALLOW_RUNS', True)
    monkeypatch.setattr(s, '_launch', lambda steps, batch, seed, mode, source, debug, method, eval_episodes: (seed, method))

    def completed(steps, seed, method, checkpoint_complete=True):
        folder = run_root / f'ui_train_{steps}_{seed}_{method}'
        target = folder / 'ckpt' / 'saved'
        target.mkdir(parents=True)
        (target.parent / 'latest').write_text('saved')
        for file in ('agent.pkl', 'step.pkl', 'replay.pkl'):
            (target / file).touch()
        if checkpoint_complete:
            (target / 'done').touch()
        s.atomic_json(folder / 'job.json', dict(steps=steps, batch=14, seed=seed, mode='train',
            method=method, replay=20000, protocol_version=2, status='completed', returncode=0))
        s.atomic_json(folder / 'final_state.json', dict(final_step=steps,
            checkpoint=str(target), optimizer_calls_this_process=1))
        return target

    with pytest.raises(ValueError):
        s.approve_seed(1)
    with pytest.raises(ValueError, match='sırasıyla'):
        s.launch(100000, 14, 0, method='nightmare')
    assert s.launch(100000, 14, 0) == (0, 'baseline')
    completed(100000, 0, 'baseline')
    assert s.launch(100000, 14, 0, method='nightmare') == (0, 'nightmare')
    checkpoint = completed(100000, 0, 'nightmare', checkpoint_complete=False)
    assert s.seed_progress()['seed'] == 0
    (checkpoint / 'done').touch()
    with pytest.raises(ValueError, match='onay'):
        s.launch(100000, 14, 1)
    s.approve_seed(1)
    assert s.launch(100000, 14, 1) == (1, 'baseline')
    with pytest.raises(ValueError):
        s.approve_seed(2)
    completed(100000, 1, 'baseline')
    completed(100000, 1, 'nightmare')
    with pytest.raises(ValueError, match='onay'):
        s.launch(100000, 14, 2)
    s.approve_seed(2)
    assert s.launch(100000, 14, 2) == (2, 'baseline')


def test_completed_evaluation_uses_exact_worker_step():
    candidates = [name for name in s.runs() if name.startswith('ui_eval_') and (s.run_path(name) / 'worker_result.json').exists()]
    if not candidates:
        import pytest
        pytest.skip('No local evaluation artifact yet')
    name = candidates[-1]
    data = s.snapshot(name)
    worker = s.read_json(s.run_path(name) / 'worker_result.json')
    assert data['step'] == worker['observed_steps']


def test_stop_only_controls_recorded_process(tmp_path, monkeypatch):
    import subprocess
    import psutil
    import pytest
    monkeypatch.setattr(s, 'LOGS', tmp_path)
    folder = tmp_path / 'ui_stop_test'
    folder.mkdir()
    proc = subprocess.Popen([sys.executable, '-u', '-c',
        'import time; print("ready", flush=True); time.sleep(60)'],
        stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert proc.stdout.readline().strip() == 'ready'
        created = psutil.Process(proc.pid).create_time()
        s.atomic_json(folder / 'job.json', dict(pid=proc.pid, process_created=created + 5, status='running'))
        with pytest.raises(ValueError, match='kimliği'):
            s.stop(folder.name)
        assert proc.poll() is None
        s.atomic_json(folder / 'job.json', dict(pid=proc.pid, process_created=created, status='running'))
        s.stop(folder.name)
        assert proc.wait(timeout=5) < 0
        s.stop(folder.name)  # Idempotent: must not signal a reused PID.
        assert s.read_json(folder / 'job.json')['stop_requested']
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
