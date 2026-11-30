"""Validate inference-only routing without spawning any process."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nightmare import service as s


def test_model_catalog_contains_real_5k_checkpoint_and_excludes_debug():
    models = {row['id']:row['checkpoint'] for row in s.demo_models()}
    assert 'crafter_memory_batch14_actual_01' in models
    assert Path(models['crafter_memory_batch14_actual_01']).is_dir()
    assert 'ui_train_20261102_005708_ad12ce' not in models
    assert 'ui_eval_20261102_005833_6f3b8f' not in models


def test_demo_uses_only_bounded_eval_while_training_and_final_eval_stay_locked(monkeypatch):
    monkeypatch.setattr(s, 'ALLOW_RUNS', False)
    monkeypatch.setattr(s, 'ALLOW_DEMOS', True)
    monkeypatch.setattr(s, 'resources', lambda: dict(gpu_available=True))
    calls = []
    monkeypatch.setattr(s, '_launch', lambda *args, **kwargs: calls.append((args, kwargs)) or 'demo-placeholder')
    with pytest.raises(ValueError, match='Hazırlık modu'):
        s.launch(100000, 14, 0)
    with pytest.raises(ValueError, match='Hazırlık modu'):
        s.launch(100000, 14, 0, mode='eval', source='crafter_memory_batch14_actual_01', eval_episodes=30)
    assert not calls
    assert s.launch_demo('crafter_memory_batch14_actual_01') == 'demo-placeholder'
    args, kwargs = calls[0]
    assert args == (1000, 14, 0)
    assert kwargs == dict(mode='eval',source='crafter_memory_batch14_actual_01',demo_options=dict(episodes=1,speed=1))
    cmd = s.build_command('unused', *args, mode=kwargs['mode'],source=kwargs['source'])
    assert cmd[cmd.index('--script')+1] == 'eval_only'
    assert '--run.from_checkpoint' in cmd


def test_disabled_demo_and_incompatible_model_cannot_launch(monkeypatch):
    monkeypatch.setattr(s, '_launch', lambda *a, **kw: pytest.fail('Unexpected process launch'))
    monkeypatch.setattr(s, 'ALLOW_DEMOS', False)
    with pytest.raises(ValueError, match='kapalı'):
        s.launch_demo('crafter_memory_batch14_actual_01')
    monkeypatch.setattr(s, 'ALLOW_DEMOS', True)
    with pytest.raises(ValueError, match='Uyumlu'):
        s.launch_demo('ui_train_20261102_005708_ad12ce')
    monkeypatch.setattr(s, 'resources', lambda: dict(gpu_available=False))
    with pytest.raises(ValueError, match='WSL GPU'):
        s.launch_demo('crafter_memory_batch14_actual_01')
