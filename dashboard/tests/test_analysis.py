from pathlib import Path
import json
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nightmare import analysis
from nightmare import service as s


def test_reward_decomposition_matches_real_game():
    game = s.Game(0)
    for _ in range(100):
        state = game.act(0)
        assert state['last_reward'] == pytest.approx(state['health_reward'] + state['achievement_reward'])
        assert state['reward'] == pytest.approx(state['positive'] + state['penalty'], abs=.005)


def test_achievement_score_known_extremes():
    from crafter.constants import achievements
    episode = dict(reward=1, episode_length=10, terminal=True, achievements={k:1 for k in achievements})
    assert analysis.episode_summary([episode])['score'] == pytest.approx(100)
    episode['achievements'] = {}
    assert analysis.episode_summary([episode])['score'] == pytest.approx(0)


def test_paired_intervals_use_seed_not_episode():
    result = analysis.paired_intervals([1,2,3], [2,3,4])
    assert result['paired_difference']['mean'] == 1
    assert result['paired_difference']['lower95'] == 1
    assert result['paired_difference']['upper95'] == 1
    with pytest.raises(ValueError): analysis.paired_intervals([1], [2])


def test_preparation_never_launches(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'RUNTIME', tmp_path)
    monkeypatch.setattr(s.subprocess, 'Popen', lambda *a,**kw: pytest.fail('Preparation attempted to launch a process'))
    manifest = s.prepare_suite()
    assert len(manifest['tasks']) == 14
    assert manifest['execution_enabled'] is False
    assert all(t['status'] == 'draft' for t in manifest['tasks'])
    for method in ('baseline','nightmare'):
        tasks = [t for t in manifest['tasks'] if t['mode']=='train' and t['method']==method]
        assert {t['seed'] for t in tasks} == {0,1,2}


def test_launch_is_locked_without_spawning(monkeypatch):
    monkeypatch.setattr(s, 'ALLOW_RUNS', False)
    monkeypatch.setattr(s.subprocess, 'Popen', lambda *a,**kw: pytest.fail('Locked launch attempted to spawn'))
    with pytest.raises(ValueError, match='Hazırlık modu'):
        s.launch(100000,14,0)


def test_pilot_and_evaluation_do_not_count_as_main_training(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'LOGS', tmp_path)
    for name, mode, steps in (
        ('ui_train_pilot', 'train', 20000),
        ('ui_eval_baseline', 'eval', 100000),
    ):
        run = tmp_path / name
        run.mkdir()
        (run / 'job.json').write_text(json.dumps(dict(
            mode=mode, steps=steps, method='baseline', seed=0, status='completed',
            batch=14, replay=20000, protocol_version=2, debug=False, returncode=0,
        )))
    report = analysis.compare_runs()
    assert report['status'] == 'incomplete'
    assert len(report['missing']) == 6
