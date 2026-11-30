"""Synthetic protocol fixtures exist only under pytest tmp_path, never under real logs."""
import sys
from pathlib import Path
import json
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nightmare import service as s
from nightmare import analysis
from ruamel.yaml import YAML


def test_complete_report_and_mismatched_protocol(tmp_path,monkeypatch):
    logs=tmp_path/'synthetic_logs'; logs.mkdir()
    runtime=tmp_path/'synthetic_reports'; runtime.mkdir()
    monkeypatch.setattr(s,'LOGS',logs); monkeypatch.setattr(s,'RUNTIME',runtime)
    for seed in (0,1,2):
        for method in ('baseline','nightmare'):
            name=f'ui_synthetic_{method}_{seed}'
            folder=logs/name; folder.mkdir()
            config=dict(task='crafter_reward',seed=seed,batch_size=14,batch_length=64,
                        replay=dict(size=20000),run=dict(train_ratio=512,envs=1),
                        agent=dict(imag_length=15,dyn=dict(rssm=dict(deter=8192)),
                                   nightmare=dict(enabled=method=='nightmare',fraction=.25)))
            with (folder/'config.yaml').open('w') as f: YAML().dump(config,f)
            s.atomic_json(folder/'job.json',dict(mode='train',steps=100000,batch=14,seed=seed,replay=20000,
                                              method=method,protocol_version=2,status='completed',started=0,finished=1))
            s.atomic_json(folder/'final_state.json',dict(final_step=100000))
            episodes=[dict(step=100000,reward=float(seed+1),episode_length=100,terminal=True,
                           achievements=dict(collect_wood=int(method=='nightmare')))]
            (folder/'episodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in episodes))
            evaluation=logs/(name+'_eval'); evaluation.mkdir()
            s.atomic_json(evaluation/'job.json',dict(mode='eval',source=name,status='completed'))
            s.atomic_json(evaluation/'worker_result.json',dict(returncode=0,evaluation_complete=True,episodes=30))
            (evaluation/'episodes.jsonl').write_text(''.join(json.dumps(episodes[0])+'\n' for _ in range(30)))
    result=analysis.compare_runs()
    assert result['status']=='complete'
    assert result['metrics']['score']['paired_difference']['mean'] > 0
    assert all((runtime/f).exists() for f in ('comparison.json','comparison.csv','comparison.png'))
    folder=logs/'ui_synthetic_nightmare_2'
    config=YAML(typ='safe').load((folder/'config.yaml').read_text())
    config['agent']['loss_scales']={'rec':99}
    with (folder/'config.yaml').open('w') as f: YAML().dump(config,f)
    with pytest.raises(ValueError,match='eşleşmiyor'): analysis.compare_runs()
